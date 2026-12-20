// Temporary deletion test for a WHOLE proposed set. No point, gradient,
// optimizer moment, or camera is modified here. The two streams consume the
// same front-to-back tile list, so a background hit exposed by the deletion
// still gets considered even when the original ray was already opaque.
//
// T(z) is the product of (1-alpha) up to depth z. Deleting a subset raises
// T(z) by D(z) >= 0. Losing opacity in any interval [a,b] costs D(b)-D(a),
// at most D(b). Restoring additional rows from another ray can only lower
// D(b). This makes the union of the per-ray protections safe to apply once.

constexpr int SURFACE_FIELDS = 16;

struct PrefixBudget {
    float full = 1.f;
    float hidden = 1.f;
    int strongest = -1;
    float peak = 0.f;

    DEVICE_INLINE void visit(int id, float alpha, bool remove) {
        full *= 1.f - alpha;
        if (!remove) {
            hidden *= 1.f - alpha;
        } else if (alpha > peak) {
            strongest = id;
            peak = alpha;
        }
    }
};

DEVICE_INLINE void keepSurfaceRow(unsigned* protection, int id, bool measured) {
    // Idempotent union. Decisions never read votes from other pixels.
    atomicOr(protection + id, measured ? 1u : 2u);
}

extern "C" __global__ void
guard_surface(const ProjectedSplat* __restrict__ data, const U64* __restrict__ order,
              const int2* __restrict__ ranges, int width, int height,
              const float2* __restrict__ depths, int guideWidth, int guideHeight,
              const unsigned char* __restrict__ excluded,
              const unsigned char* __restrict__ proposed, unsigned* __restrict__ protection,
              int offsetX, int offsetY, float measuredBudget, float inferredBudget,
              float alphaBudget, Sum* __restrict__ aggregate, float* __restrict__ diagnostic) {

    // A different pixel of each 2x2 cell is visited in successive cameras.
    int lane = threadIdx.x;
    int x = blockIdx.x * 16 + (lane & 7) * 2 + offsetX;
    int y = blockIdx.y * 16 + (lane >> 3) * 2 + offsetY;
    int index = y * width + x;
    bool valid =
        x < width && y < height && (!excluded || !(excluded[index >> 3] & (1u << (index & 7))));
    float2 guide = valid ? sampleGuide(depths, guideWidth, guideHeight, x, y, width, height)
                         : make_float2(0, 0);
    bool measured = guide.x > 0.f && isfinite(guide.x) && guide.y > 0.f && isfinite(guide.y);
    float cutoff = measured ? 1.12f / guide.x : 3.402823e38f;
    bool inferred = false;
    int2 range = ranges[blockIdx.y * gridDim.x + blockIdx.x];
    PrefixBudget all, through;
    __shared__ ProjectedSplat tile[64];
    __shared__ int row[64], hide[64];
    int last = range.x;

    for (int start = range.x; start < range.y; start += 64) {
        if (!__syncthreads_count(valid && all.hidden >= .0003f))
            break;
        int length = min(64, range.y - start);
        if (lane < length) {
            int id = order[start + lane] & INDEX_MASK;
            tile[lane] = data[id];
            row[lane] = id;
            hide[lane] = proposed[id];
        }
        __syncthreads();
        if (valid)
            for (int k = 0; k < length && all.hidden >= .0003f; ++k) {
                float dx, dy;
                const ProjectedSplat& spot = tile[k];
                float a = evaluateAlpha(spot, x + .5f, y + .5f, dx, dy);
                if (a < MIN_ALPHA)
                    continue;
                last = start + k + 1;
                all.visit(row[k], a, hide[k]);
                // Where there is no independent training guide, use the first
                // layer that supplies half the original opacity. Treat it as
                // weaker evidence. It is not an independent measurement.
                if (!measured && !inferred && all.full <= .5f) {
                    inferred = true;
                    cutoff = spot.positionOpacity.z * 1.12f;
                }
                if (spot.positionOpacity.z <= cutoff)
                    through.visit(row[k], a, hide[k]);
            }
    }

    float cap = through.full + (measured ? measuredBudget : inferredBudget);
    if (!measured && !inferred)
        cap = 1.f;
    float endCap = fminf(all.full + alphaBudget, all.full <= .5f ? .5f : 1.f);
    bool depthRisk = valid && through.hidden > cap;
    bool gapRisk = valid && all.hidden > endCap;
    float working = through.hidden, finish = all.hidden;
    int restored = 0;

    if ((depthRisk || gapRisk) && protection) {
        // The highest alpha gives the largest reduction in transmission
        // for a single restored row. Prefer the constrained prefix first.
        int best = depthRisk ? through.strongest : all.strongest;
        float peak = depthRisk ? through.peak : all.peak;
        if (best >= 0) {
            keepSurfaceRow(protection, best, measured);
            finish *= 1.f - peak;
            if (data[best].positionOpacity.z <= cutoff)
                working *= 1.f - peak;
            ++restored;
        }
        // Some holes are made by several overlapping splats. Only affected
        // rays revisit the hidden entries. No second projection is needed.
        for (int j = range.x; j < last && (working > cap || finish > endCap); ++j) {
            int id = order[j] & INDEX_MASK;
            if (!proposed[id] || id == best)
                continue;
            const ProjectedSplat& s = data[id];
            bool near = s.positionOpacity.z <= cutoff;
            if (!near && finish <= endCap)
                continue;
            float dx, dy;
            float a = evaluateAlpha(s, x + .5f, y + .5f, dx, dy);
            if (a < MIN_ALPHA)
                continue;
            keepSurfaceRow(protection, id, measured);
            finish *= 1.f - a;
            if (near)
                working *= 1.f - a;
            ++restored;
        }
    }
    float leak = fmaxf(0.f, through.hidden - through.full);
    float bound = fmaxf(0.f, working - through.full);
    float opening = fmaxf(0.f, all.hidden - all.full);
    float safeOpening = fmaxf(0.f, finish - all.full);
    float stats[SURFACE_FIELDS] = {1.f,
                                   float(measured),
                                   measured ? leak : 0.f,
                                   measured ? bound : 0.f,
                                   float(inferred),
                                   inferred ? leak : 0.f,
                                   inferred ? bound : 0.f,
                                   opening,
                                   safeOpening,
                                   float(all.full <= .5f && all.hidden > .5f),
                                   float(measured && depthRisk),
                                   float(!measured && depthRisk),
                                   float(gapRisk),
                                   float(restored),
                                   float(working > cap + .00001f || finish > endCap + .00001f),
                                   float(all.full <= .5f && finish > .50001f)};
    if (valid && diagnostic) {
        float* p = diagnostic + index * 8;
        p[0] = all.full;
        p[1] = all.hidden;
        p[2] = through.full;
        p[3] = through.hidden;
        p[4] = finish;
        p[5] = working;
        p[6] = cutoff;
        p[7] = float(measured);
    }
#pragma unroll
    for (int j = 0; j < SURFACE_FIELDS; ++j) {
        float v = valid ? stats[j] : 0.f;
#pragma unroll
        for (int span = 16; span; span >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, span);
        if (!(lane & 31))
            addCameraStatistic(aggregate + j, v);
    }
}
