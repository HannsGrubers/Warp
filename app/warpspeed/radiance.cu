// The color fit uses the actual visibility of each pixel. Standard mode
// transfers the mean error of a patch. Auto Splat keeps the patch mean and
// the part of each pixel's error that the mean would cancel. Form their
// weighted sum before visibility accumulation, so only one solve is needed.
template <bool detail>
DEVICE_INLINE void residualBlock(const float4* pred, const unsigned char* rgb, int w, int h,
                                 float4* out, const unsigned char* excluded) {
    int x = blockIdx.x * 8 + (threadIdx.x % 8), y = blockIdx.y * 8 + threadIdx.x / 8;
    __shared__ float4 totals[64];
    int pixel = y * w + x, thread = threadIdx.x;
    bool live = x < w && y < h;
    bool observed = live && (!excluded || !(excluded[pixel >> 3] & (1u << (pixel & 7))));
    float4 sample = make_float4(0.f, 0.f, 0.f, 0.f);
    if (observed) {
        float4 predicted = pred[pixel];
        sample = make_float4(clamp1(rgb[3 * pixel] / 255.f - predicted.x, -.32f, .32f),
                             clamp1(rgb[3 * pixel + 1] / 255.f - predicted.y, -.32f, .32f),
                             clamp1(rgb[3 * pixel + 2] / 255.f - predicted.z, -.32f, .32f), 1.f);
    }
    float4 residual = sample;
    totals[thread] = residual;
    for (int step = 32; step > 0; step /= 2) {
        __syncthreads();
        if (thread < step) {
            float4 other = totals[thread + step];
            residual.x += other.x;
            residual.y += other.y;
            residual.z += other.z;
            residual.w += other.w;
            totals[thread] = residual;
        }
    }
    __syncthreads();
    // No border thread can return until the whole block has voted.
    if (!live)
        return;
    if (!observed) {
        out[pixel] = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }
    float4 sum = totals[0];
    float4 mean = make_float4(sum.x / sum.w, sum.y / sum.w, sum.z / sum.w, 0.f);
    if (detail) {
        // The footprint averages neighboring pixels a second time when the
        // projected error is assigned to splats. Compensate for that attenuation.
        // The solver still bounds the complete RGB coefficient update per splat.
        constexpr float broad = 1.25f;
        constexpr float fine = 3.75f;
        mean.x = broad * mean.x + fine * (sample.x - mean.x);
        mean.y = broad * mean.y + fine * (sample.y - mean.y);
        mean.z = broad * mean.z + fine * (sample.z - mean.z);
    }
    out[pixel] = mean;
}

extern "C" __global__ void patch_residual(const float4* pred, const unsigned char* rgb, int w,
                                          int h, float4* out, const unsigned char* excluded) {
    residualBlock<false>(pred, rgb, w, h, out, excluded);
}

extern "C" __global__ void detail_residual(const float4* pred, const unsigned char* rgb, int w,
                                           int h, float4* out, const unsigned char* excluded) {
    residualBlock<true>(pred, rgb, w, h, out, excluded);
}

// Only an existing, partially filled surface receives a vote. At least
// 80% opacity is already sufficient. A completely empty ray casts no vote.
DEVICE_INLINE float shortfall(float transmission) {
    return clamp1((transmission - .20f) / .60f, 0.f, 1.f) *
           clamp1((1.f - transmission) / .20f, 0.f, 1.f);
}

// Replay the exact visibility prefix of the color pass. Optional coverage
// statistics share that traversal. The normal path needs just RGB and mass.
template <bool protect>
DEVICE_INLINE void
replayColor(const ProjectedSplat* __restrict__ projected, const U64* __restrict__ order,
            const int2* __restrict__ bounds, int width, int height, const int* __restrict__ lastHit,
            const float4* __restrict__ residual, Sum* adj, const float4* prediction,
            const float* through, const float2* depths, int guideWidth, int guideHeight) {
    int thread = threadIdx.x;
    int x = blockIdx.x * TILE_SIDE + tileX(thread), y = blockIdx.y * TILE_SIDE + tileY(thread);
    int pixel = y * width + x;
    bool valid = x < width && y < height;
    int2 range = bounds[blockIdx.y * gridDim.x + blockIdx.x];
    int stop = valid ? lastHit[pixel] : range.x;
    float4 grad = valid ? residual[pixel] : make_float4(0, 0, 0, 0);
    float trans = 1.f;
    Vec3 suffix = vec3(0.f, 0.f, 0.f);
    float2 guide = make_float2(0.f, 0.f);
    float endGap = 0.f, frontGap = 0.f, frontT = 0.f;
    if constexpr (protect) {
        if (valid) {
            suffix = xyz(prediction[pixel]);
            guide = sampleGuide(depths, guideWidth, guideHeight, x, y, width, height);
            endGap = shortfall(prediction[pixel].w);
            frontT = through[pixel];
            frontGap = shortfall(frontT);
        }
    }
    __shared__ ProjectedSplat tile[TILE_PIXELS];
    __shared__ int ids[TILE_PIXELS];
    for (int batch = range.x; batch < range.y; batch += TILE_PIXELS) {
        if (!__syncthreads_count(stop > batch))
            break;
        if (batch + thread < range.y) {
            int id = order[batch + thread] & INDEX_MASK;
            tile[thread] = projected[id];
            ids[thread] = id;
        }
        __syncthreads();
        int end = min(range.y - batch, TILE_PIXELS);
        for (int base = 0; base < end; base += 32) {
            if (!__any_sync(0xffffffffu, batch + base < stop))
                break;
            unsigned bits = candidates(tile, base, end);
            while (bits) {
                int k = base + __ffs(bits) - 1;
                bits &= bits - 1u;
                const ProjectedSplat& s = tile[k];
                float tx, ty;
                float a = evaluateAlpha(s, x + .5f, y + .5f, tx, ty);
                bool use = batch + k < stop && a >= MIN_ALPHA;
                unsigned lanes = __ballot_sync(0xffffffffu, use);
                if (!lanes)
                    continue;
                float w = use ? trans * a : 0.f;
                if (use)
                    trans *= 1.f - a;
                constexpr int columns = protect ? 10 : 4;
                float values[columns] = {};
                values[0] = s.rgbCutoff.x > 0 ? w * grad.x : 0.f;
                values[1] = s.rgbCutoff.y > 0 ? w * grad.y : 0.f;
                values[2] = s.rgbCutoff.z > 0 ? w * grad.z : 0.f;
                values[3] = w;
                if constexpr (protect) {
                    // A deeper hit cannot repair a shortage in front of it.
                    float gap = trans >= frontT ? fmaxf(frontGap, endGap) : endGap;
                    float distance = fabsf(s.positionOpacity.z * guide.x - 1.f);
                    values[4] = w * gap;
                    values[5] = distance < .10f ? w * guide.y : 0.f;
                    values[6] = distance > .12f ? w * guide.y : 0.f;

                    // Estimate what this row would obscure. Clipping only
                    // limits the correction if the remaining tail is tiny.
                    suffix = suffix - nonnegativeRgb(s.rgbCutoff) * w;
                    Vec3 behind = suffix * (1.f / fmaxf(.0003f, trans));
                    values[7] = w * clamp1(behind.x, 0.f, 2.f);
                    values[8] = w * clamp1(behind.y, 0.f, 2.f);
                    values[9] = w * clamp1(behind.z, 0.f, 2.f);
                }
                Sum* dst = adj + columns * ids[k];
                if (__popc(lanes) >= 5) {
                    reduceFields<columns, false>(dst, values, thread & 31, nullptr);
                } else if (use) {
#pragma unroll
                    for (int c = 0; c < columns; c++)
                        addPartial(dst + c, values[c]);
                }
            }
        }
    }
}

extern "C" __global__ void color_visibility(const ProjectedSplat* __restrict__ projected,
                                            const U64* __restrict__ order,
                                            const int2* __restrict__ bounds, int width, int height,
                                            const int* __restrict__ lastHit,
                                            const float4* __restrict__ residual, Sum* adj) {
    replayColor<false>(projected, order, bounds, width, height, lastHit, residual, adj, nullptr,
                       nullptr, nullptr, 0, 0);
}

extern "C" __global__ void layer_visibility(const ProjectedSplat* __restrict__ projected,
                                            const U64* __restrict__ order,
                                            const int2* __restrict__ bounds, int width, int height,
                                            const int* __restrict__ lastHit,
                                            const float4* __restrict__ residual, Sum* adj,
                                            const float4* prediction, const float* through,
                                            const float2* depths, int guideWidth, int guideHeight) {
    replayColor<true>(projected, order, bounds, width, height, lastHit, residual, adj, prediction,
                      through, depths, guideWidth, guideHeight);
}

// Separate per-camera voting from the longer-lived least-squares system.
// Values in one camera are averaged over visible mass. This prevents a
// single close view from counting as independent geometric confirmation.
struct SurfaceVotes {
    float gap, match, conflict, weight;
    float thinViews, matchingViews, oversized;
    Vec3 behind;
    float viewPower; // Weighted sum of squared RGB lengths.
};

static_assert(sizeof(SurfaceVotes) == 11 * sizeof(float), "Surface vote ABI");

DEVICE_INLINE void collectEvidence(SurfaceVotes& votes, const Sum* row, float mass, float weight,
                                   float4 conic, int width, int height) {
    float gap = readPartial(row[4]) / mass;
    float good = readPartial(row[5]) / mass;
    float wrong = readPartial(row[6]) / mass;
    // Invert the screen conic just far enough to test each standard deviation.
    // Even one large projection vetoes the change. This guards against haze.
    float det = conic.x * conic.z - conic.y * conic.y;
    bool large = conic.z > det * sq(.04f * width) || conic.x > det * sq(.04f * height);
    votes.gap += weight * gap;
    votes.match += weight * good;
    votes.conflict += weight * wrong;
    votes.weight += weight;
    votes.thinViews += float(gap > .02f);
    votes.matchingViews += float(good > .05f);
    votes.oversized += float(large);
    // Preserve the measured expression order for RGB before forming the
    // second moment. Rearranging the products can change FP32 rounding.
    votes.behind.x += weight * (readPartial(row[7]) / mass);
    votes.behind.y += weight * (readPartial(row[8]) / mass);
    votes.behind.z += weight * (readPartial(row[9]) / mass);
    // Measure variation across cameras with the same camera weights.
    Vec3 tail =
        vec3(readPartial(row[7]) / mass, readPartial(row[8]) / mass, readPartial(row[9]) / mass);
    votes.viewPower += weight * dot(tail, tail);
}

// Compute statistics without changing any SH coefficient. Testing the sum
// of squares also catches infinities and NaNs in every channel.
extern "C" __global__ void color_norms(const float* delta, int count, float* norms) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    float norm = 0.f;
#pragma unroll
    for (int c = 0; c < 48; ++c) {
        float v = delta[c * count + i];
        norm += v * v;
    }
    norms[i] = norm;
}

// Pack a symmetric 16x16 normal matrix, 16x3 right side, weight, and count.
extern "C" __global__ void collect_color(const Gaussian* p, const Camera* cam, const Sum* adj,
                                         int count, float* data, int active, const int* visit,
                                         const ProjectedSplat* projected, int width, int height,
                                         SurfaceVotes* votes) {
    int indexOfPoint = blockIdx.x * blockDim.x + threadIdx.x;
    if (indexOfPoint >= active)
        return;
    if (visit)
        indexOfPoint = visit[indexOfPoint];
    const Sum* row = adj + (votes ? 10 : 4) * indexOfPoint;
    float gradient[4];
#pragma unroll
    for (int c = 0; c < 4; c++)
        gradient[c] = readPartial(row[c]);
    float mass = gradient[3];
    if (mass < .16f)
        return;
    Vec3 direction = p[indexOfPoint].center - cam->center;
    float terms[16];
    shBasis(direction * rsqrtf(dot(direction, direction)), terms, 3);
    float weight = fminf(20.f, sqrtf(mass));
    if (votes)
        collectEvidence(votes[indexOfPoint], row, mass, weight, projected[indexOfPoint].conic,
                        width, height);
    float3 residual = make_float3(gradient[0] / mass, gradient[1] / mass, gradient[2] / mass);
    int index = indexOfPoint;
#pragma unroll
    for (int a = 0; a < 16; a++) {
        float w = weight * terms[a];
#pragma unroll
        for (int k = 0; k <= a; k++) {
            data[index] += w * terms[k];
            index += count;
        }
    }
#pragma unroll
    for (int a = 0; a < 16; a++) {
        float w = weight * terms[a];
        data[index] += w * residual.x;
        index += count;
        data[index] += w * residual.y;
        index += count;
        data[index] += w * residual.z;
        index += count;
    }
    data[index] += weight;
    data[index + count] += 1.f;
}

// Each warp owns a 16 by 19 augmented system plus one padding column.
// Eliminate all three color channels together. Leave zero corrections
// in the pre-cleared output when fewer than three views contribute.
extern "C" __global__ void solve_color(const float* data, int count, float reg, float* out) {
    int warpId = threadIdx.y, index = 4 * blockIdx.x + warpId, lane = threadIdx.x;
    if (index >= count)
        return;
    __shared__ float matrices[4][16][20];
    float (*augmented)[20] = matrices[warpId];
    float weight = data[184 * count + index], observations = data[185 * count + index];
    if (observations < 3.f || weight <= 1.e-7f)
        return;
    if (lane < 19) {
        for (int k = 0; k < 16; k++) {
            int r = max(lane, k), c = min(lane, k);
            int plane = (lane < 16) ? (r * (r + 1) / 2 + c) : (136 + 3 * k + lane - 16);

            // Regularize high-order bands more strongly than the DC term.
            float penalty = (k == 0 ? .20f : k <= 3 ? .60f : k <= 8 ? 1.f : 1.8f);
            augmented[k][lane] =
                data[plane * count + index] + (k == lane ? weight * penalty * reg : 0.f);
        }
    }
    __syncwarp();
    for (int k = 0; k < 16; k++) {
        float scale = 1.f / augmented[k][k];
        __syncwarp();
        if (lane < 19)
            augmented[k][lane] *= scale;
        __syncwarp();
        if (lane < 19 && lane > k) {
            float factor = augmented[k][lane];
#pragma unroll
            for (int t = 0; t < 16; t++) {
                if (t != k)
                    augmented[t][lane] -= augmented[t][k] * factor;
            }
        }
        __syncwarp();
    }
    if (lane < 16) {
        for (int k = 0; k < 3; k++)
            out[index + (3 * lane + k) * count] = augmented[lane][16 + k];
    }
}

// Clip the joint norm across all 48 coefficients to preserve color direction.
extern "C" __global__ void clamp_color(float* change, int count, float max_norm) {
    int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= count)
        return;
    float squaredNorm = 0.f;
#pragma unroll
    for (int j = 0; j < 48; j++) {
        float v = change[j * count + index];
        squaredNorm += v * v;
    }
    float factor = fminf(1.f, max_norm * rsqrtf(squaredNorm + 1.e-12f));
#pragma unroll
    for (int j = 0; j < 48; j++)
        change[j * count + index] *= factor;
}

// Only the exported copy is modified. Positions, scales, rotations, optimizer
// state and the separate estimated background layer remain byte-for-byte intact.
extern "C" __global__ void finish_surface(const Gaussian* points, const int* ancestor,
                                          int landmarks, int count, const SurfaceVotes* votes,
                                          float* sh, float* logits, unsigned* counters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    float logit = points[i].opacityLogit;
    logits[i] = logit;
    const SurfaceVotes& v = votes[i];
    if (unsigned(ancestor[i]) >= unsigned(landmarks) || v.weight <= 0.f || v.thinViews < 3.f)
        return;
    if (v.oversized > 0.f || v.matchingViews < 2.f || v.match < 4.f * v.conflict) {
        atomicAdd(counters + 1, 1u);
        return;
    }

    // The logit cannot decrease. Limit the change in peak alpha to less
    // than eight percentage points, even for a poorly covered foreground.
    float shift = fminf(.32f, v.gap / v.weight);

    // For an unclipped hit, the visible color change due to this increment is
    // T * footprint * (newPeak - peak) * (meanBackground - actualBackground).
    // T and footprint are both in [0, 1]. Limit estimated RMS at peak
    // transmission to one 8-bit level. Other splats can also change.
    Vec3 meanTail = v.behind * (1.f / v.weight);
    float variance = fmaxf(0.f, (v.viewPower / v.weight - dot(meanTail, meanTail)) / 3.f);
    constexpr float level = 1.f / 255.f;
    float oldPeak = sigmoid(logit);
    float requested = sigmoid(logit + shift) - oldPeak;
    if (requested * requested * variance > level * level) {
        // Convert the permitted opacity back to a logit before compensating color.
        float increment = level * rsqrtf(variance);
        float peak = oldPeak + increment;
        shift = fminf(shift, __logf(peak / (1.f - peak)) - logit);
    }
    if (!(shift > 0.f))
        return;
    logits[i] = logit + shift;
    atomicAdd(counters, 1u);

    // If a splat goes from opacity a to b, mixing a/b of its existing
    // radiance with (1-a/b) of the estimated background preserves the
    // old composited color for a constant tail. The tail varies with view,
    // so this is a bounded approximation using the measured mean.
    float mix = (1.f - sigmoid(logit)) * (-expm1f(-shift));
    float keep = 1.f - mix;
    Vec3 background = v.behind * (1.f / v.weight);
    constexpr float INV_DC = 1.f / .28209479177387814f;
    sh[i] = keep * sh[i] + mix * INV_DC * (background.x - .5f);
    sh[count + i] = keep * sh[count + i] + mix * INV_DC * (background.y - .5f);
    sh[2 * count + i] = keep * sh[2 * count + i] + mix * INV_DC * (background.z - .5f);
#pragma unroll
    for (int k = 3; k < 48; k++)
        sh[k * count + i] *= keep;
}
