// Spatial training pages. The global Gaussian index is the only identity used by
// blending, gradient updates, retirement proposals and the exported model.
// This matters for exact tie-breaking: the camera's work queue can fill in any order.
constexpr int PAGE_SIZE = 128;
constexpr int REGION_BITS = 9; // 3 high Morton bits per world axis
constexpr int REGIONS = 1 << REGION_BITS;

// Each region starts and ends at a known prefix in the sorted auxiliary keys.
// During an integrity vote the auxiliary index leaves the model in logical order.
extern "C" __global__ void region_edges(const U64* keys, int n, int* starts) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id > REGIONS)
        return;
    U64 key = U64(id) << (32 + 30 - REGION_BITS);
    int a = 0, b = n;
    while (a < b) {
        int m = (a + b) >> 1;
        if (keys[m] < key)
            a = m + 1;
        else
            b = m;
    }
    starts[id] = a;
}

struct PageBounds {
    float4 center; // center of the box and a conservative world-space footprint
    float4 extent;
};

DEVICE_INLINE float smallWarp(float value) {
    for (int stride = 16; stride; stride >>= 1)
        value = fminf(value, __shfl_down_sync(0xffffffffu, value, stride));
    return value;
}

DEVICE_INLINE float bigWarp(float value) {
    for (int stride = 16; stride; stride >>= 1)
        value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, stride));
    return value;
}

// Refit after a camera step, even when a point has left its original region.
// A row's ownership is stable until a topology change. Its support is not.
extern "C" __global__ void fit_pages(const Gaussian* points, const U64* keys, const int2* spans,
                                     const U64* dirty, PageBounds* pages) {
    int page = int(blockIdx.x);
    if (dirty && !dirty[page])
        return;
    int2 range = spans[page];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int slot = range.x + threadIdx.x;
    bool live = slot < range.y;
    int slotID = live ? slot : range.x;
    Gaussian p = points[keys ? unsigned(keys[slotID]) : slotID];
    Vec3 c = p.center;
    float scale = fmaxf(p.logScale.x, fmaxf(p.logScale.y, p.logScale.z));
    // Unit rotations give orthogonal axes. Inflate even if the rotation is
    // slightly non-unit. Norm of I + |q|^2(R-I) is at most |1-|q|^2| + |q|^2.
    float4 q = p.rotation;
    float norm2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    float radius = __expf(scale) * fmaxf(1.f, 2.f * norm2 - 1.f);
    float lowX = smallWarp(c.x), lowY = smallWarp(c.y), lowZ = smallWarp(c.z);
    float highX = bigWarp(c.x), highY = bigWarp(c.y), highZ = bigWarp(c.z);
    float highR = bigWarp(radius);
    __shared__ float4 lower[4], upper[4];
    if (!lane) {
        lower[warp] = make_float4(lowX, lowY, lowZ, highR);
        upper[warp] = make_float4(highX, highY, highZ, 0.f);
    }
    __syncthreads();
    if (!threadIdx.x) {
        float4 a = lower[0], b = upper[0];
        for (int k = 1; k < 4; k++) {
            float4 lo = lower[k], hi = upper[k];
            a.x = fminf(a.x, lo.x);
            a.y = fminf(a.y, lo.y);
            a.z = fminf(a.z, lo.z);
            a.w = fmaxf(a.w, lo.w);
            b.x = fmaxf(b.x, hi.x);
            b.y = fmaxf(b.y, hi.y);
            b.z = fmaxf(b.z, hi.z);
        }
        pages[page] = {
            make_float4(.5f * (a.x + b.x), .5f * (a.y + b.y), .5f * (a.z + b.z), 3.36f * a.w),
            make_float4(.5f * (b.x - a.x), .5f * (b.y - a.y), .5f * (b.z - a.z), 0.f)};
    }
}

DEVICE_INLINE float support(Vec3 axis, Vec3 halfwidth) {
    return fabsf(axis.x) * halfwidth.x + fabsf(axis.y) * halfwidth.y + fabsf(axis.z) * halfwidth.z;
}

// cx*z + fx*x is the signed distance to the left screen edge, in pixel*world
// units. Bound its maximum on the box. Include BOTH the splat's maximum
// projected radius and the renderer's 0.3 px^2 blur. Ignoring either can
// punch holes in a foreground at the edge of a frustum.
DEVICE_INLINE bool couldSee(const PageBounds& b, const Camera& cam, int w, int h) {
    Vec3 diff = xyz(b.center) - cam.center;
    Vec3 half = xyz(b.extent);
    const float guard =
        2.e-5f * (cam.world + fabsf(b.center.x) + fabsf(b.center.y) + fabsf(b.center.z) +
                  fabsf(cam.center.x) + fabsf(cam.center.y) + fabsf(cam.center.z));
    float z = dot(diff, cam.z);
    float maxZ = z + support(cam.z, half) + guard;
    if (maxZ < cam.nearZ)
        return false;
    // The perspective Jacobian clips slopes to .65 * dimension / focal length.
    // sqrt(2*log(255)) < 3.33. Overestimate both slope signs for off-axis lenses.
    float reachX = b.center.w * fmaxf(length3(cam.x * cam.fx + cam.z * (.65f * w)),
                                      length3(cam.x * cam.fx - cam.z * (.65f * w)));
    float reachY = b.center.w * fmaxf(length3(cam.y * cam.fy + cam.z * (.65f * h)),
                                      length3(cam.y * cam.fy - cam.z * (.65f * h)));
    float allowanceX = reachX + 2.f * maxZ + guard * (fabsf(cam.fx) + w + fabsf(cam.cx));
    float allowanceY = reachY + 2.f * maxZ + guard * (fabsf(cam.fy) + h + fabsf(cam.cy));
    Vec3 left = cam.z * cam.cx + cam.x * cam.fx, right = cam.z * (w - cam.cx) - cam.x * cam.fx;
    Vec3 top = cam.z * cam.cy + cam.y * cam.fy, bottom = cam.z * (h - cam.cy) - cam.y * cam.fy;
    // Reject only on strict separation. Retain uncertain cases.
    return !(dot(left, diff) + support(left, half) < -allowanceX ||
             dot(right, diff) + support(right, half) < -allowanceX ||
             dot(top, diff) + support(top, half) < -allowanceY ||
             dot(bottom, diff) + support(bottom, half) < -allowanceY);
}

// A 128-row page can intersect at most 128*16384 raster tiles (2^21).
// Pack two prefix sums into one lane. In the global scan, 39 low bits
// cover the worst case of 8M * 16384 before the 36M pair guard.
constexpr int PAGE_SHIFT = 22;
constexpr int BANK_SHIFT = 39;
constexpr int PAGE_MASK = (1 << PAGE_SHIFT) - 1;
constexpr U64 BANK_MASK = (1ULL << BANK_SHIFT) - 1;

DEVICE_INLINE int warpScan(int x) {
    for (int k = 1; k < 32; k <<= 1) {
        int add = __shfl_up_sync(0xffffffffu, x, k);
        if ((threadIdx.x & 31) >= k)
            x += add;
    }
    return x;
}

// Cull a whole world-space group or project it in-place. Produce both the
// intersection count and a compact list of rows for the optimizer, without
// waiting for the CPU to read the number of pages first.
extern "C" __global__ void project_pages(const Gaussian* points, const float* sh, const Camera* cam,
                                         int stride, int degree, int w, int h, ProjectedSplat* data,
                                         int4* boxes, const PageBounds* pages, const U64* keys,
                                         const int2* spans, int* prefix, U64* totals) {
    int t = threadIdx.x, b = blockIdx.x, lane = t & 31, warp = t >> 5;
    __shared__ int visible;
    __shared__ int parts[4];
    if (!t)
        visible = couldSee(pages[b], *cam, w, h);
    __syncthreads();
    if (!visible) {
        if (!t)
            totals[b] = 0;
        return;
    }
    int2 segment = spans[b];
    int slot = segment.x + t;
    int k = 0;
    if (slot < segment.y) {
        int id = keys ? int(unsigned(keys[slot])) : slot;
        int n = projectOne(points, sh, cam, id, stride, degree, w, h, data, boxes);
        k = n + (int(n != 0) << PAGE_SHIFT);
    }
    k = warpScan(k);
    if (lane == 31)
        parts[warp] = k;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 3; ++j)
        if (warp > j)
            k += parts[j];
    if (slot < segment.y)
        prefix[slot] = k;
    if (t == PAGE_SIZE - 1)
        totals[b] = U64(k & PAGE_MASK) | (U64(k >> PAGE_SHIFT) << BANK_SHIFT);
}

extern "C" __global__ void inverse_map(const U64* order, int n, int* physical) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        physical[unsigned(order[i])] = i;
}

extern "C" __global__ void emit_pages(const ProjectedSplat* data, const int4* boxes, int across,
                                      U64* pairs, const U64* keys, const int2* spans,
                                      const int* prefix, const U64* offsets, int* active, int bits,
                                      const U64* logical, unsigned nearCode, unsigned* invalid) {
    int b = blockIdx.x;
    U64 start = b ? offsets[b - 1] : 0;
    if (start == offsets[b])
        return;
    int2 segment = spans[b];
    int slot = segment.x + threadIdx.x;
    if (slot >= segment.y)
        return;
    int k = threadIdx.x ? prefix[slot - 1] : 0;
    if (k == prefix[slot])
        return;
    int index = keys ? int(unsigned(keys[slot])) : slot;
    int cursor = int(start & BANK_MASK) + (k & PAGE_MASK);
    int rank = int(start >> BANK_SHIFT) + (k >> PAGE_SHIFT);
    active[rank] = index;
    emitOne(data, boxes, index, cursor, across, pairs, bits,
            logical ? int(unsigned(logical[index])) : index, nearCode, invalid);
}

// These accumulators are indexed by their owning row. Each ID occurs once.
extern "C" __global__ void clear_rows(float4* values, const int* visit, int active, int fields) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= active)
        return;
    int base = visit[i] * fields;
    for (int j = 0; j < fields; ++j)
        values[base + j] = make_float4(0, 0, 0, 0);
}
