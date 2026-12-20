// Ranking and memory layout for periodic splits. We sort the same kind of
// unsigned 64-bit integer as the rasterizer, without compiling a family of
// reduction and gather kernels the first time a model grows.
DEVICE_INLINE U64 rankingKey(unsigned key, int index) {
    return (U64(key) << 32) | unsigned(index);
}

// All scores are nonnegative. Reverse the float bits for descending order.
// The low word makes ties stable and lets split() read the selected IDs directly.
extern "C" __global__ void rank_splits(const float4* stats, int count, U64* keys, int* eligible) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    bool use = false;
    if (index < count) {
        float4 s = stats[index];
        float score = s.y >= 1.5f ? __fdiv_rn(s.x, __fsqrt_rn(s.y)) : 0.f;
        use = score > 0.f;
        keys[index] = rankingKey(use ? ~__float_as_uint(score) : ~0u, index);
    }
    int total = __syncthreads_count(use);
    if (!threadIdx.x && total)
        atomicAdd(eligible, total);
}

// Contributions are finite, nonnegative float32 masses. Integer atomicMax on
// these bits gives the same ordering. A tie protects both representatives.
extern "C" __global__ void lineage_mass(const float4* stats, const int* ancestor, int live,
                                        int measured, unsigned* best) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < live && unsigned(ancestor[i]) < unsigned(measured))
        atomicMax(&best[ancestor[i]], __float_as_uint(stats[i].z));
}

// Reuse only measured lineages. The strict opposing thresholds keep sources
// and destinations disjoint, including when many scores have the same value.
extern "C" __global__ void rank_reuse(const float4* stats, const int* ancestor, int count,
                                      int measured, float threshold, const float* best, U64* parent,
                                      U64* slot, int* sizes) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool give = false, take = false;
    if (i < count) {
        float4 s = stats[i];
        bool grounded = ancestor[i] < measured;
        float updates = fmaxf(s.y, 1.f);
        float cost = .70f * s.w + .30f * s.z / sqrtf(updates);
        float score = (s.x / powf(updates, .60f)) * powf(fmaxf(s.w, 1.e-6f), .48f);
        give = grounded && s.y >= 3.f && s.w > threshold && score > 0.f;
        take = grounded && s.w < threshold && isfinite(cost) && (!best || s.z < best[ancestor[i]]);
        parent[i] = rankingKey(give ? ~__float_as_uint(score) : ~0u, i);
        slot[i] = rankingKey(take ? __float_as_uint(cost) : ~0u, i);
    }
    int a = __syncthreads_count(give);
    int b = __syncthreads_count(take);
    if (!threadIdx.x) {
        if (a)
            atomicAdd(sizes, a);
        if (b)
            atomicAdd(sizes + 1, b);
    }
}

// Interleave ten bits per spatial axis. atan keeps very distant points in
// the order without letting them consume most of the grid's resolution.
DEVICE_INLINE unsigned spread10(float position) {
    unsigned a = unsigned(clamp1(512.f + 325.6309854f * atanf(position), 0.f, 1023.f));
    a = (a | (a << 16)) & 0x030000FFu;
    a = (a | (a << 8)) & 0x0300F00Fu;
    a = (a | (a << 4)) & 0x030C30C3u;
    return (a | (a << 2)) & 0x09249249u;
}

extern "C" __global__ void morton_keys(const Gaussian* p, int n, float x, float y, float z,
                                       float inverseScale, U64* order) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    Vec3 a = (p[i].center - vec3(x, y, z)) * inverseScale;
    unsigned key = spread10(a.x) | (spread10(a.y) << 1) | (spread10(a.z) << 2);
    order[i] = rankingKey(key, i);
}

// Copy raw 32-bit words so integer ancestry survives the same permutation
// as float optimizer state. Only one temporary buffer is needed for all arrays.
extern "C" __global__ void gather_rows(const U64* order, const unsigned* src, int n, int cols,
                                       int planes, int stride, unsigned* scratch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int from = int(unsigned(order[i]));
    if (planes == 1) {
        for (int c = 0; c < cols; ++c)
            scratch[cols * i + c] = src[cols * from + c];
    } else {
        for (int c = 0; c < planes; ++c)
            scratch[n * c + i] = src[stride * c + from];
    }
}

// Apply angular bounds after background placement. Do not modify the
// backdrop or its depth evidence.
extern "C" __global__ void bound_scales(Gaussian* points, SurfaceGuide* guides, const float* caps,
                                        int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    float limit = logf(caps[i]);
    Vec3 s = points[i].logScale;
    points[i].logScale = vec3(fminf(s.x, limit), fminf(s.y, limit), fminf(s.z, limit));
    guides[i].maxScale = caps[i];
}
