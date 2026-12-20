// Training progress only. Read one RGB sample, its right/down neighbors and
// opacity per 4 x 4 cell. Reject the entire triplet if any pixel is masked.
// No optimizer state is read or written. The fourth output is sample count.
__device__ __forceinline__ bool unavailable(const unsigned char* bits, int index) {
    return bits && (bits[index >> 3] & (1u << (index & 7)));
}

__device__ __forceinline__ float probe_error(float value, unsigned char target) {
    // Surface a nonfinite prediction to the host instead of clipping it to a color.
    return isfinite(value) ? fminf(1.0f, fmaxf(0.0f, value)) - target * (1.0f / 255.0f) : value;
}

__device__ __forceinline__ float probe_luma(const float4& v, const unsigned char* rgb) {
    return 0.299f * probe_error(v.x, rgb[0]) + 0.587f * probe_error(v.y, rgb[1]) +
           0.114f * probe_error(v.z, rgb[2]);
}

extern "C" __global__ void sample_progress(const float4* rendered, const unsigned char* image,
                                           const unsigned char* mask, int width, int height,
                                           float4* sums) {
    __shared__ float4 partial[256];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int x = 4 * (i % (width / 4)) + 1, y = 4 * (i / (width / 4)) + 1;
    int p = y * width + x;
    float4 row = make_float4(0.f, 0.f, 0.f, 0.f);
    if (i < (width / 4) * (height / 4) && !unavailable(mask, p) && !unavailable(mask, p + 1) &&
        !unavailable(mask, p + width)) {
        const float4 color = rendered[p];
        const unsigned char* src = image + 3 * p;
        float r = probe_error(color.x, src[0]);
        float g = probe_error(color.y, src[1]);
        float b = probe_error(color.z, src[2]);
        float luma = .299f * r + .587f * g + .114f * b;
        float dx = probe_luma(rendered[p + 1], src + 3) - luma;
        float dy = probe_luma(rendered[p + width], src + 3 * width) - luma;
        row = make_float4((r * r + g * g + b * b) / 3.f, (fabsf(dx) + fabsf(dy)) * .5f,
                          color.w < .5f ? 1.f : 0.f, 1.f);
    }
    partial[threadIdx.x] = row;
    __syncthreads();
    for (int offset = 128; offset; offset >>= 1) {
        if (threadIdx.x < offset) {
            float4 other = partial[threadIdx.x + offset];
            row.x += other.x;
            row.y += other.y;
            row.z += other.z;
            row.w += other.w;
            partial[threadIdx.x] = row;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
        sums[blockIdx.x] = row;
}
