// Validate six nested candidate sets on the same rays. Four adjacent samples
// inside each 4-by-4 cell retain a local edge comparison. All alternatives share
// one projection, one sort and the same evaluations of the Gaussian footprints.
constexpr int N_LEVELS = 7;
constexpr int N_FIELDS = 12;

extern "C" __global__ void test_cuts(const ProjectedSplat* __restrict__ data,
                                     const U64* __restrict__ order, const int2* __restrict__ ranges,
                                     int w, int h, const unsigned char* ref,
                                     const unsigned char* excluded, const unsigned char* level,
                                     Sum* out, int camera, int offset_x, int offset_y) {
    int t = threadIdx.x;
    int x = blockIdx.x * 16 + ((t >> 2) & 3) * 4 + offset_x + (t & 1);
    int y = blockIdx.y * 16 + (t >> 4) * 4 + offset_y + ((t >> 1) & 1);
    int id = y * w + x;
    bool valid = x < w && y < h && (!excluded || !(excluded[id >> 3] & (1u << (id & 7))));
    int2 range = ranges[blockIdx.y * gridDim.x + blockIdx.x];
    Vec3 rgb[N_LEVELS];
    float trans[N_LEVELS];
#pragma unroll
    for (int k = 0; k < N_LEVELS; ++k) {
        rgb[k] = {};
        trans[k] = 1.f;
    }
    __shared__ ProjectedSplat tile[64];
    __shared__ int limit[64];
    for (int begin = range.x; begin < range.y; begin += 64) {
        if (!__syncthreads_count(valid && trans[N_LEVELS - 1] >= .0003f))
            break;
        int end = min(64, range.y - begin);
        if (t < end) {
            int item = order[begin + t] & INDEX_MASK;
            tile[t] = data[item];
            limit[t] = level[item];
        }
        __syncthreads();
        if (valid)
            for (int i = 0; i < end; ++i) {
                const ProjectedSplat& s = tile[i];
                float dx, dy;
                float a = evaluateAlpha(s, x + .5f, y + .5f, dx, dy);
                if (a < MIN_ALPHA)
                    continue;
                Vec3 color = nonnegativeRgb(s.rgbCutoff);
#pragma unroll
                for (int k = 0; k < N_LEVELS; ++k) {
                    if (k < limit[i] && trans[k] >= .0003f) {
                        rgb[k] = rgb[k] + color * (trans[k] * a);
                        trans[k] *= 1.f - a;
                    }
                }
                if (trans[N_LEVELS - 1] < .0003f)
                    break;
            }
    }
    unsigned int mask = __ballot_sync(0xffffffffu, valid);
    int lane = t & 31;
    bool edge = (mask & (1u << (lane ^ 1))) && (mask & (1u << (lane ^ 2)));
    Vec3 photo = valid ? vec3(ref[3 * id], ref[3 * id + 1], ref[3 * id + 2]) * (1.f / 255.f)
                       : vec3(0.f, 0.f, 0.f);
    Vec3 luma = {.299f, .587f, .114f};
    float base_lum = dot(luma, rgb[0]), photo_lum = dot(luma, photo);
    float bx = base_lum - __shfl_xor_sync(0xffffffffu, base_lum, 1);
    float by = base_lum - __shfl_xor_sync(0xffffffffu, base_lum, 2);
    float px = photo_lum - __shfl_xor_sync(0xffffffffu, photo_lum, 1);
    float py = photo_lum - __shfl_xor_sync(0xffffffffu, photo_lum, 2);
#pragma unroll
    for (int k = 0; k < N_LEVELS; ++k) {
        Vec3 residual = rgb[k] - photo;
        Vec3 change = rgb[k] - rgb[0];
        float alpha_loss = trans[k] - trans[0];
        float lum = dot(luma, rgb[k]);
        float dx = lum - __shfl_xor_sync(0xffffffffu, lum, 1);
        float dy = lum - __shfl_xor_sync(0xffffffffu, lum, 2);
        float shift = (dx - bx) * (dx - bx) + (dy - by) * (dy - by);
        float contrast = .0036f + bx * bx + by * by + px * px + py * py;
        float values[N_FIELDS] = {1.f,
                                  dot(residual, residual) * (1.f / 3.f),
                                  dot(change, change) * (1.f / 3.f),
                                  float(trans[0] <= .5f && trans[k] > .5f),
                                  alpha_loss * alpha_loss,
                                  alpha_loss,
                                  float(edge),
                                  edge ? shift / contrast : 0.f,
                                  edge ? (fabsf(dx - px) + fabsf(dy - py)) : 0.f,
                                  float(trans[k] > .5f),
                                  edge ? shift : 0.f,
                                  edge ? float(shift / contrast > .05f) : 0.f};
#pragma unroll
        for (int j = 0; j < N_FIELDS; ++j) {
            float q = valid ? values[j] : 0.f;
#pragma unroll
            for (int r = 16; r; r >>= 1)
                q += __shfl_down_sync(0xffffffffu, q, r);
            if (!lane)
                addCameraStatistic(out + (camera * N_LEVELS + k) * N_FIELDS + j, q);
        }
    }
}
