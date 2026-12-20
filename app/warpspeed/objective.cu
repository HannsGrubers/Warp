// Mixed Charbonnier RGB / structural luminance objective. Valid-window SSIM,
// including its exact pixel adjoint via the transpose of the same filter.
constexpr int FILTER_RADIUS = 4;
constexpr int PATCH_SIDE = TILE_SIDE + 2 * FILTER_RADIUS;

DEVICE_INLINE float gauss(int u) {
    const float t[5] = {.266559975f, .213444542f, .109586082f, .036074969f, .007614419f};
    return t[abs(u)];
}

DEVICE_INLINE float gray(float x, float y, float z) {
    return .299f * x + .587f * y + .114f * z;
}

DEVICE_INLINE Vec3 rawTarget(const unsigned char* image, int k) {
    const unsigned char* t = image + 3 * k;
    return vec3(t[0], t[1], t[2]) * (1.f / 255.f);
}

// Gather five luminance moments using separable 9 by 9 filtering.
// Only windows entirely inside the image contribute structural derivatives.
extern "C" __global__ void moments(const float4* __restrict__ prediction,
                                   const unsigned char* __restrict__ image, int width, int height,
                                   float4* __restrict__ stats) {
    int thread = threadIdx.x, x = thread % 16, y = thread / 16, originX = blockIdx.x * 16,
        originY = blockIdx.y * 16;
    __shared__ float patch[5][PATCH_SIDE * PATCH_SIDE];
    __shared__ float horizontal[5][TILE_SIDE * PATCH_SIDE];
    for (int sampleIndex = thread; sampleIndex < PATCH_SIDE * PATCH_SIDE;
         sampleIndex += TILE_PIXELS) {
        int ix = sampleIndex % PATCH_SIDE, iy = sampleIndex / PATCH_SIDE;
        int p = clampIndex(originY + iy - FILTER_RADIUS, 0, height - 1) * width +
                clampIndex(originX + ix - FILTER_RADIUS, 0, width - 1);
        float4 a = prediction[p];
        Vec3 b = rawTarget(image, p);
        float renderLuma = gray(a.x, a.y, a.z), targetLuma = gray(b.x, b.y, b.z);
        patch[0][sampleIndex] = renderLuma;
        patch[1][sampleIndex] = targetLuma;
        patch[2][sampleIndex] = renderLuma * renderLuma;
        patch[3][sampleIndex] = targetLuma * targetLuma;
        patch[4][sampleIndex] = renderLuma * targetLuma;
    }
    __syncthreads();
    for (int sampleIndex = thread; sampleIndex < TILE_SIDE * PATCH_SIDE;
         sampleIndex += TILE_PIXELS) {
        int idx = sampleIndex / TILE_SIDE * PATCH_SIDE + sampleIndex % TILE_SIDE;
#pragma unroll
        for (int c = 0; c < 5; c++) {
            float a = 0.f;
#pragma unroll
            for (int j = 0; j <= 2 * FILTER_RADIUS; j++)
                a += gauss(j - FILTER_RADIUS) * patch[c][idx + j];
            horizontal[c][sampleIndex] = a;
        }
    }
    __syncthreads();
    x += originX;
    y += originY;
    if (x >= width || y >= height)
        return;
    int p = y * width + x;
    if (x < FILTER_RADIUS || y < FILTER_RADIUS || x >= width - FILTER_RADIUS ||
        y >= height - FILTER_RADIUS) {
        stats[p] = make_float4(0, 0, 0, 0);
        return;
    }
    float filtered[5] = {};
#pragma unroll
    for (int j = 0; j <= 2 * FILTER_RADIUS; j++) {
#pragma unroll
        for (int c = 0; c < 5; c++)
            filtered[c] += gauss(j - FILTER_RADIUS) * horizontal[c][j * TILE_SIDE + thread];
    }
    float a = filtered[0], b = filtered[1];
    float meanProduct = 2 * a * b + .0001f, covarianceTerm = 2 * (filtered[4] - a * b) + .0009f,
          meanSquareSum = a * a + b * b + .0001f,
          varianceSum = filtered[2] + filtered[3] - a * a - b * b + .0009f;
    float inv = 1.f / (meanSquareSum * varianceSum), ssim = meanProduct * covarianceTerm * inv;
    float biasDerivative = 2.f * (b * (covarianceTerm - meanProduct) * inv +
                                  ssim * a * (1.f / varianceSum - 1.f / meanSquareSum));

    // Store coefficients of the pixel derivative and the diagnostic SSIM cost.
    stats[p] =
        make_float4(biasDerivative, -2.f * ssim / varianceSum, 2.f * meanProduct * inv, 1.f - ssim);
}

DEVICE_INLINE Vec3 robust(Vec3 d) {
    return {d.x * rsqrtf(d.x * d.x + .000025f), d.y * rsqrtf(d.y * d.y + .000025f),
            d.z * rsqrtf(d.z * d.z + .000025f)};
}

// Apply the transpose filter to distribute each valid window derivative
// back to its pixels. The robust RGB term also covers the image border.
extern "C" __global__ void
objective(const float4* __restrict__ prediction, const unsigned char* __restrict__ image, int width,
          int height, const float4* __restrict__ stats, const float2* __restrict__ depths,
          int guideWidth, int guideHeight, float mix, float depthWeight,
          const float4* __restrict__ coarse, float blend, float4* __restrict__ gradient,
          float gapWeight, float baseDepthWeight, float inverseReward) {
    int thread = threadIdx.x, x = thread % TILE_SIDE, y = thread / TILE_SIDE,
        originX = blockIdx.x * TILE_SIDE, originY = blockIdx.y * TILE_SIDE;
    __shared__ float patch[3][PATCH_SIDE * PATCH_SIDE];
    __shared__ float horizontal[3][TILE_SIDE * PATCH_SIDE];
    for (int sampleIndex = thread; sampleIndex < PATCH_SIDE * PATCH_SIDE;
         sampleIndex += TILE_PIXELS) {
        int ix = originX + sampleIndex % PATCH_SIDE - FILTER_RADIUS,
            iy = originY + sampleIndex / PATCH_SIDE - FILTER_RADIUS;
        float4 a = ix >= 0 && ix < width && iy >= 0 && iy < height ? stats[iy * width + ix]
                                                                   : make_float4(0, 0, 0, 0);
        patch[0][sampleIndex] = a.x;
        patch[1][sampleIndex] = a.y;
        patch[2][sampleIndex] = a.z;
    }
    __syncthreads();
    for (int sampleIndex = thread; sampleIndex < TILE_SIDE * PATCH_SIDE;
         sampleIndex += TILE_PIXELS) {
        int idx = sampleIndex / TILE_SIDE * PATCH_SIDE + sampleIndex % TILE_SIDE;
#pragma unroll
        for (int c = 0; c < 3; c++) {
            float a = 0.f;
#pragma unroll
            for (int j = 0; j <= 2 * FILTER_RADIUS; j++)
                a += gauss(j - FILTER_RADIUS) * patch[c][idx + j];
            horizontal[c][sampleIndex] = a;
        }
    }
    __syncthreads();
    x += originX;
    y += originY;
    if (x >= width || y >= height)
        return;
    float filtered[3] = {};
#pragma unroll
    for (int j = 0; j <= 2 * FILTER_RADIUS; j++) {
#pragma unroll
        for (int c = 0; c < 3; c++)
            filtered[c] += gauss(j - FILTER_RADIUS) * horizontal[c][j * TILE_SIDE + thread];
    }
    int p = y * width + x;
    Vec3 a = xyz(prediction[p]), b = rawTarget(image, p);
    float structureDerivative =
        -(filtered[0] + filtered[1] * gray(a.x, a.y, a.z) + filtered[2] * gray(b.x, b.y, b.z));
    // Preserve the rounding of the original separate CUDA passes. With
    // unconstrained multiply-add contraction, adding the later blend can
    // change which addend rounds first even in the full-scale-only path.
    Vec3 error = robust(a - b);
    float colorWeight = (1. - mix) / 3.f;
    float structure = mix * structureDerivative;
    Vec3 rgbDerivative = vec3(__fmaf_rn(.299f, structure, __fmul_rn(error.x, colorWeight)),
                              __fmaf_rn(.587f, structure, __fmul_rn(error.y, colorWeight)),
                              __fmaf_rn(.114f, structure, __fmul_rn(error.z, colorWeight)));

    // Blend before writing the native RGB gradient. Preserve an odd
    // border row/column, where no complete 2 by 2 average exists.
    if (coarse && x < 2 * (width / 2) && y < 2 * (height / 2)) {
        Vec3 low = xyz(coarse[(y / 2) * (width / 2) + x / 2]);
        float high = 1.f - blend;
        rgbDerivative = vec3(__fmaf_rn(rgbDerivative.x, high, __fmul_rn(low.x, blend)),
                             __fmaf_rn(rgbDerivative.y, high, __fmul_rn(low.y, blend)),
                             __fmaf_rn(rgbDerivative.z, high, __fmul_rn(low.z, blend)));
    }

    // Where no guide is
    // available, channel four holds remaining transmittance T. The derivative
    // of 0.5 * gapWeight * max(0, T - 0.20)^2 vanishes at 80% coverage.
    // A masked pixel has no hits in backward, so it cannot acquire opacity.
    float2 guide = sampleGuide(depths, guideWidth, guideHeight, x, y, width, height);
    float geometryDerivative =
        guide.x > 0.f ? depthWeight * guide.y : gapWeight * fmaxf(0.f, prediction[p].w - 0.2f);
    // The empty-space term is positive. Material on the measured layer
    // is negative. A conflicting nearer layer should not be penalized
    // more strongly just because it shares a cell with the background.
    // For signed q in [-s, 1], this is the derivative of
    // base*q - (boosted-base)*min(q,0)^2/(2*s), times guide confidence.
    if (inverseReward > 0.f && guide.x > 0.f) {
        float support = clamp1(-prediction[p].w * inverseReward, 0.f, 1.f);
        float weight = baseDepthWeight + (depthWeight - baseDepthWeight) * support;
        geometryDerivative = weight * guide.y;
    }
    gradient[p] =
        make_float4(rgbDerivative.x, rgbDerivative.y, rgbDerivative.z, geometryDerivative);
}

// Masked views only. The structural filter's adjoint reads each neighboring
// center, so remove invalid windows before distributing their derivatives.
extern "C" __global__ void exclude_terms(float4* terms, const unsigned char* bits, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && (bits[i >> 3] & (1u << (i & 7))))
        terms[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}

// A zero gradient alone would still increase the optimizer's visible mass.
// Setting the forward hit limit to zero makes backward skip this pixel entirely.
extern "C" __global__ void exclude_hits(int* lastHit, float4* gradient, const unsigned char* bits,
                                        int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && (bits[i >> 3] & (1u << (i & 7)))) {
        lastHit[i] = 0;
        gradient[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
}
