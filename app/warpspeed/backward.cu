// A GPU may retire two screen blocks in either order. Accumulate their
// partial sums in integer units and round to float only once per row.
// Each screen warp contributes at most one partial per field and splat.
// Normalize the depth derivative by the projected depth before summing.
using Sum = unsigned long long;

DEVICE_INLINE void addPartial(Sum* dst, float value) {
    if (value != 0.f)
        atomicAdd(dst, (Sum)__float2ll_rn(value * 0x1p32f));
}

// Every pair consists of one splat and one 16 by 16 raster tile.
// At most 16,384 tiles * 8 warps can submit a single partial each.
// |partial| < 2^14 and 32 fraction bits leave a sign bit in 64 bits.
// Never publish a model after a nonfinite or unrepresentable gradient.
DEVICE_INLINE void addGradient(Sum* dst, float value, unsigned* invalid) {
    if (!(fabsf(value) < 0x1p14f)) {
        atomicOr(invalid, 1u);
        return;
    }
    addPartial(dst, value);
}

// Camera tests have only two warps per tile. A lower scale leaves
// headroom for the sum of squared contrast errors at an edge.
DEVICE_INLINE void addCameraStatistic(Sum* dst, float value) {
    atomicAdd(dst, (Sum)__float2ll_rn(value * 0x1p24f));
}

DEVICE_INLINE float readPartial(Sum value) {
    return __ll2float_rn((long long)value) * 0x1p-32f;
}

// Reverse derivative of sorted, alpha-composited RGBA. The fourth
// channel carries measured depth cost or residual transmittance on an
// unmeasured ray. Its derivative is zero on unmeasured rays in manual mode.
// Reduce all selected fields using the same 16,8,4,2,1 floating-point
// tree. First split their ownership across two halves of the CUDA warp,
// then across four quarters. A lane accumulates only its share of the
// fields in each exchange. The small color path has 4 fields,
// the surface check 10 and the optimizer 12. Pad absent fields with zero.
template <int Fields, bool training>
DEVICE_INLINE void reduceFields(Sum* dst, const float (&input)[Fields], int lane,
                                unsigned* invalid) {
    static_assert(Fields == 4 || Fields == 10 || Fields == 12, "Unexpected field count");
    constexpr int stripe = (Fields + 3) / 4;
    float half[2 * stripe];
#pragma unroll
    for (int j = 0; j < 2 * stripe; j++) {
        float a = input[j];
        float b = j + 2 * stripe < Fields ? input[j + 2 * stripe] : 0.f;
        float send = (lane & 16) ? a : b;
        half[j] = ((lane & 16) ? b : a) + __shfl_xor_sync(0xffffffffu, send, 16);
    }
    float quarter[stripe];
#pragma unroll
    for (int j = 0; j < stripe; j++) {
        float a = half[j], b = half[j + stripe];
        float send = (lane & 8) ? a : b;
        quarter[j] = ((lane & 8) ? b : a) + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    float total;
    int local = lane & 7;
    int field;
    bool write;
    if constexpr (stripe == 3) {
        // Each group of eight now has three sums to finish. The first
        // exchange computes field 0 or 1, and also field 2. Finish with
        // one accumulator per lane. Within each group of eight, lanes 0,
        // 4 and 2 write fields 0, 1 and 2 respectively. Lane 6 would
        // duplicate field 2 and is deliberately excluded.
        float part = ((lane & 4) ? quarter[1] : quarter[0]) +
                     __shfl_xor_sync(0xffffffffu, (lane & 4) ? quarter[0] : quarter[1], 4);
        float third = quarter[2] + __shfl_xor_sync(0xffffffffu, quarter[2], 4);
        total = ((lane & 2) ? third : part) +
                __shfl_xor_sync(0xffffffffu, (lane & 2) ? part : third, 2);
        total += __shfl_down_sync(0xffffffffu, total, 1, 2);
        field = (lane >> 3) * 3 + ((lane & 2) ? 2 : ((lane & 4) ? 1 : 0));
        write = (local == 0 || local == 2 || local == 4) && field < Fields;
    } else {
        static_assert(stripe == 1, "Unexpected width");
        total = quarter[0];
#pragma unroll
        for (int stride = 4; stride; stride >>= 1)
            total += __shfl_down_sync(0xffffffffu, total, stride, 8);
        field = lane >> 3;
        write = local == 0;
    }
    if (write) {
        if constexpr (training)
            addGradient(dst + field, total, invalid);
        else
            addPartial(dst + field, total);
    }
}

// Work in linear model RGB, before any viewer display conversion. For a hit
// with opacity a, T is the transmittance immediately before it and c its color.
// Suffix = T * (a*c + (1-a)*behind). Omitting this hit changes the pixel by
// d = a/(1-a) * (suffix - T*c). The expression is exact on a fixed hit list.
// Changing the early-exit point can expose an extra, previously untraced tail.
DEVICE_INLINE float omissionCost(Vec3& suffix, Vec3 color, float transmission, float alpha,
                                 float mass, float fourth, float inverseDepth, float z,
                                 float alphaGradient, float structure) {
    float factor = alpha / (1.f - alpha);
    Vec3 delta = (suffix - color * transmission) * factor;
    suffix = suffix - color * mass;
    float power = dot(delta, delta) * (1.f / 3.f);
    float luma = dot(delta, vec3(.299f, .587f, .114f));

    // The native objective's moment field scales contrast sensitivity without
    // changing the derivative that trains the image. Cap it in smooth regions.
    float importance = 1.f + .8f * fminf(6.f, .003f * structure);
    float price = importance * ((1.f - .45f) * power + .45f * luma * luma);

    // A dark splat can match the black canvas even if it covers a real hole.
    // Unmeasured pixels have transmission in channel four. Where a measured
    // depth is present, prefer material close to the observed surface instead.
    float opening = inverseDepth > 0.f ? 0.f : fourth * factor;
    float crossed = fourth <= .5f && fourth + opening > .5f;
    price += .16f * opening * opening + .025f * crossed;
    price += .12f * fmaxf(-alphaGradient, 0.f);
    float support = fmaxf(0.f, 1.f - 8.f * fabsf(z * inverseDepth - 1.f));
    return price + .05f * support * mass * mass;
}

template <bool record>
DEVICE_INLINE void
accumulateBackward(const ProjectedSplat* __restrict__ projected, const U64* __restrict__ order,
                   const int2* __restrict__ bounds, int width, int height,
                   const float2* __restrict__ depths, int guideWidth, int guideHeight,
                   float surface, const float4* __restrict__ prediction,
                   const int* __restrict__ lastHit, const float4* __restrict__ pixelGradient,
                   Sum* __restrict__ gradients, unsigned* invalid, const float4* moments) {
    int thread = threadIdx.x;
    int x = blockIdx.x * TILE_SIDE + tileX(thread), y = blockIdx.y * TILE_SIDE + tileY(thread),
        pixel = y * width + x;
    bool valid = x < width && y < height;
    int2 range = bounds[blockIdx.y * gridDim.x + blockIdx.x];
    int stop = valid ? lastHit[pixel] : range.x;
    __shared__ ProjectedSplat tile[TILE_PIXELS];
    __shared__ int ids[TILE_PIXELS];
    float4 lossGradient = valid ? pixelGradient[pixel] : make_float4(0, 0, 0, 0),
           rendered = valid ? prediction[pixel] : make_float4(0, 0, 0, 0);
    Vec3 rgbGradient = xyz(lossGradient);
    float2 guide = sampleGuide(depths, guideWidth, guideHeight, x, y, width, height);
    float transmittance = 1.f;
    Vec3 suffix = xyz(rendered);
    float structure = (record && valid && moments) ? moments[pixel].z : 0.f;
    // Dot of the remaining premultiplied color with the pixel adjoint.
    // On a ray with no guide, depthCost and its derivative are zero. The
    // fourth term then stays in the tail, exactly like a constant background.
    // This supplies the coverage derivative without a second visibility pass.
    float remaining = dot(rgbGradient, xyz(rendered)) + lossGradient.w * rendered.w;
    for (int batch = range.x; batch < range.y; batch += TILE_PIXELS) {
        if (__syncthreads_count(stop > batch) == 0)
            break;
        if (batch + thread < range.y) {
            int i = order[batch + thread] & INDEX_MASK;
            ids[thread] = i;
            tile[thread] = projected[i];
        }
        __syncthreads();
        int end = min(range.y - batch, TILE_PIXELS);
        for (int base = 0; base < end; base += 32) {
            if (!__any_sync(0xffffffffu, batch + base < stop))
                break;
            unsigned bits = candidates(tile, base, end);
            while (bits) {
                int item = base + __ffs(bits) - 1;
                bits &= bits - 1u;
                const ProjectedSplat& splat = tile[item];
                float conicX, conicY,
                    coverage = evaluateAlpha(splat, x + .5f, y + .5f, conicX, conicY);
                bool used = (batch + item < stop && coverage >= MIN_ALPHA);
                unsigned int lanes = __ballot_sync(0xffffffffu, used);
                if (!lanes)
                    continue;

                // Columns 0..3 carry center, depth and logit derivatives. Columns 4..6
                // are screen covariance terms. Column 7 tracks split sensitivity,
                // 8..10 carry RGB derivatives and 11 records visible mass.
                float contribution[12] = {};
                if (used) {
                    float costDerivative;
                    float geometryCost =
                        depthCost(splat.positionOpacity.z, guide, costDerivative, surface);
                    float direct = dot(rgbGradient, nonnegativeRgb(splat.rgbCutoff)) +
                                   lossGradient.w * geometryCost;
                    float mass = transmittance * coverage;

                    // Changing opacity affects every later splat. Subtract this splat first
                    // so remaining describes only the tail behind it.
                    remaining -= mass * direct;
                    float alphaGradient =
                        (coverage >= .999f)
                            ? 0.f
                            : coverage * (transmittance * direct - remaining / (1.f - coverage));
                    contribution[0] = alphaGradient * conicX;
                    contribution[1] = alphaGradient * conicY;
                    contribution[2] =
                        mass * lossGradient.w * costDerivative * splat.positionOpacity.z;
                    contribution[3] = alphaGradient * (1.f - splat.positionOpacity.w);
                    contribution[4] = .5f * contribution[0] * conicX;
                    contribution[5] = contribution[0] * conicY;
                    contribution[6] = .5f * contribution[1] * conicY;
                    if constexpr (record) {
                        contribution[7] = omissionCost(
                            suffix, nonnegativeRgb(splat.rgbCutoff), transmittance, coverage, mass,
                            rendered.w, guide.x, splat.positionOpacity.z, alphaGradient, structure);
                    } else {
                        contribution[7] = fabsf(contribution[0]) + fabsf(contribution[1]);
                    }
                    contribution[8] = splat.rgbCutoff.x > 0.f ? mass * rgbGradient.x : 0.f;
                    contribution[9] = splat.rgbCutoff.y > 0.f ? mass * rgbGradient.y : 0.f;
                    contribution[10] = splat.rgbCutoff.z > 0.f ? mass * rgbGradient.z : 0.f;
                    contribution[11] = mass;
                    transmittance *= 1.f - coverage;
                }
                Sum* destination = gradients + 12 * ids[item];

                // All lanes participate. A single contributing lane adds
                // only zeros, so the same checked reduction serves both cases.
                reduceFields<12, true>(destination, contribution, thread & 31, invalid);
            }
        }
    }
}

extern "C" __global__ void
backward(const ProjectedSplat* __restrict__ projected, const U64* __restrict__ order,
         const int2* __restrict__ bounds, int width, int height, const float2* __restrict__ depths,
         int guideWidth, int guideHeight, float surface, const float4* __restrict__ prediction,
         const int* __restrict__ lastHit, const float4* __restrict__ pixelGradient,
         Sum* __restrict__ gradients, unsigned* invalid) {
    accumulateBackward<false>(projected, order, bounds, width, height, depths, guideWidth,
                              guideHeight, surface, prediction, lastHit, pixelGradient, gradients,
                              invalid, nullptr);
}

extern "C" __global__ void
backward_with_cost(const ProjectedSplat* __restrict__ projected, const U64* __restrict__ order,
                   const int2* __restrict__ bounds, int width, int height,
                   const float2* __restrict__ depths, int guideWidth, int guideHeight,
                   float surface, const float4* __restrict__ prediction,
                   const int* __restrict__ lastHit, const float4* __restrict__ pixelGradient,
                   Sum* __restrict__ gradients, unsigned* invalid, const float4* moments) {
    accumulateBackward<true>(projected, order, bounds, width, height, depths, guideWidth,
                             guideHeight, surface, prediction, lastHit, pixelGradient, gradients,
                             invalid, moments);
}

// Pull the 2D derivatives through projection, covariance, rotation and log scale.
DEVICE_INLINE void projectionGradient(const Camera& camera, int width, int height,
                                      const Gaussian& point, const float* gradient, Vec3& pos,
                                      Vec3& shape, Vec3& torque) {
    Vec3 offset = point.center - camera.center;
    float z = dot(offset, camera.z), sx = dot(offset, camera.x) / z, sy = dot(offset, camera.y) / z;
    Vec3 jacobian[2], axes[3];
    projectionJacobian(camera, width, height, offset, z, jacobian);
    rotationAxes(point.rotation, axes);
    float logScale[3] = {point.logScale.x, point.logScale.y, point.logScale.z}, scaleGradient[3];
    float ax = 0, ay = 0;
    torque = {0, 0, 0};
#pragma unroll
    for (int k = 0; k < 3; k++) {
        float variance = __expf(2 * logScale[k]), dx = dot(jacobian[0], axes[k]),
              dy = dot(jacobian[1], axes[k]);
        float gx = variance * (2 * gradient[4] * dx + gradient[5] * dy),
              gy = variance * (gradient[5] * dx + 2 * gradient[6] * dy);
        scaleGradient[k] = dx * gx + dy * gy;
        torque = torque + cross(axes[k], gx * jacobian[0] + gy * jacobian[1]);
        float axisDepth = dot(axes[k], camera.z);
        ax += gx * axisDepth;
        ay += gy * axisDepth;
    }
    shape = {scaleGradient[0], scaleGradient[1], scaleGradient[2]};
    float gx = gradient[0] - (fabsf(sx) < .65f * width / camera.fx ? ax / z : 0.f);
    float gy = gradient[1] - (fabsf(sy) < .65f * height / camera.fy ? ay / z : 0.f);
    pos = (gx * camera.fx / z) * (camera.x - sx * camera.z) +
          (gy * camera.fy / z) * (camera.y - sy * camera.z) +
          (gradient[2] - (scaleGradient[0] + scaleGradient[1] + scaleGradient[2]) / z) * camera.z;
}

// Differentiate the normalized view direction. Remove the radial component
// before passing the color derivative back to the world position.
DEVICE_INLINE Vec3 directionColorGradient(Vec3 direction, int degree, const float* sh, int index,
                                          int stride, const float* gradient, float* terms) {
    float inverse = rsqrtf(dot(direction, direction));
    direction = direction * inverse;
    shBasis(direction, terms, degree);
    Vec3 derivative = {0, 0, 0};
    int termsCount = (degree + 1) * (degree + 1);
#pragma unroll
    for (int k = 1; k < 16; k++) {
        if (k >= termsCount)
            break;
        int channel = index + k * 3 * stride;
        float grad = sh[channel] * gradient[8] + sh[channel + stride] * gradient[9] +
                     sh[channel + stride * 2] * gradient[10];
        derivative = derivative + shBasisGradient(direction, k) * grad;
    }
    return (derivative - direction * dot(derivative, direction)) * inverse;
}

// Standalone derivative readback for numerical checks. Normal training
// applies these derivatives directly in the optimize kernel.
extern "C" __global__ void parameters(const Gaussian* data, const float* sh, const Camera* camera,
                                      int count, int stride, int degree, int width, int height,
                                      const float* accumulated, float* geometry,
                                      float* appearance) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    const float* gradient = accumulated + 12 * index;
    if (gradient[11] == 0.f)
        return;
    Gaussian point = data[index];
    Vec3 positionGradient, scaleGradient, torque;
    float terms[16];
    projectionGradient(*camera, width, height, point, gradient, positionGradient, scaleGradient,
                       torque);
    positionGradient =
        positionGradient + directionColorGradient(point.center - camera->center, degree, sh, index,
                                                  stride, gradient, terms);
    float* row = geometry + index * 10;
    row[0] = positionGradient.x;
    row[1] = positionGradient.y;
    row[2] = positionGradient.z;
    row[3] = gradient[3];
    row[4] = scaleGradient.x;
    row[5] = scaleGradient.y;
    row[6] = scaleGradient.z;
    row[7] = torque.x;
    row[8] = torque.y;
    row[9] = torque.z;
    for (int k = 0; k < (degree + 1) * (degree + 1); k++) {
        for (int j = 0; j < 3; j++)
            appearance[(k * 3 + j) * stride + index] = terms[k] * gradient[8 + j];
    }
}
