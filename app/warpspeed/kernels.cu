// Warpspeed training renderer. CUDA is compiled from source with CuPy/NVRTC.
// Entry points are resolved by name from engine.py. A block covers 16 x 16
// pixels and the center of the first pixel is (0.5, 0.5).
using U64 = unsigned long long;
constexpr int TILE_SIDE = 16;
constexpr int TILE_PIXELS = TILE_SIDE * TILE_SIDE;
// Before sorting, each key carries the raster tile, depth and logical row.
// After sorting we can replace its low word with the physical storage row.
// Use the same ordering for packed and ordinary layouts.
constexpr U64 INDEX_MASK = 0xffffffffULL;
constexpr int DEPTH_BITS = 29;
constexpr float MIN_ALPHA = 1.f / 255.f;

struct Vec3 {
    float x, y, z;
};

// Rows are shared with engine.Model and evidence.build. Keep this order in sync
// with the Python allocations and the field table in docs/Warpspeed.md.
struct Gaussian {
    Vec3 center;
    float opacityLogit;
    Vec3 logScale;
    float age;       // Number of optimizer updates supported by visible pixels.
    float4 rotation; // Scalar first, stored as w, x, y, z in CUDA's x, y, z, w lanes.
};

struct Camera {
    Vec3 center;
    Vec3 x, y, z; // Rows of world-to-camera rotation.
    float fx, fy, cx, cy, nearZ, world;
};

struct ProjectedSplat {
    float4 positionOpacity; // Pixel center, camera depth, peak opacity.
    float4 conic;           // Inverse covariance xx, xy, yy and conservative patch cutoff.
    float4 rgbCutoff;       // View-dependent RGB and squared Mahalanobis cutoff.
};

struct SurfaceGuide {
    Vec3 center;
    float reliability;
    Vec3 normal;
    float planarity;
    float radius, uncertainty, lateralLimit, maxScale;
};

static_assert(sizeof(Gaussian) == 12 * sizeof(float), "Gaussian row layout changed");
static_assert(sizeof(Camera) == 18 * sizeof(float), "Camera row layout changed");
static_assert(sizeof(ProjectedSplat) == 12 * sizeof(float), "Projection row layout changed");
static_assert(sizeof(SurfaceGuide) == 12 * sizeof(float), "Guide row layout changed");

#define DEVICE_INLINE __device__ __forceinline__

DEVICE_INLINE Vec3 vec3(float a, float b, float c) {
    return {a, b, c};
}

DEVICE_INLINE Vec3 xyz(float4 a) {
    return {a.x, a.y, a.z};
}

DEVICE_INLINE Vec3 operator+(Vec3 a, Vec3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

DEVICE_INLINE Vec3 operator-(Vec3 a, Vec3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

DEVICE_INLINE Vec3 operator*(Vec3 a, float b) {
    return {a.x * b, a.y * b, a.z * b};
}

DEVICE_INLINE Vec3 operator*(float b, Vec3 a) {
    return a * b;
}

DEVICE_INLINE float dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

DEVICE_INLINE float length3(Vec3 a) {
    return sqrtf(dot(a, a));
}

DEVICE_INLINE Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

DEVICE_INLINE float clamp1(float v, float a, float b) {
    return fmaxf(a, fminf(v, b));
}

DEVICE_INLINE int clampIndex(int x, int lo, int hi) {
    return max(lo, min(x, hi));
}

DEVICE_INLINE float sigmoid(float x) {
    return 1.f / (1.f + __expf(-x));
}

DEVICE_INLINE void rotationAxes(float4 q, Vec3* axes) {
    float w = q.x, x = q.y, y = q.z, z = q.w;
    axes[0] = {1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)};
    axes[1] = {2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)};
    axes[2] = {2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)};
}

DEVICE_INLINE float4 updateRotation(float4 q, Vec3 rotationStep) {
    // World-space tangent update. Retraction uses a normalized small rotation.
    Vec3 vectorPart = {q.y, q.z, q.w};
    float nextScalar = q.x - .5f * dot(rotationStep, vectorPart);
    Vec3 nextVector = vectorPart + .5f * (rotationStep * q.x + cross(rotationStep, vectorPart));
    float invNorm = rsqrtf(nextScalar * nextScalar + dot(nextVector, nextVector));
    return make_float4(nextScalar * invNorm, nextVector.x * invNorm, nextVector.y * invNorm,
                       nextVector.z * invNorm);
}

// Real spherical harmonics through degree three. The ordering also determines
// which rows of the SH buffer correspond to each basis function.
DEVICE_INLINE void shBasis(Vec3 direction, float* terms, int degree) {
    float x = direction.x, y = direction.y, z = direction.z, xx = x * x, yy = y * y, zz = z * z;
    terms[0] = .28209479177f;
    if (!degree)
        return;
    terms[1] = -.488602512f * y;
    terms[2] = .488602512f * z;
    terms[3] = -.488602512f * x;
    if (degree < 2)
        return;
    terms[4] = 1.09254843f * x * y;
    terms[5] = -1.09254843f * y * z;
    terms[6] = .315391565f * (2 * zz - xx - yy);
    terms[7] = -1.09254843f * x * z;
    terms[8] = .546274215f * (xx - yy);
    if (degree < 3)
        return;
    terms[9] = -.59004359f * y * (3 * xx - yy);
    terms[10] = 2.890611443f * x * y * z;
    terms[11] = -.457045799f * y * (4 * zz - xx - yy);
    terms[12] = .373176333f * z * (2 * zz - 3 * xx - 3 * yy);
    terms[13] = -.457045799f * x * (4 * zz - xx - yy);
    terms[14] = 1.44530572f * z * (xx - yy);
    terms[15] = -.59004359f * x * (xx - 3 * yy);
}

// Derivative of the same basis with respect to direction. The constant term vanishes.
DEVICE_INLINE Vec3 shBasisGradient(Vec3 direction, int term) {
    float x = direction.x, y = direction.y, z = direction.z, xx = x * x, yy = y * y, zz = z * z;
    switch (term) {
        case 1:
            return {0, -.488602512f, 0};
        case 2:
            return {0, 0, .488602512f};
        case 3:
            return {-.488602512f, 0, 0};
        case 4:
            return vec3(y, x, 0) * 1.09254843f;
        case 5:
            return vec3(0, z, y) * -1.09254843f;
        case 6:
            return vec3(-2 * x, -2 * y, 4 * z) * .315391565f;
        case 7:
            return vec3(z, 0, x) * -1.09254843f;
        case 8:
            return vec3(x, -y, 0) * 1.09254843f;
        case 9:
            return vec3(6 * x * y, 3 * xx - 3 * yy, 0) * -.59004359f;
        case 10:
            return vec3(y * z, x * z, x * y) * 2.890611443f;
        case 11:
            return vec3(-2 * x * y, 4 * zz - xx - 3 * yy, 8 * y * z) * -.457045799f;
        case 12:
            return vec3(-6 * x * z, -6 * y * z, 6 * zz - 3 * xx - 3 * yy) * .373176333f;
        case 13:
            return vec3(4 * zz - 3 * xx - yy, -2 * x * y, 8 * x * z) * -.457045799f;
        case 14:
            return vec3(2 * x * z, -2 * y * z, xx - yy) * 1.44530572f;
        case 15:
            return vec3(3 * xx - 3 * yy, -6 * x * y, 0) * -.59004359f;
        default:
            return {0, 0, 0};
    }
}

// Clip the slopes used for covariance propagation near the image boundary.
// The center itself still uses the full perspective projection.
DEVICE_INLINE void projectionJacobian(const Camera& camera, int width, int height, Vec3 offset,
                                      float depth, Vec3* rows) {
    float sx = dot(offset, camera.x) / depth, sy = dot(offset, camera.y) / depth;
    float limitX = .65f * width / camera.fx, limitY = .65f * height / camera.fy;
    rows[0] = (camera.x - camera.z * clamp1(sx, -limitX, limitX)) * (camera.fx / depth);
    rows[1] = (camera.y - camera.z * clamp1(sy, -limitY, limitY)) * (camera.fy / depth);
}

// A compact occupancy mask lets the sort skip the empty corners of
// a well-conditioned ellipse. A negative limit uses the full rectangle.
DEVICE_INLINE unsigned coveredTiles(int left, int top, int w, int h, float x, float y, float4 q) {
    if (q.w < 0.f || w < 2 || h < 2 || w * h > 32)
        return ~0u;
    // Minimize on the two facing edges of the pixel-center rectangle.
    // If the center is inside the rectangle, this gives zero. Use the same
    // padded conic cutoff as the 8 x 4 predicate in candidates() below.
    unsigned mask = 0;
    float a = q.x, b = q.y, c = q.z;
    float slopeX = -b / a, slopeY = -b / c;
    for (int row = 0; row < h; ++row) {
        float dy = (top + row) * 16.f + 8.f - y;
        float py = dy - clamp1(dy, -7.5f, 7.5f);
        for (int col = 0; col < w; ++col) {
            float dx = (left + col) * 16.f + 8.f - x;
            float px = dx - clamp1(dx, -7.5f, 7.5f);
            float yy = clamp1(slopeY * px, dy - 7.5f, dy + 7.5f);
            float xx = clamp1(slopeX * py, dx - 7.5f, dx + 7.5f);
            float first = px * (a * px + b * yy) + yy * (b * px + c * yy);
            float second = xx * (a * xx + b * py) + py * (b * xx + c * py);
            if (!(fminf(first, second) > q.w))
                mask |= 1u << (row * w + col);
        }
    }
    return mask;
}

// One thread per live point. A rejected point must contribute zero tile keys.
DEVICE_INLINE int projectOne(const Gaussian* points, const float* sh, const Camera* cameraPtr,
                             int index, int stride, int degree, int width, int height,
                             ProjectedSplat* projected, int4* boxes) {
    const Camera& camera = *cameraPtr;
    Gaussian point = points[index];
    Vec3 offset = point.center - camera.center;
    float depth = dot(offset, camera.z);
    float opacity = sigmoid(point.opacityLogit);
    // Prevent a nonfinite or signed value from corrupting a packed tile ID.
    if (!(depth > 0.f && depth >= camera.nearZ && isfinite(depth)) || opacity <= MIN_ALPHA)
        return 0;
    float x = camera.cx + camera.fx * dot(offset, camera.x) / depth,
          y = camera.cy + camera.fy * dot(offset, camera.y) / depth;
    Vec3 jacobian[2], axes[3];
    projectionJacobian(camera, width, height, offset, depth, jacobian);
    rotationAxes(point.rotation, axes);

    // Project the three rotated axes separately. The diagonal 0.3 adds a subpixel footprint.
    float xx = .3f, xy = 0.f, yy = .3f;
    float scale[3] = {point.logScale.x, point.logScale.y, point.logScale.z};
#pragma unroll
    for (int k = 0; k < 3; k++) {
        float variance = __expf(2 * scale[k]), dx = dot(jacobian[0], axes[k]),
              dy = dot(jacobian[1], axes[k]);
        xx += dx * dx * variance;
        xy += dx * dy * variance;
        yy += dy * dy * variance;
    }
    float determinant = xx * yy - xy * xy;
    if (!(determinant > 0.f) || !isfinite(determinant) ||
        fmaxf(xx, yy) > 1024.f * max(width, height) * max(width, height))
        return 0;

    // Peak opacity times exp(-q/2) falls below 1/255 outside this ellipse.
    float cutoff = 2.f * __logf(opacity * 255.f);
    float radiusX = sqrtf(xx * cutoff), radiusY = sqrtf(yy * cutoff);
    if (x + radiusX < .5f || y + radiusY < .5f || x - radiusX > width - .5f ||
        y - radiusY > height - .5f)
        return 0;
    // The first and last pixel centers sit half a pixel inside a tile.
    // Leave a numerical margin. Extreme projections keep the old full tile box.
    const bool stable = determinant > .001f * xx * yy;
    float pad = stable ? fmaxf(0.f, .475f - .002f * fmaxf(radiusX, radiusY)) : 0.f;
    int left = max(0, (int)floorf((x - radiusX + pad) / TILE_SIDE)),
        right = min((width + TILE_SIDE - 1) / TILE_SIDE,
                    (int)floorf((x + radiusX - pad) / TILE_SIDE) + 1);
    int top = max(0, (int)floorf((y - radiusY + pad) / TILE_SIDE)),
        bottom = min((height + TILE_SIDE - 1) / TILE_SIDE,
                     (int)floorf((y + radiusY - pad) / TILE_SIDE) + 1);
    if (right <= left || bottom <= top)
        return 0;
    float terms[16];
    shBasis(offset * rsqrtf(dot(offset, offset)), terms, degree);
    Vec3 rgb = {.5f, .5f, .5f};
#pragma unroll
    for (int k = 0; k < 16; k++) {
        if (k >= (degree + 1) * (degree + 1))
            break;
        int channel = 3 * k * stride + index;
        rgb = rgb + vec3(sh[channel], sh[channel + stride], sh[channel + 2 * stride]) * terms[k];
    }

    // This guard is only for the cheap rectangle test. evaluateAlpha uses
    // the original cutoff. A negative limit always falls back to pixel tests.
    float limit = stable ? cutoff * 1.0075f + .01f : -1.f;
    projected[index] = {make_float4(x, y, depth, opacity),
                        make_float4(yy / determinant, -xy / determinant, xx / determinant, limit),
                        make_float4(rgb.x, rgb.y, rgb.z, cutoff)};
    int w = right - left, h = bottom - top, area = w * h;
    unsigned mask = coveredTiles(left, top, w, h, x, y, projected[index].conic);
    // One bit per tile in a box of up to 32 cells, row-major. ~0u means
    // emit the full box, including large or uncertain projections.
    int used = mask == ~0u ? area : __popc(mask);
    if (used == area)
        mask = ~0u;
    boxes[index] = make_int4(left, top, (h << 16) | w, int(mask));
    return used;
}

extern "C" __global__ void project(const Gaussian* __restrict__ points,
                                   const float* __restrict__ sh,
                                   const Camera* __restrict__ cameraPtr, int count, int stride,
                                   int degree, int width, int height,
                                   ProjectedSplat* __restrict__ projected, int4* __restrict__ boxes,
                                   int* __restrict__ counts, const int* __restrict__ visit) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= count)
        return;
    counts[slot] =
        projectOne(points, sh, cameraPtr, slot, stride, degree, width, height, projected, boxes);
}

// Use the original two-bit depth quantization at *every* allocation.
// A large photo and a large row count may need more than 64 total bits.
// In that case subtract the near plane's quantized value. A 27-bit delta
// spans 64 powers of two. Test the difference before shifting into a key.
// Subtraction cannot disturb depth ties or the order of valid depths.
DEVICE_INLINE void emitOne(const ProjectedSplat* projected, const int4* rectangles, int index,
                           int cursor, int tilesAcross, U64* pairs, int bits, int logical,
                           unsigned nearCode, unsigned* invalid) {
    int tileShift = nearCode ? 50 : bits + DEPTH_BITS;
    int4 box = rectangles[index];
    unsigned code = (__float_as_uint(projected[index].positionOpacity.z) >> 2) - nearCode;
    if (nearCode && code >= (1u << (tileShift - bits))) {
        atomicOr(invalid, 2u);
        return;
    }
    U64 depthAndIndex = (U64(code) << bits) | unsigned(logical);
    // The box keeps its original 16-byte footprint. Its third word stores
    // two small dimensions and the fourth is the optional occupancy mask.
    int w = box.z & 65535, h = box.z >> 16;
    unsigned mask = unsigned(box.w);
    if (mask == ~0u) {
        for (int y = box.y; y < box.y + h; y++)
            for (int x = box.x; x < box.x + w; x++)
                pairs[cursor++] = ((U64)(y * tilesAcross + x) << tileShift) | depthAndIndex;
    } else {
        while (mask) {
            unsigned k = __ffs(mask) - 1;
            unsigned y = k / (unsigned)w;
            unsigned x = k - y * w;
            pairs[cursor++] =
                ((U64)((box.y + y) * tilesAcross + box.x + x) << tileShift) | depthAndIndex;
            mask &= mask - 1;
        }
    }
}

extern "C" __global__ void emit(const ProjectedSplat* projected, const int4* rectangles,
                                const U64* offsets, int count, int tilesAcross, U64* pairs,
                                int bits, unsigned nearCode, unsigned* invalid) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    // The host has now checked the total against the 36M intersection guard.
    int cursor = index ? int(offsets[index - 1]) : 0;
    if (cursor == int(offsets[index]))
        return;
    emitOne(projected, rectangles, index, cursor, tilesAcross, pairs, bits, index, nearCode,
            invalid);
}

// Device memory is little-endian. Adjacent threads read ONLY the high
// word of a neighbor. Each low word has one reader/writer and can be
// replaced in-place without a second pass, extra keys or depth rounding.
extern "C" __global__ void ranges(unsigned* __restrict__ words, int pairCount,
                                  int2* __restrict__ bounds, int bits,
                                  const int* __restrict__ owners, int tileShift) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairCount)
        return;
    int high = 2 * i + 1;
    int shift = tileShift - 32;
    unsigned tile = words[high] >> shift;
    if (i == 0 || (words[high - 2] >> shift) != tile)
        bounds[tile].x = i;
    if (i + 1 == pairCount || (words[high + 2] >> shift) != tile)
        bounds[tile].y = i + 1;
    unsigned logical = words[2 * i] & ((1u << bits) - 1u);
    words[2 * i] = owners ? unsigned(owners[logical]) : logical;
}

DEVICE_INLINE Vec3 nonnegativeRgb(float4 v) {
    return {fmaxf(v.x, 0.f), fmaxf(v.y, 0.f), fmaxf(v.z, 0.f)};
}

// Multiply the inverse covariance by the pixel offset. Backward reuses both components.
DEVICE_INLINE float evaluateAlpha(const ProjectedSplat& splat, float x, float y, float& conicX,
                                  float& conicY) {
    float deltaX = x - splat.positionOpacity.x, deltaY = y - splat.positionOpacity.y;
    conicX = deltaX * splat.conic.x + deltaY * splat.conic.y;
    conicY = deltaX * splat.conic.y + deltaY * splat.conic.z;
    float distanceSquared = deltaX * conicX + deltaY * conicY;
    if (distanceSquared > splat.rgbCutoff.w || distanceSquared < 0.f)
        return 0.f;
    return fminf(.999f, splat.positionOpacity.w * __expf(-.5f * distanceSquared));
}

// Soft empty interval and a narrow return around a trusted depth.
// This cost becomes zero behind the measured band. Unmeasured rays
// contribute no geometric penalty.
DEVICE_INLINE float depthCost(float depth, float2 guide, float& derivative, float surface) {
    derivative = 0.f;
    if (guide.x <= 0.f)
        return 0.f;
    float relativeDepth = depth * guide.x; // guide.x holds inverse depth
    float inFront = clamp1((.93f - relativeDepth) * 6.25f, 0.f, 1.f);
    float nearSurface = clamp1(1.f - fabsf(relativeDepth - 1.f) * 10.f, 0.f, 1.f);
    derivative =
        (-37.5f * inFront * (1.f - inFront) +
         surface * 60.f * nearSurface * (1.f - nearSurface) * copysignf(1.f, relativeDepth - 1.f)) *
        guide.x;
    return inFront * inFront * (3.f - 2.f * inFront) -
           surface * nearSurface * nearSurface * (3.f - 2.f * nearSurface);
}

// Map each warp to an 8 by 4 patch. Forward and backward must agree on pixel order.
DEVICE_INLINE int tileX(int lane) {
    return (lane & 7) + 8 * ((lane >> 5) & 1);
}

DEVICE_INLINE int tileY(int lane) {
    return ((lane >> 3) & 3) + 4 * (lane >> 6);
}

DEVICE_INLINE float2 sampleGuide(const float2* depths, int guideWidth, int guideHeight, int x,
                                 int y, int width, int height) {
    return depths[min(guideHeight - 1, (2 * y + 1) * guideHeight / (2 * height)) * guideWidth +
                  min(guideWidth - 1, (2 * x + 1) * guideWidth / (2 * width))];
}

// Every CUDA warp covers one 8 by 4 rectangle. One lane tests each
// candidate against the rectangle, then all lanes walk the surviving
// bits in their original depth order. The exact per-pixel test still runs.
DEVICE_INLINE unsigned candidates(const ProjectedSplat* data, int base, int end) {
    int t = threadIdx.x;
    int row = base + (t & 31);
    bool intersects = row < end;
    if (intersects) {
        // Minimize the positive quadratic over the pixel-center rectangle.
        // From the ellipse center, the closest point is either inside the
        // rectangle or on one of its two facing edges. For each such edge,
        // fix one coordinate, minimize in the other and clamp to the edge.
        const ProjectedSplat& s = data[row];
        float cx = float(blockIdx.x * TILE_SIDE + 8 * ((t >> 5) & 1) + 4);
        float cy = float(blockIdx.y * TILE_SIDE + 4 * (t >> 6) + 2);
        float dx = cx - s.positionOpacity.x;
        float dy = cy - s.positionOpacity.y;
        float px = dx - clamp1(dx, -3.5f, 3.5f);
        float py = dy - clamp1(dy, -1.5f, 1.5f);
        float a = s.conic.x, b = s.conic.y, c = s.conic.z;
        float y = clamp1(-b * px / c, dy - 1.5f, dy + 1.5f);
        float x = clamp1(-b * py / a, dx - 3.5f, dx + 3.5f);
        float q1 = px * (a * px + b * y) + y * (b * px + c * y);
        float q2 = x * (a * x + b * py) + py * (b * x + c * py);
        intersects = s.conic.w < 0.f || !(fminf(q1, q2) > s.conic.w);
    }
    return __ballot_sync(0xffffffffu, intersects);
}

// Walk front to back. Out-of-image threads still participate in block barriers.
// Store an exclusive cutoff per pixel so backward replays only the contributing prefix.
template <bool inspectLayers>
DEVICE_INLINE void
composite(const ProjectedSplat* __restrict__ projected, const U64* __restrict__ order,
          const int2* __restrict__ bounds, int width, int height, const float2* __restrict__ depths,
          int guideWidth, int guideHeight, float surface, float4* __restrict__ prediction,
          int* __restrict__ lastHit, float* layerTransmission) {
    int thread = threadIdx.x;
    int x = blockIdx.x * TILE_SIDE + tileX(thread), y = blockIdx.y * TILE_SIDE + tileY(thread),
        pixel = y * width + x;
    bool live = x < width && y < height, valid = live;
    int2 range = bounds[blockIdx.y * gridDim.x + blockIdx.x];
    __shared__ ProjectedSplat tile[TILE_PIXELS];
    float transmittance = 1.f, geometryCost = 0.f;
    Vec3 rgb = {0, 0, 0};
    float2 guide = sampleGuide(depths, guideWidth, guideHeight, x, y, width, height);
    // During the export pass only, retain transmission through the
    // first plausible surface. Prefer measured depth. Without a measured
    // return, a prefix covering a third of the ray can *propose* a layer.
    // Multiple real depth observations must still approve the correction.
    float depthLimit = (inspectLayers && guide.x > 0.f) ? 1.12f / guide.x : 0.f;
    float through = 1.f;
    int stop = range.x;
    for (int batch = range.x; batch < range.y; batch += TILE_PIXELS) {
        if (__syncthreads_count(live) == 0)
            break;
        if (batch + thread < range.y)
            tile[thread] = projected[order[batch + thread] & INDEX_MASK];
        __syncthreads();
        int end = min(range.y - batch, TILE_PIXELS);
        for (int base = 0; base < end; base += 32) {
            if (!__any_sync(0xffffffffu, live))
                break;
            unsigned bits = candidates(tile, base, end);
            if (live)
                while (bits) {
                    int item = base + __ffs(bits) - 1;
                    bits &= bits - 1u;
                    const ProjectedSplat& splat = tile[item];
                    float conicX, conicY;
                    float coverage = evaluateAlpha(splat, x + .5f, y + .5f, conicX, conicY);
                    if (coverage < MIN_ALPHA)
                        continue;
                    float mass = transmittance * coverage;
                    rgb = rgb + nonnegativeRgb(splat.rgbCutoff) * mass;
                    transmittance *= 1.f - coverage;
                    if constexpr (inspectLayers) {
                        float z = splat.positionOpacity.z;
                        if (depthLimit == 0.f && transmittance <= 2.f / 3.f)
                            depthLimit = 1.12f * z;
                        if (depthLimit == 0.f || z <= depthLimit)
                            through = transmittance;
                    } else {
                        float unusedDerivative;
                        geometryCost += mass * depthCost(splat.positionOpacity.z, guide,
                                                         unusedDerivative, surface);
                    }
                    stop = batch + item + 1;
                    if (transmittance < .0003f) {
                        live = false;
                        break;
                    }
                }
        }
    }
    // A negative surface weight requests opacity. Otherwise the fourth channel
    // carries depth cost where measured and residual transmission on unmeasured rays.
    if (valid) {
        if constexpr (inspectLayers) {
            prediction[pixel] = make_float4(rgb.x, rgb.y, rgb.z, transmittance);
            layerTransmission[pixel] = through;
        } else {
            prediction[pixel] =
                make_float4(rgb.x, rgb.y, rgb.z,
                            surface < 0.f ? 1.f - transmittance
                                          : (guide.x > 0.f ? geometryCost : transmittance));
        }
        lastHit[pixel] = stop;
    }
}

extern "C" __global__ void forward(const ProjectedSplat* __restrict__ projected,
                                   const U64* __restrict__ order, const int2* __restrict__ bounds,
                                   int width, int height, const float2* __restrict__ depths,
                                   int guideWidth, int guideHeight, float surface,
                                   float4* __restrict__ prediction, int* __restrict__ lastHit) {
    composite<false>(projected, order, bounds, width, height, depths, guideWidth, guideHeight,
                     surface, prediction, lastHit, nullptr);
}

// The fourth channel still carries full-ray transmission for color fitting.
// The extra field is detached, used for coverage voting only at export.
extern "C" __global__ void layer_forward(const ProjectedSplat* __restrict__ projected,
                                         const U64* __restrict__ order,
                                         const int2* __restrict__ bounds, int width, int height,
                                         const float2* __restrict__ depths, int guideWidth,
                                         int guideHeight, float surface,
                                         float4* __restrict__ prediction, int* __restrict__ lastHit,
                                         float* layerTransmission) {
    composite<true>(projected, order, bounds, width, height, depths, guideWidth, guideHeight,
                    surface, prediction, lastHit, layerTransmission);
}
