// Adam with a per-splat count of supported updates, rotations in the world
// tangent space, and an optional proximal step toward a measured support tube.
DEVICE_INLINE float adamStep(float grad, float& m, float& v, float decay, float correction) {
    m = .90f * m + .10f * grad;
    v = decay * v + (1.f - decay) * grad * grad;
    return correction * m * rsqrtf(v + 1.e-14f);
}

DEVICE_INLINE float sq(float a) {
    return a * a;
}

extern "C" __global__ void optimize(Gaussian* data, float* sh, const Camera* cameraPtr, int count,
                                    int stride, int degree, int width, int height, const Sum* grads,
                                    const SurfaceGuide* evidence, float* geometryMean,
                                    float* geometryVariance, float* colorMean, float* colorVariance,
                                    float4* stats, float anneal, float lock, float learning,
                                    float widthGain, float rotationGain, float motionGain,
                                    float colorGain, float dcGain, float opacityGain, float decay,
                                    int pricing, const int* visit) {
    int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= count)
        return;
    if (visit)
        index = visit[index];
    const Sum* row = grads + index * 12;

    // Only visible splats age. A skipped step does not advance their Adam clocks.
    if (readPartial(row[11]) < .002f)
        return;
    Gaussian point = data[index];
    const SurfaceGuide& guide = evidence[index];
    const Camera& camera = *cameraPtr;
    float gradient[12];
#pragma unroll
    for (int f = 0; f < 12; f++)
        gradient[f] = readPartial(row[f]);
    float z = dot(point.center - camera.center, camera.z);
    gradient[2] /= z;
    Vec3 positionGradient, scaleGradient, torque;
    float terms[16];
    projectionGradient(camera, width, height, point, gradient, positionGradient, scaleGradient,
                       torque);
    positionGradient =
        positionGradient + directionColorGradient(point.center - camera.center, degree, sh, index,
                                                  stride, gradient, terms);
    float* first = geometryMean + index * 10;
    float* second = geometryVariance + index * 10;
    float biasCorrection =
        sqrtf(1.f - __powf(.99f, point.age + 1.f)) / (1.f - __powf(.9f, point.age + 1.f));
    float update[10] = {
        positionGradient.x, positionGradient.y, positionGradient.z, gradient[3], scaleGradient.x,
        scaleGradient.y,    scaleGradient.z,    torque.x,           torque.y,    torque.z};
#pragma unroll
    for (int k = 0; k < 10; k++)
        update[k] = adamStep(update[k], first[k], second[k], .99f, biasCorrection);

    // Bound the position step in three ways using local spacing, projected
    // pixel pitch and scene scale. Width and opacity have separate step sizes.
    float posScale = fminf(.075f * guide.radius, 1.65f * z / fmaxf(camera.fx, camera.fy));
    posScale = fminf(posScale, .006f * sqrtf(guide.radius * camera.world));
    float orientLR = .009f * learning * anneal * rotationGain;
    float step = posScale * learning * (anneal * anneal) * motionGain;
    float alphaLR = .047f * anneal * learning * opacityGain;
    float scaleLR = .023f * anneal * learning * widthGain;
    point.center = point.center - vec3(update[0], update[1], update[2]) * step;
    point.opacityLogit = clamp1(point.opacityLogit - alphaLR * update[3] - .00015f, -5.1f, 6.5f);
    point.logScale = point.logScale - vec3(update[4], update[5], update[6]) * scaleLR;
    if (decay > 0.f) {
        float f = decay * anneal;
        point.logScale = point.logScale - vec3(f, f, f);
    }
    point.rotation =
        updateRotation(point.rotation, vec3(update[7], update[8], update[9]) * (-orientLR));
    float minLog = __logf(camera.world * 1.e-5f),
          maxLog = __logf(fmaxf(.12f * camera.world, 3.f * guide.radius));
    if (guide.maxScale > 0.f)
        maxLog = fminf(maxLog, __logf(fmaxf(guide.maxScale, camera.world * 1.e-5f)));
    point.logScale = {clamp1(point.logScale.x, minLog, maxLog),
                      clamp1(point.logScale.y, minLog, maxLog),
                      clamp1(point.logScale.z, minLog, maxLog)};
    if (lock > 0.f && guide.reliability > 0.f) {
        Vec3 displacement = point.center - guide.center;
        float normalDistance = dot(guide.normal, displacement);
        Vec3 normalMotion = guide.normal * normalDistance;
        Vec3 lateral = displacement - normalMotion;
        float length = length3(lateral);
        float strength = lock * guide.reliability;
        float tolerance = guide.uncertainty + (1.f - guide.planarity) * guide.radius * 1.15f;
        // Clamp *excess* only. Tangential displacement is much less penalized.
        Vec3 correction = guide.normal *
                          (normalDistance - clamp1(normalDistance, -tolerance, tolerance)) *
                          (.18f + .82f * guide.planarity);
        correction =
            correction +
            lateral * (.28f * fmaxf(0.f, 1.f - guide.lateralLimit / fmaxf(length, 1.e-9f)));
        point.center = point.center - correction * strength;
        // Limit the footprint normal to a supported plane, independently of
        // which local principal axis has become most aligned with its normal.
        Vec3 axes[3];
        rotationAxes(point.rotation, axes);
        float logs[3] = {point.logScale.x, point.logScale.y, point.logScale.z};
        float normalLimit = __logf(fmaxf(1.e-9f, guide.uncertainty + .45f * guide.radius));
#pragma unroll
        for (int k = 0; k < 3; k++) {
            float normalAlignment = sq(dot(guide.normal, axes[k]));
            logs[k] -= strength * .6f * guide.planarity * normalAlignment * normalAlignment *
                       fmaxf(0.f, logs[k] - normalLimit);
        }
        point.logScale = {logs[0], logs[1], logs[2]};
    }

    // The first three planes are the DC color. Higher SH bands have smaller steps.
    int channels = 3 * (degree + 1) * (degree + 1);
    // A static bound lets the compiler keep all 16 basis values in registers.
    // Lower degrees still update exactly their original channel prefix.
#pragma unroll
    for (int k = 0; k < 48; k++) {
        if (k >= channels)
            break;
        int j = k * stride + index;
        float grad = gradient[8 + (k % 3)] * terms[k / 3];
        float learningRate = learning * (k < 3 ? .038f * dcGain : .0024f * colorGain) * anneal;
        float change = adamStep(grad, colorMean[j], colorVariance[j], .99f, biasCorrection);
        sh[j] = clamp1(sh[j] - learningRate * change, k < 3 ? -2.1f : -.8f, k < 3 ? 2.4f : .8f);
    }
    point.age += 1.f;
    data[index] = point;

    // Persistent split evidence in order: sensitivity, update count, total mass, peak mass.
    float4 history = stats[index];
    float visibleMass = fmaxf(1.f, gradient[11]);
    // Only the voting statistics change. During the fixed camera
    // pass, use the sum and peak of the omission cost instead.
    history.x += pricing ? gradient[7] : gradient[7] * rsqrtf(visibleMass);
    history.y += 1.f;
    history.z += gradient[11];
    history.w = fmaxf(history.w, pricing ? gradient[7] : gradient[11]);
    stats[index] = history;
}

// Each pair owns two disjoint slots. Divide the longest axis and reduce
// opacity. Move the guide centers only along the estimated tangent plane.
extern "C" __global__ void split(Gaussian* data, float* sh, int stride, const U64* parents,
                                 const U64* children, int pairCount, SurfaceGuide* evidence,
                                 float* geometryMean, float* geometryVariance, float* colorMean,
                                 float* colorVariance, float4* stats, int* ancestor, int firstFree,
                                 int compactPair) {
    int pair = blockDim.x * blockIdx.x + threadIdx.x;
    if (pair >= pairCount)
        return;
    int parent = int(unsigned(parents[pair]));
    int child = children ? int(unsigned(children[pair])) : firstFree + pair;
    ancestor[child] = ancestor[parent];
    Gaussian left = data[parent];
    Vec3 axes[3];
    rotationAxes(left.rotation, axes);
    int longestAxis = (left.logScale.x >= left.logScale.y && left.logScale.x >= left.logScale.z)
                          ? 0
                          : (left.logScale.y >= left.logScale.z ? 1 : 2);
    // A reassigned slot should resolve a local detail without greatly
    // increasing overlap. Tighten the two footprints and retain more of the
    // parent's peak opacity. Initial growth uses the standard shape.
    float longest = fmaxf(left.logScale.x, fmaxf(left.logScale.y, left.logScale.z));
    float separation = compactPair ? 0.59f : .56f;
    Vec3 offset = axes[longestAxis] * (separation * __expf(longest));
    float peak = compactPair ? 0.89f : .73f;
    float opacity = fminf(.94f, peak * sigmoid(left.opacityLogit));
    left.opacityLogit = __logf(opacity / (1.f - opacity));
    float along = compactPair ? -__logf(0.59f) : .34f;
    float across = compactPair ? -__logf(0.86f) : .09f;
    left.age = 0.f;
    left.logScale.x -= longestAxis == 0 ? along : across;
    left.logScale.y -= longestAxis == 1 ? along : across;
    left.logScale.z -= longestAxis == 2 ? along : across;
    Gaussian right = left;
    left.center = left.center - offset;
    right.center = right.center + offset;
    data[parent] = left;
    data[child] = right;
    SurfaceGuide anchor = evidence[parent];
    Vec3 tangent = offset - anchor.normal * dot(offset, anchor.normal);
    SurfaceGuide other = anchor;
    anchor.center = anchor.center - tangent;
    other.center = other.center + tangent;
    anchor.reliability *= .90f;
    other.reliability *= .90f;
    anchor.radius *= .83f;
    other.radius *= .83f;
    evidence[parent] = anchor;
    evidence[child] = other;

    // Neither child should inherit an old optimizer direction or split score.
    stats[parent] = stats[child] = make_float4(0, 0, 0, 0);
    for (int v = 0; v < 10; v++)
        geometryMean[10 * parent + v] = geometryVariance[10 * parent + v] =
            geometryMean[10 * child + v] = geometryVariance[10 * child + v] = 0;
    for (int v = 0; v < 48; v++) {
        int src = v * stride + parent, dst = v * stride + child;
        sh[dst] = sh[src];
        colorMean[src] = colorVariance[src] = colorMean[dst] = colorVariance[dst] = 0.f;
    }
}
