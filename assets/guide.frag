#version 430 core
// Accumulate log depth, squared log depth and guide support for Clear view.

in vec2 coord;
flat in vec4 tint;
flat in float affinity, depthLog;
out vec4 support;

void main() {
    float opacity = min(.999, tint.a * exp(-.5 * dot(coord, coord)));
    if (opacity < .00392156863)
        discard;
    // Only for the depth estimate. Six repeated layers favor the first
    // coherent surface. Original alpha is used for every color measurement.
    float transmittance = 1. - opacity * affinity;
    float weight = 1. - transmittance * transmittance * transmittance * transmittance *
                            transmittance * transmittance;
    support = vec4(depthLog, depthLog * depthLog, affinity, 1.) * weight;
}
