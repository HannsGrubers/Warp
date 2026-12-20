#version 430 core
// X-ray footprint picking. A brush can touch a projected Gaussian even if
// its center is outside the stroke or another splat obscures it completely.
in vec2 coord;
flat in vec4 tint;
flat in uint rowId;
uniform sampler2D stroke;
uniform float cutoff;
layout(std430, binding = 0) buffer Hits {
    uint touched[];
};

void main() {
    if (texelFetch(stroke, ivec2(gl_FragCoord.xy), 0).r > 0. &&
            tint.a * exp(-.5 * dot(coord, coord)) >= cutoff) {
        atomicOr(touched[rowId], 1u);
    }
    discard;
}
