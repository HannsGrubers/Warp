#version 430 core
// Estimate local reliability from depth spread and supported coverage.

// Low-resolution confidence only. No source or surface color enters this pass.
uniform sampler2D guide, mass;
uniform vec2 stepUV;
in vec2 uv;
out float consensus;

void main() {
    float total = 0.;
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++) {
            vec2 sampleUV = uv + stepUV * ((vec2(x, y) - 1.5) * .25);
            vec4 guideSample = texture(guide, sampleUV);
            vec3 contributions = texture(mass, sampleUV).rgb;
            float meanDepth = guideSample.r / max(guideSample.a, 1.e-7);
            float depthSpread =
                sqrt(max(0., guideSample.g / max(guideSample.a, 1.e-7) - meanDepth * meanDepth));
            float cover = contributions.g / max(.0001, 1. - contributions.b);
            total += smoothstep(.55, .98, guideSample.a) *
                     (1. - smoothstep(.05, .32, depthSpread)) * smoothstep(.29, .76, cover);
        }
    consensus = total / 16.;
}
