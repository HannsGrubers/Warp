#version 430 core
// Partition the original contributions into foreground candidates and surface evidence.

in vec2 coord;
flat in vec4 tint;
flat in float affinity, depthLog, risk;
uniform sampler2D guide;
uniform vec2 screen;
layout(location = 0) out vec4 frag;
layout(location = 1) out vec4 loose;
layout(location = 2) out vec4 finish;
layout(location = 3) out vec4 mass;

void main() {
    float opacity = min(.999, tint.a * exp(-.5 * dot(coord, coord)));
    if (opacity < .00392156863)
        discard;
    vec4 guideSample = texture(guide, gl_FragCoord.xy / screen);
    float anchor = guideSample.r / max(guideSample.a, 1.e-7);
    float depthGap = anchor - depthLog;
    // A splat intersecting the supported depth band, however wide, may
    // supply surface finish. A farther splat never becomes a replacement.
    float band = 1. - smoothstep(.075, .16, abs(depthGap));
    float nearSide = depthGap > 0. ? 1. - band : 0.;
    float candidate = risk * smoothstep(.178, .322, depthGap) * (1. - smoothstep(.4, .75, opacity));
    // These four targets must use the SAME source alpha. Original
    // transmittance therefore weights every term, including hidden layers.
    frag = vec4(tint.rgb * opacity, opacity);
    loose = vec4(tint.rgb * (opacity * candidate), opacity);
    finish = vec4(tint.rgb * (opacity * band), opacity);
    mass = vec4(vec3(candidate, band, nearSide) * opacity, opacity);
}
