#version 430 core
// Reuse the viewer's actual projected ellipses, clipping and depth order.
// With blending disabled the nearest fragment above the cutoff wins.
// 0 is empty. Integer IDs plus one are exact in float32 for Warp's 8M limit.
in vec2 coord;
flat in vec4 tint;
flat in uint rowId;
uniform float cutoff;
layout(location = 0) out float hit;
void main() {
    if (tint.a * exp(-.5 * dot(coord, coord)) < cutoff)
        discard;
    hit = float(rowId + 1u);
}
