#version 430 core
// Standard premultiplied splat color. The same alpha cutoff is used by Clear view.

in vec2 coord;
flat in vec4 tint;
layout(location = 0) out vec4 frag;

void main() {
    float opacity = min(.999, tint.a * exp(-.5 * dot(coord, coord)));
    if (opacity < .00392156863)
        discard;
    frag = vec4(tint.rgb * opacity, opacity);
}
