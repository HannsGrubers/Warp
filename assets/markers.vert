#version 430 core
// Draw optional edit guides from the same ellipses as picking and color.
// The ID list is independent of the depth sort and never modifies it.
struct Ellipse {
    vec4 pixelAndAxis;
    vec4 shapeAndAlpha;
    vec4 color;
};
layout(std430, binding = 2) readonly buffer Projected {
    Ellipse ellipses[];
};
layout(std430, binding = 3) readonly buffer Selected {
    uint marked[];
};
uniform vec2 screen;
uniform int rings;
uniform float cutoff;

void main() {
    uint id = marked[gl_InstanceID];
    Ellipse ellipse = ellipses[id];
    vec4 axes = ellipse.pixelAndAxis;
    float alpha = ellipse.shapeAndAlpha.w;
    if (alpha <= 0. || (rings != 0 && alpha <= cutoff)) {
        gl_Position = vec4(2., 2., 0., 1.);
        return;
    }
    vec2 pixel = axes.xy;
    if (rings != 0) {
        float angle = 6.28318530718 * float(gl_VertexID) / 32.;
        vec2 p = vec2(cos(angle), sin(angle)) * sqrt(2. * log(alpha / cutoff));
        pixel += axes.zw * p.x + vec2(0., ellipse.shapeAndAlpha.x * p.y);
    }
    gl_Position = vec4((2. * pixel / screen - 1.) * vec2(1., -1.), 0., 1.);
}
