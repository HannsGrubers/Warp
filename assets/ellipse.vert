#version 430 core
// Expand a projected ellipse into four corners. The input order is already depth sorted.

// Two packed vectors avoid alignment gaps in std430. Keep both shader declarations identical.
struct Ellipse {
    vec4 pixelAndAxis;  // Center xy and L00, L10.
    vec4 shapeAndAlpha; // L11, cutoff radius, support, peak opacity.
    vec4 color;         // Linear RGB and log depth relative to the orbit distance.
};

layout(std430, binding = 2) readonly buffer Projected {
    Ellipse ellipses[];
};

layout(std430, binding = 3) readonly buffer Order {
    uint ids[];
};

uniform vec2 screen;
out vec2 coord;
flat out vec4 tint;
flat out float affinity, depthLog, risk;
flat out uint rowId;

layout(std430, binding = 7) readonly buffer Evidence {
    vec2 supportInfo[];
};

uniform int guideOnly;

void main() {
    uint id = ids[gl_InstanceID];
    rowId = id;
    Ellipse ellipse = ellipses[id];
    if (ellipse.shapeAndAlpha.w <= 0. || (guideOnly != 0 && ellipse.shapeAndAlpha.z <= 0.)) {
        gl_Position = vec4(2., 2., 0., 1.);
        return;
    }
    vec2 corner = vec2((gl_VertexID & 1) * 2 - 1, (gl_VertexID & 2) - 1);
    coord = corner * ellipse.shapeAndAlpha.y;
    tint = vec4(ellipse.color.rgb, ellipse.shapeAndAlpha.w);
    depthLog = ellipse.color.w;
    affinity = ellipse.shapeAndAlpha.z;
    risk = supportInfo[id].y;
    vec2 pixel = ellipse.pixelAndAxis.xy + ellipse.pixelAndAxis.zw * coord.x +
                 vec2(0., ellipse.shapeAndAlpha.x * coord.y);
    gl_Position = vec4((2. * pixel / screen - 1.) * vec2(1., -1.), 0., 1.);
}
