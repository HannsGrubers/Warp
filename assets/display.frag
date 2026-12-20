#version 430 core
// Resolve the premultiplied image over a background. The alpha coverage remains unchanged.

uniform sampler2D result;
uniform sampler2D confidenceMap, loose, finish, mass;
uniform float clarity, captureGain;
uniform vec3 background;
uniform vec3 center, rx, ry, rz;
uniform vec2 focal, screen, principal;
uniform int grid, highlight;
uniform float spacing;
in vec2 uv;
out vec4 frag;

float line(float pos, float dx) {
    return 1. - smoothstep(.1, 1.15, abs(pos) / max(dx, .000001));
}

float lines(vec2 p) {
    vec2 k = abs(fract(p - .5) - .5) / max(fwidth(p), vec2(.000001));
    return 1. - min(min(k.x, k.y), 1.);
}

vec3 floorGrid(vec3 col) {
    vec2 pix = (vec2(uv.x, 1. - uv.y) * screen - principal) / focal;
    vec3 dir = rz + rx * pix.x + ry * pix.y;
    float t = -center.z / dir.z;
    vec2 p = (center.xy + t * dir.xy) / spacing;
    float small = lines(p), big = lines(p * .1);
    vec2 dv = fwidth(p);
    float fade = (1. - smoothstep(.3, 1.5, max(dv.x, dv.y))) *
                 (1. - smoothstep(20., 110., abs(t / spacing)));
    vec3 result = mix(col, vec3(.12), max(.45 * small, .7 * big));
    result = mix(result, vec3(.62), .24 * small + .19 * big);
    result = mix(result, vec3(.77, .23, .27), .86 * line(p.y, dv.y));
    result = mix(result, vec3(.32, .62, .20), .86 * line(p.x, dv.x));
    return mix(col, result, t > 0. ? fade : 0.);
}

void main() {
    vec4 sampleColor = texture(result, uv);
    float corrected = 0.;
    // Transfer only supported color at the same pixel. Keep the original coverage.
    if (clarity > 0.) {
        vec3 contributions = texture(mass, uv).rgb;
        vec2 cell = 1.48 / vec2(textureSize(confidenceMap, 0));
        float trust = 0.;
        for (int y = -1; y <= 1; y++)
            for (int x = -1; x <= 1; x++) {
                float weightSample = (x == 0 ? 2. : 1.) * (y == 0 ? 2. : 1.);
                trust += weightSample * texture(confidenceMap, uv + vec2(x, y) * cell).r;
            }
        trust *= 1. / 16.;
        float cover = contributions.g / max(.0001, 1. - contributions.b);
        // Never borrow from a neighboring pixel. A local veto still applies
        // at actual openings, no matter how well supported nearby pixels are.
        float amount =
            clarity * trust * smoothstep(.12, .46, cover) * smoothstep(.002, .035, contributions.g);
        vec3 supported = texture(finish, uv).rgb / max(.0001, contributions.g);
        sampleColor.rgb += amount * (contributions.r * supported - texture(loose, uv).rgb);
        corrected = amount * contributions.r;
    }
    // Optional reversal of the fitted tone curve at an actual training
    // camera. A new free angle has no recorded exposure. Keep the backdrop.
    if (captureGain != 1. && sampleColor.a > .00001) {
        vec3 unpremultiplied = clamp(sampleColor.rgb / sampleColor.a, vec3(0.), vec3(1.));
        sampleColor.rgb = sampleColor.a * unpremultiplied * captureGain /
                          (vec3(1.) + (captureGain - 1.) * unpremultiplied);
    }
    if (highlight != 0) {
        float weight = corrected / max(sampleColor.a, .0001);
        vec3 amber = vec3(1., .39, .045) * sampleColor.a;
        sampleColor.rgb = mix(sampleColor.rgb, amber, .92 * sqrt(clamp(weight, 0., 1.)));
    }
    vec3 backgroundColor = grid > 0 ? floorGrid(background) : background;
    frag = vec4(sampleColor.rgb + (1. - sampleColor.a) * backgroundColor, 1.);
}
