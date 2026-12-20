#version 430 core
layout(location = 0) out vec4 frag;
void main() {
    frag = vec4(vec3(.99, .75, .25) * .64, .64);
}
