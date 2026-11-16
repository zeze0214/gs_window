#version 300 es
// HUD: a_uv.x < 0 marks a solid rectangle, otherwise the font atlas (R8) gives the coverage.
precision mediump float;
in vec2 v_uv;
in vec4 v_color;
uniform sampler2D u_font;
out vec4 frag_color;
void main() {
    float cov = (v_uv.x < 0.0) ? 1.0 : texture(u_font, v_uv).r;
    float a = v_color.a * cov;
    frag_color = vec4(v_color.rgb * a, a);
}
