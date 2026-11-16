#version 300 es
// Gaussian splat fragment shader (GLSL ES 3.00, WebGL2 compatible).
// Output is premultiplied; blending is glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA), back to front.
precision highp float;

flat in vec4 v_color;        // rgb, opacity
in vec2 v_uv;                // offset from the centre in units of sigma (quad eigen-basis)

uniform vec2 u_alpha_limits; // x: alpha_min (discard below), y: alpha_max (clamp)

out vec4 frag_color;

void main() {
    float alpha = min(u_alpha_limits.y, v_color.a * exp(-0.5 * dot(v_uv, v_uv)));
    if (alpha < u_alpha_limits.x) discard;
    frag_color = vec4(v_color.rgb * alpha, alpha);
}
