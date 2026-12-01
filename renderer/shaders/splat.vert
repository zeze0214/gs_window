#version 300 es
// Gaussian splat vertex shader (GLSL ES 3.00, WebGL2 compatible).
//
// One instanced quad per Gaussian. Everything is expressed in the SCREEN frame
// (origin = screen centre, +x right, +y up, +z towards the viewer, metres). The view rotation
// is the identity; the only per-frame input is the eye position (principle 4):
//   focal [px]       = eye.z * pixels_per_metre
//   principal point  = foot of the eye on the screen plane
// The 3D covariance was rotated into the screen frame by pack.py, so the 2D covariance is
// J * Sigma * J^T with the 2x3 Jacobian of the off-axis projection.
precision highp float;
precision highp int;

layout(location = 0) in vec2 a_corner;        // quad corner in {-1,+1}^2
layout(location = 1) in vec3 a_pos;           // centre, screen frame [m]
layout(location = 2) in vec3 a_cov_a;         // Sigma xx, xy, xz [m^2]
layout(location = 3) in vec3 a_cov_b;         // Sigma yy, yz, zz
layout(location = 4) in vec4 a_sh0_opacity;   // SH degree-0 coefficients (RGB), activated opacity
layout(location = 5) in vec3 a_sh1_0;         // SH degree-1 coefficients (map frame), only if u_sh_degree >= 1
layout(location = 6) in vec3 a_sh1_1;
layout(location = 7) in vec3 a_sh1_2;
layout(location = 8) in float a_obj;          // object id (0 = none), see scene_meta.json "objects"

uniform vec3 u_eye;              // eye position, screen frame [m], z > 0
uniform vec2 u_viewport;         // render target size [px]
uniform vec2 u_px_per_m;         // (width_px / screen_width_m, height_px / screen_height_m)
uniform vec4 u_params;           // x: quad half-extent [sigma], y: covariance dilation [px^2],
                                 // z: alpha_min, w: frustum clamp margin
uniform vec3 u_near_far_aware;   // x: near [m], y: far [m], z: 1.0 = opacity-aware extent
uniform int u_sh_degree;         // 0 or 1
uniform mat3 u_map_from_screen;  // rotation part (SH directions are evaluated in the map frame)
uniform float u_color_max;       // upper colour clamp (a huge value = no clamp, the gsplat convention)
// Object move (touch drag): the Gaussians of object id k are translated by u_obj_move[k].xyz (screen
// frame [m]) and, while held, brightened by u_obj_move[k].w. Row 0 (no object) stays zero.
const int MAX_OBJECTS = 32;      // = kMaxObjects in splat_renderer.h
uniform vec4 u_obj_move[MAX_OBJECTS];
// Shadow fillers: large Gaussians that training put into the never-seen space behind object k carry the id
// kFillerBase + k (see ObjectDrag::markShadowFillers). They fade out by u_obj_away[k] (0 = object in place,
// 1 = moved away), so a moved object leaves the real background instead of a bright blur.
const int FILLER_BASE = 100;     // = kFillerBase in splat_renderer.h
// Copies of background from beside the hole behind object k (kCopyBase + k) appear by u_obj_away[k].
const int COPY_BASE = 200;       // = kCopyBase in splat_renderer.h
uniform float u_obj_away[MAX_OBJECTS];
// Another camera (the audience view, e.g. looking down from above): positions and covariances are turned into
// its frame, p' = u_view * (p - u_view_origin), and drawn there as through a window at z' = 0. Identity = the
// screen itself.
uniform mat3 u_view;
uniform vec3 u_view_origin;

flat out vec4 v_color;           // rgb, opacity
out vec2 v_uv;                   // position inside the quad in units of sigma

const float SH_C0 = 0.28209479177387814;
const float SH_C1 = 0.4886025119029199;

void main() {
    // A pure translation leaves the covariance unchanged; only the centre moves.
    int obj = int(a_obj + 0.5);
    float hide = 0.0;
    if (obj >= COPY_BASE) {
        int k = obj - COPY_BASE;
        hide = (k > 0 && k < MAX_OBJECTS) ? 1.0 - u_obj_away[k] : 1.0;
        obj = 0;
    } else if (obj >= FILLER_BASE) {
        int k = obj - FILLER_BASE;
        hide = (k > 0 && k < MAX_OBJECTS) ? u_obj_away[k] : 0.0;
        obj = 0;
    }
    vec4 mv = (obj > 0 && obj < MAX_OBJECTS) ? u_obj_move[obj] : vec4(0.0);
    vec3 pos = u_view * (a_pos + mv.xyz - u_view_origin);
    mat3 S = mat3(a_cov_a.x, a_cov_a.y, a_cov_a.z,
                  a_cov_a.y, a_cov_b.x, a_cov_b.y,
                  a_cov_a.z, a_cov_b.y, a_cov_b.z);    // symmetric
    mat3 Sv = u_view * S * transpose(u_view);
    vec3 cov_a = vec3(Sv[0][0], Sv[1][0], Sv[2][0]);   // xx, xy, xz
    vec3 cov_b = vec3(Sv[1][1], Sv[2][1], Sv[2][2]);   // yy, yz, zz
    vec3 t = pos - u_eye;                   // eye -> Gaussian
    float depth = -t.z;                     // distance in front of the eye plane (> 0 when visible)
    float opacity = a_sh0_opacity.a * (1.0 - hide);
    float alpha_min = u_params.z;

    // Culled instances collapse to a point outside the clip volume.
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    v_color = vec4(0.0);
    v_uv = vec2(0.0);
    if (depth < u_near_far_aware.x || depth > u_near_far_aware.y || opacity < alpha_min) return;

    vec2 focal = u_eye.z * u_px_per_m;                         // [px]
    vec2 pp = 0.5 * u_viewport + u_eye.xy * u_px_per_m;        // principal point [px], y up
    float rz = 1.0 / depth;
    vec2 ray = t.xy * rz;                                      // tan of the ray angles

    // Frustum-aware clamp (principle 6): the limits are the tangents of the REAL asymmetric
    // frustum edges (measured from the principal point) plus a margin, not a symmetric FOV.
    vec2 margin = u_params.w * 0.5 * u_viewport / focal;
    vec2 lim_pos = (u_viewport - pp) / focal + margin;
    vec2 lim_neg = pp / focal + margin;
    vec2 rc = clamp(ray, -lim_neg, lim_pos);

    // Jacobian rows of (x, y, z) -> pixel (y up):  d(depth)/dz = -1.
    vec3 j0 = vec3(focal.x * rz, 0.0, focal.x * rc.x * rz);
    vec3 j1 = vec3(0.0, focal.y * rz, focal.y * rc.y * rz);
    vec3 s0 = vec3(dot(cov_a, j0),
                   cov_a.y * j0.x + cov_b.x * j0.y + cov_b.y * j0.z,
                   cov_a.z * j0.x + cov_b.y * j0.y + cov_b.z * j0.z);   // Sigma * j0
    vec3 s1 = vec3(dot(cov_a, j1),
                   cov_a.y * j1.x + cov_b.x * j1.y + cov_b.y * j1.z,
                   cov_a.z * j1.x + cov_b.y * j1.y + cov_b.z * j1.z);   // Sigma * j1
    float A = dot(j0, s0) + u_params.y;
    float B = dot(j0, s1);
    float C = dot(j1, s1) + u_params.y;
    float det = A * C - B * B;
    if (det <= 0.0) return;

    // Eigen-decomposition of the 2x2 covariance -> oriented quad.
    float mid = 0.5 * (A + C);
    float hd = 0.5 * (A - C);
    float disc = sqrt(hd * hd + B * B);
    float l1 = mid + disc;
    float l2 = det / l1;
    vec2 v1 = (hd >= 0.0) ? vec2(l1 - C, B) : vec2(B, l1 - A);
    float n1 = dot(v1, v1);
    v1 = (n1 > 1e-20) ? v1 * inversesqrt(n1) : vec2(1.0, 0.0);
    vec2 v2 = vec2(-v1.y, v1.x);

    // Quad half-extent in sigma. Opacity-aware: beyond r = sqrt(2 ln(opacity / alpha_min)) the
    // fragment alpha is below alpha_min and would be discarded anyway, so the quad can shrink
    // to that radius without changing the image.
    float extent = u_params.x;
    if (u_near_far_aware.z > 0.5) extent = min(extent, sqrt(2.0 * log(opacity / alpha_min)));

    vec2 uv = a_corner * extent;
    vec2 center_px = pp + focal * ray;
    vec2 px = center_px + uv.x * sqrt(l1) * v1 + uv.y * sqrt(l2) * v2;
    gl_Position = vec4(2.0 * px / u_viewport - 1.0, 0.0, 1.0);
    v_uv = uv;

    // Colour: SH evaluated with the view direction in the MAP frame (principle 7).
    vec3 rgb = 0.5 + SH_C0 * a_sh0_opacity.rgb;
    if (u_sh_degree >= 1) {
        vec3 d = normalize(u_map_from_screen * t);
        rgb += SH_C1 * (-d.y * a_sh1_0 + d.z * a_sh1_1 - d.x * a_sh1_2);
    }
    if (mv.w > 0.0) rgb = mix(rgb, vec3(1.0), mv.w);
    v_color = vec4(clamp(rgb, 0.0, u_color_max), opacity);
}
