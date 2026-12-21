#!/usr/bin/env python
"""Animated wallpaper: coral slope with jellyfish, brought to life from source.png.

One continuous inverse-warp field over the whole painting (no cut-out layers, so
no mask borders), Catmull-Rom resampling, additive light and marine snow, static
10-bit dither.  Every motion has a whole number of cycles in the 16 s loop.

  render.py still  OUT.png [--frame N] [--crop X Y W H] [--scale S]
  render.py frames [--scale S] [--crop X Y W H] [--every K]   -> rgb48le on stdout
  render.py field  OUT.png --frame N      (debug: displacement magnitude)
"""
import sys, os, argparse
import numpy as np
import cv2
import moderngl
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import params as P

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = P.W, P.H
FDIV = 4                      # displacement field is rendered at 1/4 size (it is smooth)

# --------------------------------------------------------------------------- maps
def build_maps(src8):
    """Masks derived from the picture. Returns two uint8 RGBA (H, W, 4) arrays.
    First: R reef zone (coral + rock), G jellyfish glow, B wide halo of the glow,
    A surface highlights (reflections below the horizon, lamps above it).
    Second: R coral sway weight (branches yes, bare rock little), G wide zone where
    jellyfish motion fades out before it reaches the reef."""
    im = src8.astype(np.float32) / 255.0
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # jellyfish capsules, used to keep them out of the reef zone
    jcap = np.zeros((H, W), np.float32)
    for j in P.jellies():
        c = np.array([j['cx'], j['cy']], np.float32)
        a = np.array(P.TAIL_DIR, np.float32)
        qx, qy = xx - c[0], yy - c[1]
        s = np.clip(qx * a[0] + qy * a[1], 0, j['L'])
        d = np.hypot(qx - s * a[0], qy - s * a[1])
        jcap = np.maximum(jcap, (d < 1.5 * j['R'] + 6).astype(np.float32))

    # reef zone: textured or warm-coloured area, connected to the lower right corner
    hp = np.abs(lum - cv2.GaussianBlur(lum, (0, 0), 2.5))
    tex = cv2.GaussianBlur(hp, (0, 0), 7)
    warm = np.clip((r - 0.9 * b) * 6.0, 0, 1) * (lum > 0.12)
    cand = ((tex > 0.021) | (cv2.GaussianBlur(warm, (0, 0), 5) > 0.25)).astype(np.uint8)
    cand[jcap > 0] = 0
    cand[:420] = 0
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand)
    keep = lab == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))   # the slope itself
    keep = cv2.dilate(keep.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(np.float32)
    keep[jcap > 0] = 0
    reef = cv2.GaussianBlur(keep, (0, 0), 14)
    reef = np.clip((reef - 0.15) / 0.7, 0, 1)
    reef = reef * reef * (3 - 2 * reef)
    # the same zone grown and feathered wide: where jellyfish motion has to die out
    hold = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))
    hold = cv2.GaussianBlur(hold, (0, 0), 30)
    hold = np.clip((hold - 0.08) / 0.84, 0, 1)
    hold = hold * hold * (3 - 2 * hold)

    # jellyfish glow: cyan light above the local water level, outside the reef
    bg = cv2.GaussianBlur(lum, (0, 0), 40)
    ex = np.clip(lum - bg, 0, 1)
    cyan = np.clip((np.minimum(g, b) - r) * 5.0, 0, 1)
    glow = np.clip((ex - 0.02) / 0.22, 0, 1) * cyan * (1 - reef)
    glow[:230] = 0
    glow = cv2.GaussianBlur(glow, (0, 0), 1.2)
    halo = cv2.GaussianBlur(glow * lum, (0, 0), 28) * 6.0

    # surface: lamps above the horizon (y < 142), reflections and ripples below it
    bgs = cv2.GaussianBlur(lum, (0, 0), 12)
    hi = np.clip((lum - bgs) / 0.10, 0, 1)
    band = np.clip((yy - 100) / 20, 0, 1) * np.clip((372 - yy) / 60, 0, 1)
    surf = cv2.GaussianBlur(hi * band, (0, 0), 0.8)

    # coral branches inside the reef (warm colonies and the pale teal fans); rock stays out
    sat = im.max(-1) - im.min(-1)
    warmc = np.clip((r - np.maximum(g, b) * 0.95) * 7.0, 0, 1)
    fine = np.clip((lum - cv2.GaussianBlur(lum, (0, 0), 6)) * 14.0, 0, 1) * np.clip((lum - 0.10) * 8, 0, 1)
    cor = np.clip(np.maximum(warmc, fine * 0.9), 0, 1)
    cor = cv2.GaussianBlur(cor, (0, 0), 30)
    cor = np.clip(cor / 0.16, 0, 1)
    cor = cor * cor * (3 - 2 * cor)
    coral = cv2.GaussianBlur(reef, (0, 0), 12) * (0.18 + 0.82 * cor)

    m = np.stack([reef, glow, np.clip(halo, 0, 1), surf], -1)
    m2 = np.stack([coral, hold, coral, coral], -1)
    return (np.clip(m, 0, 1) * 255 + 0.5).astype(np.uint8), (np.clip(m2, 0, 1) * 255 + 0.5).astype(np.uint8)

# --------------------------------------------------------------------------- shaders
VS = """
#version 330
in vec2 in_pos;
void main(){ gl_Position = vec4(in_pos, 0.0, 1.0); }
"""

COMMON = """
#define TAU 6.28318530718
uniform float u_t;            // loop phase 0..1
float pulse(float x){         // quick contraction (under a third of the cycle), slow release; smooth everywhere
    float th = TAU*x;
    return 0.5 - 0.5*cos(th + 0.7*(1.0 - cos(th))) - 0.44;
}
"""

FIELD_FS = "#version 330\n" + COMMON + """
#define NJ %(NJ)d
#define NC %(NC)d
uniform vec2 u_org;  uniform float u_px;   // source px = u_org + fragcoord*u_px
uniform vec4 u_ja[NJ]; uniform vec4 u_jb[NJ]; uniform vec4 u_jc[NJ];
uniform vec4 u_ca[NC]; uniform vec4 u_cb[NC];
uniform vec2 u_tail;
layout(location=0) out vec4 o_jelly;   // xy displacement, z glow gain, w coverage
layout(location=1) out vec4 o_coral;   // xy displacement, z breath
void main(){
    vec2 p = u_org + gl_FragCoord.xy*u_px;
    vec2 a = u_tail; vec2 n = vec2(a.y, -a.x);
    vec2 F = vec2(0.0); float Es = 0.0; float gain = 0.0;
    for(int i=0;i<NJ;i++){
        vec2 c = u_ja[i].xy; float R = u_ja[i].z; float L = u_ja[i].w;
        vec2 q = p - c;
        float rout = max(2.25*R, 1.2*R + 40.0);
        if (abs(q.x) > L + 3.4*R + 40.0 || abs(q.y) > L + 3.4*R + 40.0) continue;
        float s = dot(q, a); float u = dot(q, n);
        float sc = clamp(s, 0.0, L);
        float dseg = length(q - a*sc);
        float E = 1.0 - smoothstep(1.2*R, rout, dseg);
        float np_ = u_jb[i].x;
        float tau = np_*u_t + u_jb[i].y;
        float sl = clamp(s/L, 0.0, 1.2);
        float lag = 0.24*sl;
        float Pb = pulse(tau), Pt = pulse(tau - lag);
        float wb = 1.0 - smoothstep(0.9*R, 2.4*R, length(q));
        float wt = smoothstep(0.3*R, 1.4*R, s);
        float con = u_jc[i].y;
        vec2 f = vec2(0.0);
        f.x += -q.x*con*Pb*wb*(0.55 + 0.45*smoothstep(-0.6*R, 0.3*R, q.y));   // bell rim pulls in
        f.y += (q.y - 0.35*R)*0.6*con*Pb*wb;                 // and the dome gets taller
        f   += n*(-u)*con*0.6*Pt*wt*(1.0-0.5*sl)
                 *(1.0 - smoothstep(0.7*R, 2.0*R, abs(u)));  // arms follow, later
        f   += n*u_jc[i].z*smoothstep(0.4*R, L, s)
                 *sin(TAU*(np_*u_t + u_jb[i].y - 0.85*sl));   // one travelling bend
        float bob = u_jc[i].x;
        float bl = 0.07*sl;
        f.y += -bob*sin(TAU*(u_t + u_jb[i].z - bl));
        f.x += 0.45*bob*sin(TAU*(u_t + u_jb[i].z + 0.31 - bl));
        f.y += -0.28*bob*pulse(tau - 0.14 - lag);
        F += E*f; Es += E;                                   // small ones ride on a big neighbour's field
        float wg = 1.0 - smoothstep(1.4*R, 3.2*R + 20.0, dseg);
        gain += wg*(0.085*sin(TAU*(u_t + u_jb[i].w)) + 0.07*Pb);
    }
    o_jelly = vec4(F, gain, clamp(Es, 0.0, 1.0));

    vec2 G = vec2(0.0); float br = 0.0; float cover = 0.0;
    for(int i=0;i<NC;i++){
        vec2 r = u_ca[i].xy; vec2 ax = u_ca[i].zw - r; float Lc = length(ax); ax /= Lc;
        vec2 nn = vec2(ax.y, -ax.x);
        vec2 q = p - r;
        float s = dot(q, ax)/Lc; float u = dot(q, nn);
        float hw = u_cb[i].x*(0.40 + 0.60*clamp(s, 0.0, 1.0));
        float env = (1.0 - smoothstep(0.55*hw, 1.25*hw, abs(u)))
                  * (1.0 - smoothstep(1.0, 1.35, s));
        float h = smoothstep(0.04, 1.05, s); h = h*sqrt(h);
        float ph = u_cb[i].z;
        float w1 = sin(TAU*(2.0*u_t + ph) - 1.3*s - p.x*0.0022);
        float w2 = sin(TAU*(3.0*u_t + 1.7*ph) + 2.1*s + p.y*0.004);
        float w3 = sin(TAU*(1.0*u_t + 2.3*ph) - 0.6*s);
        G += nn*u_cb[i].y*h*env*(0.62*w1 + 0.20*w2 + 0.38*w3);
        cover += env*smoothstep(0.0, 0.5, s);
    }
    br = 0.5*sin(TAU*(u_t) - p.x*0.0031 + p.y*0.0017)
       + 0.5*sin(TAU*(2.0*u_t) + p.x*0.0019 + p.y*0.0040 + 1.3);
    o_coral = vec4(G, br*clamp(cover, 0.0, 1.0), 0.0);    // only the colonies breathe, not the rock
}
"""

MAIN_FS = "#version 330\n" + COMMON + """
uniform sampler2D u_src;      // the painting, nearest
uniform sampler2D u_maps;     // reef, glow, halo, surface
uniform sampler2D u_maps2;    // coral sway weight
uniform sampler2D u_fj;       // jelly field
uniform sampler2D u_fc;       // coral field
uniform vec2 u_org; uniform float u_px;
uniform vec2 u_size;
uniform float u_motion;
out vec4 o_col;

vec3 texel(ivec2 q){ return texelFetch(u_src, clamp(q, ivec2(0), ivec2(u_size)-1), 0).rgb; }
float keys(float x){           // cubic convolution, a = -0.75: a little crisper than Catmull-Rom
    const float a = -0.75;
    x = abs(x);
    return x < 1.0 ? ((a + 2.0)*x - (a + 3.0))*x*x + 1.0 : ((a*x - 5.0*a)*x + 8.0*a)*x - 4.0*a;
}
vec3 catrom(vec2 p){          // p in pixel-centre units; exact texel when p is whole
    vec2 fl = floor(p); vec2 f = p - fl; ivec2 b = ivec2(fl);
    if (f.x < 1e-4 && f.y < 1e-4) return texel(b);
    vec4 wx = vec4(keys(1.0 + f.x), keys(f.x), keys(1.0 - f.x), keys(2.0 - f.x));
    vec4 wy = vec4(keys(1.0 + f.y), keys(f.y), keys(1.0 - f.y), keys(2.0 - f.y));
    vec3 c = vec3(0.0); vec3 lo = vec3(1e9), hi = vec3(-1e9);
    for(int j=0;j<4;j++){
        vec3 row = vec3(0.0);
        for(int i=0;i<4;i++){
            vec3 t = texel(b + ivec2(i-1, j-1));
            row += wx[i]*t;
            if (i>0 && i<3 && j>0 && j<3){ lo = min(lo,t); hi = max(hi,t); }
        }
        c += wy[j]*row;
    }
    return clamp(c, lo - 0.02, hi + 0.02);   // keep overshoot from ringing on thin bright lines
}
float ripple(vec2 p, float seed){            // looping sum of travelling waves
    float v = 0.0;
    v += 0.36*sin(p.x*0.021 + p.y*0.47 + TAU*( 2.0*u_t) + seed*1.7);
    v += 0.28*sin(p.x*0.047 - p.y*0.83 + TAU*(-3.0*u_t) + seed*2.9);
    v += 0.22*sin(p.x*0.013 + p.y*1.31 + TAU*( 1.0*u_t) + seed*4.1);
    v += 0.18*sin(p.x*0.083 + p.y*0.61 + TAU*( 4.0*u_t) + seed*0.6);
    v += 0.14*sin(p.x*0.031 - p.y*1.77 + TAU*(-2.0*u_t) + seed*5.3);
    return v;
}
void main(){
    vec2 p = u_org + gl_FragCoord.xy*u_px;        // source px, pixel centres at .5
    vec2 uv = p/u_size;
    vec4 fj = texture(u_fj, uv);
    vec4 fc = texture(u_fc, uv);
    vec4 m0 = texture(u_maps, uv);
    float reef = m0.r;
    vec4 m2 = texture(u_maps2, uv);
    float coralw = m2.r;
    vec2 D = fj.xy*(1.0 - m2.g) + fc.xy*coralw;

    // water surface band under the horizon
    float band = smoothstep(144.0, 172.0, p.y)*(1.0 - smoothstep(300.0, 372.0, p.y))
               * smoothstep(1150.0, 1500.0, p.x) * (1.0 - fj.w);
    float depth = clamp((p.y - 144.0)/200.0, 0.0, 1.0);
    if (band > 0.0){
        D.x += band*(1.2 + 2.2*depth)*ripple(vec2(p.x, p.y*(1.0 - 0.45*depth)), 0.0);
    }
    D *= u_motion;
    vec2 sp = p - D;
    vec3 col = catrom(sp - 0.5);
    vec4 m = texture(u_maps, sp/u_size);

    // jellyfish light breathes
    float g = fj.z*u_motion;
    col *= 1.0 + g*m.g;
    col += vec3(0.20, 0.82, 0.80)*m.b*g*0.55;
    // corals: very faint slow breath of their own light
    col *= 1.0 + 0.05*fc.z*texture(u_maps2, sp/u_size).r*u_motion;
    // surface reflections shimmer; lamps stay almost steady
    if (p.y < 380.0){
        float lamp = 1.0 - smoothstep(138.0, 146.0, p.y);
        float sh = ripple(vec2(p.x*1.3, p.y*(1.6 - 0.6*depth)), 3.0);
        float tw = 0.05*sin(TAU*(3.0*u_t) + p.x*0.11) + 0.04*sin(TAU*(2.0*u_t) - p.x*0.043 + 1.0);
        float k = mix(0.40*sh*smoothstep(1150.0, 1500.0, p.x)*(1.0 - fj.w), tw, lamp);
        col *= 1.0 + k*m.a*u_motion;
    }
    o_col = vec4(col, 1.0);
}
"""

SNOW_VS = """
#version 330
#define TAU 6.28318530718
uniform float u_t; uniform vec2 u_org; uniform float u_px; uniform vec2 u_out;
in vec4 in_a;   // x0, y0, vx, vy  (px, px per loop)
in vec4 in_b;   // start, life, sigma, intensity
in vec4 in_c;   // wobble amp, wobble cycles, wobble phase, tint
out vec2 v_ctr; out float v_sig; out vec3 v_col;
void main(){
    float age = fract(u_t - in_b.x);            // 0..1 over the loop
    float k = age/in_b.y;                       // 0..1 over its life
    float al = (k < 1.0) ? sin(3.14159265*k) : 0.0;
    al *= al;
    vec2 pos = in_a.xy + in_a.zw*age
             + in_c.x*vec2(sin(TAU*(in_c.y*u_t + in_c.z)), 0.35*cos(TAU*(in_c.y*u_t + in_c.z)));
    al *= smoothstep(330.0, 470.0, pos.y);      // nothing near the surface or the bar
    vec2 o = (pos - u_org)/u_px;                // output px
    v_ctr = o; v_sig = max(in_b.z/u_px, 0.55);
    v_col = mix(vec3(0.45, 0.95, 0.92), vec3(0.85, 0.97, 1.0), in_c.w)*in_b.w*al;
    gl_Position = vec4(o/u_out*2.0 - 1.0, 0.0, 1.0);
    gl_PointSize = ceil(v_sig*6.0) + 2.0;
    if (al <= 0.0) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
}
"""
SNOW_FS = """
#version 330
in vec2 v_ctr; in float v_sig; in vec3 v_col;
out vec4 o_col;
void main(){
    vec2 d = gl_FragCoord.xy - v_ctr;
    float a = exp(-dot(d,d)/(2.0*v_sig*v_sig));
    o_col = vec4(v_col*a, 0.0);
}
"""

FINAL_FS = """
#version 330
uniform sampler2D u_hdr; uniform sampler2D u_dither;
out vec4 o_col;
void main(){
    ivec2 q = ivec2(gl_FragCoord.xy);
    vec3 c = texelFetch(u_hdr, q, 0).rgb;
    vec3 d = texelFetch(u_dither, q & 255, 0).rgb;   // static triangular noise, +-1 LSB of 10 bit
    c = c + d/1023.0;
    o_col = vec4(clamp(c, 0.0, 1.0), 1.0);
}
"""

# --------------------------------------------------------------------------- renderer
def make_snow(rng, n):
    a = np.zeros((n, 4), 'f4'); b = np.zeros((n, 4), 'f4'); c = np.zeros((n, 4), 'f4')
    i = 0
    while i < n:
        x = rng.uniform(0, W); y = rng.uniform(380, H)
        # dense near the jellyfish column on the right, nearly none in the calm left water
        dens = 0.05 + 0.95 * np.clip((x - 900) / 900.0, 0, 1) ** 1.5
        if rng.random() > dens:
            continue
        depth = rng.random()                      # 0 far, 1 near
        a[i] = (x, y, rng.uniform(-70, -15) * (0.5 + depth), rng.uniform(40, 130) * (0.5 + depth))
        life = rng.uniform(0.55, 0.95)
        b[i] = (rng.random(), life, 0.7 + 1.0 * depth * rng.random(), rng.uniform(0.05, 0.14) * (0.6 + 0.6 * depth))
        c[i] = (rng.uniform(1.5, 5), float(rng.integers(1, 3)), rng.random(), rng.random())
        i += 1
    return np.concatenate([a, b, c], 1)


class Renderer:
    def __init__(self, scale=1.0, crop=None, motion=1.0, snow=True):
        self.ctx = ctx = moderngl.create_standalone_context(backend='egl', require=330)
        src = cv2.cvtColor(cv2.imread(os.path.join(HERE, 'source.png')), cv2.COLOR_BGR2RGB)
        assert src.shape[:2] == (H, W)
        self.src8 = src
        maps, maps2 = build_maps(src)
        self.maps = maps; self.maps2 = maps2
        x0, y0, cw, ch = crop if crop else (0, 0, W, H)
        self.org = (float(x0), float(y0)); self.px = 1.0 / scale
        self.ow, self.oh = int(round(cw * scale)), int(round(ch * scale))
        self.motion = motion; self.snow_on = snow

        self.t_src = ctx.texture((W, H), 3, src.tobytes(), alignment=1)
        self.t_src.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.t_maps = ctx.texture((W, H), 4, maps.tobytes(), alignment=1)
        self.t_maps.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.t_maps2 = ctx.texture((W, H), 4, maps2.tobytes(), alignment=1)
        self.t_maps2.filter = (moderngl.LINEAR, moderngl.LINEAR)
        for t in (self.t_src, self.t_maps, self.t_maps2):
            t.repeat_x = t.repeat_y = False

        fw, fh = W // FDIV, H // FDIV
        self.t_fj = ctx.texture((fw, fh), 4, dtype='f4'); self.t_fc = ctx.texture((fw, fh), 4, dtype='f4')
        for t in (self.t_fj, self.t_fc):
            t.filter = (moderngl.LINEAR, moderngl.LINEAR); t.repeat_x = t.repeat_y = False
        self.fbo_f = ctx.framebuffer([self.t_fj, self.t_fc])
        self.t_hdr = ctx.texture((self.ow, self.oh), 4, dtype='f4')
        self.t_hdr.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.fbo_hdr = ctx.framebuffer([self.t_hdr])
        self.t_out = ctx.texture((self.ow, self.oh), 4, dtype='nu2')
        self.fbo_out = ctx.framebuffer([self.t_out])

        rng = np.random.default_rng(P.SEED + 2)
        tri = (rng.random((256, 256, 3)) - rng.random((256, 256, 3))).astype('f4')
        self.t_dither = ctx.texture((256, 256), 3, tri.tobytes(), dtype='f4')
        self.t_dither.filter = (moderngl.NEAREST, moderngl.NEAREST)

        J = P.jellies(); C = P.corals()
        quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], 'f4').tobytes())
        self.p_field = ctx.program(vertex_shader=VS, fragment_shader=FIELD_FS % dict(NJ=len(J), NC=len(C)))
        self.p_main = ctx.program(vertex_shader=VS, fragment_shader=MAIN_FS)
        self.p_final = ctx.program(vertex_shader=VS, fragment_shader=FINAL_FS)
        self.p_snow = ctx.program(vertex_shader=SNOW_VS, fragment_shader=SNOW_FS)
        self.v_field = ctx.vertex_array(self.p_field, [(quad, '2f', 'in_pos')])
        self.v_main = ctx.vertex_array(self.p_main, [(quad, '2f', 'in_pos')])
        self.v_final = ctx.vertex_array(self.p_final, [(quad, '2f', 'in_pos')])

        pf = self.p_field
        pf['u_ja'].write(np.array([[j['cx'], j['cy'], j['R'], j['L']] for j in J], 'f4').tobytes())
        pf['u_jb'].write(np.array([[j['npulse'], j['ph_pulse'], j['ph_bob'], j['ph_glow']] for j in J], 'f4').tobytes())
        pf['u_jc'].write(np.array([[j['bob'], j['contract'], j['sway'], 0] for j in J], 'f4').tobytes())
        pf['u_ca'].write(np.array([[c['rx'], c['ry'], c['tx'], c['ty']] for c in C], 'f4').tobytes())
        pf['u_cb'].write(np.array([[c['hw'], c['amp'], c['ph'], 0] for c in C], 'f4').tobytes())
        pf['u_tail'].value = P.TAIL_DIR
        pf['u_org'].value = (0.0, 0.0); pf['u_px'].value = float(FDIV)
        pm = self.p_main
        pm['u_src'].value = 0; pm['u_maps'].value = 1; pm['u_fj'].value = 2; pm['u_fc'].value = 3; pm['u_maps2'].value = 4
        pm['u_org'].value = self.org; pm['u_px'].value = self.px; pm['u_size'].value = (W, H)
        pm['u_motion'].value = motion
        self.p_final['u_hdr'].value = 0; self.p_final['u_dither'].value = 1

        snow = make_snow(np.random.default_rng(P.SEED + 3), 640)
        self.n_snow = len(snow)
        sb = ctx.buffer(snow.astype('f4').tobytes())
        self.v_snow = ctx.vertex_array(self.p_snow, [(sb, '4f 4f 4f', 'in_a', 'in_b', 'in_c')])
        ps = self.p_snow
        ps['u_org'].value = self.org; ps['u_px'].value = self.px; ps['u_out'].value = (self.ow, self.oh)

    def render(self, frame, field_debug=False):
        ctx = self.ctx
        t = (frame % P.NFRAMES) / P.NFRAMES
        ctx.disable(moderngl.BLEND)
        self.fbo_f.use(); ctx.viewport = (0, 0, W // FDIV, H // FDIV); ctx.scissor = None
        self.p_field['u_t'].value = t
        self.v_field.render(moderngl.TRIANGLE_STRIP)
        if field_debug:
            return np.frombuffer(self.fbo_f.read(components=4, attachment=0, dtype='f4'), 'f4').reshape(H // FDIV, W // FDIV, 4), \
                   np.frombuffer(self.fbo_f.read(components=4, attachment=1, dtype='f4'), 'f4').reshape(H // FDIV, W // FDIV, 4)
        self.fbo_hdr.use(); ctx.viewport = (0, 0, self.ow, self.oh)
        self.t_src.use(0); self.t_maps.use(1); self.t_fj.use(2); self.t_fc.use(3); self.t_maps2.use(4)
        self.p_main['u_t'].value = t
        strips = 8                                   # short draw calls keep the desktop responsive
        for i in range(strips):
            ya = self.oh * i // strips; yb = self.oh * (i + 1) // strips
            ctx.scissor = (0, ya, self.ow, yb - ya)
            self.v_main.render(moderngl.TRIANGLE_STRIP)
            ctx.finish()
        ctx.scissor = None
        if self.snow_on and self.motion > 0:
            ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
            ctx.blend_func = (moderngl.ONE, moderngl.ONE)
            self.p_snow['u_t'].value = t
            self.v_snow.render(moderngl.POINTS)
            ctx.disable(moderngl.BLEND)
        self.fbo_out.use(); ctx.viewport = (0, 0, self.ow, self.oh)
        self.t_hdr.use(0); self.t_dither.use(1)
        self.v_final.render(moderngl.TRIANGLE_STRIP)
        ctx.finish()
        return self.fbo_out.read(components=3, dtype='nu2', alignment=1)   # rows top to bottom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['still', 'frames', 'field', 'maps', 'size'])
    ap.add_argument('out', nargs='?')
    ap.add_argument('--frame', type=int, default=0)
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--crop', type=int, nargs=4)
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--count', type=int, default=None, help='frames to write; may run past the loop end, it wraps')
    ap.add_argument('--motion', type=float, default=1.0)
    ap.add_argument('--no-snow', action='store_true')
    a = ap.parse_args()
    if a.mode == 'size':
        cw, ch = (a.crop[2], a.crop[3]) if a.crop else (W, H)
        print('%dx%d' % (int(round(cw * a.scale)), int(round(ch * a.scale)))); return
    R = Renderer(a.scale, a.crop, a.motion, not a.no_snow)
    if a.mode == 'maps':
        cv2.imwrite(a.out, cv2.cvtColor(R.maps, cv2.COLOR_RGBA2BGRA))
        cv2.imwrite(a.out.replace('.png', '2.png'), R.maps2[..., 0]); return
    if a.mode == 'field':
        fj, fc = R.render(a.frame, True)
        np.save(a.out, np.concatenate([fj, fc], -1)); return
    if a.mode == 'still':
        buf = np.frombuffer(R.render(a.frame), 'u2').reshape(R.oh, R.ow, 3)
        cv2.imwrite(a.out, cv2.cvtColor(buf, cv2.COLOR_RGB2BGR)); return
    out = sys.stdout.buffer
    n = a.count if a.count is not None else (P.NFRAMES - a.start + a.every - 1) // a.every
    for k in range(n):
        out.write(R.render(a.start + k * a.every))
    out.flush()

if __name__ == '__main__':
    main()
