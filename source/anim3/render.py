#!/usr/bin/env python
"""Cijin lighthouse - animated wallpaper renderer (moderngl / EGL, headless).

  masks.py                      builds work/layers.npz from source.png (run once)
  render.py still  F out.png    one frame (F = frame index 0..N-1) as 8-bit PNG
  render.py frames out.npy F..  several frames as float RGB (for analysis)
  render.py video  out.mp4      full 2560x1600 loop piped to ffmpeg/libx265 (10 bit)
  render.py video  out.mp4 --crop x y w h --frames n   small preview

Everything is a function of theta = 2*pi*f/N with integer cycle counts, so frame N == frame 0
exactly and the loop is seamless by construction. All randomness uses fixed seeds.
"""
import sys, os, subprocess, argparse, numpy as np, cv2, moderngl
HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 2560, 1600
FPS, SECONDS = 24, 16
N = FPS * SECONDS

VS = "#version 330\nin vec2 p; void main(){ gl_Position = vec4(p,0.,1.); }"
FS = r"""
#version 330
uniform sampler2D S;      // source painting, RGBA8, texelFetch only
uniform sampler2D A;      // wmove, wshade, glow share, glow density
uniform sampler2D Bm;     // shore distance/512, beam weight, reflection weight, harbour lamp weight
uniform sampler2D C;      // star excess rgb, masked glow bloom
uniform sampler2D D;      // star phase, star cycles, pocket phase noise, cell random 0
uniform sampler2D E;      // beam u, beam v, cell random 1, water
uniform sampler2D NZ;     // 256x256 tileable noise x4, repeat
uniform float th;         // loop angle 0..2pi
uniform float amp;        // 0 = identity, 1 = full motion
uniform int yuv;          // 1: write 10-bit limited range BT.709 Y'CbCr code values
out vec4 o;
const vec2 SZ = vec2(2560., 1600.);
const float HOR = 1238.0, D0 = 40.0, CX = 1280.0, TAU = 6.28318530718;

vec3 fetchS(ivec2 i){ return texelFetch(S, clamp(i, ivec2(0), ivec2(2559,1599)), 0).rgb; }
// Catmull-Rom (sharp, interpolating) so sparkles and wave lines do not smear when they move
vec3 sampleS(vec2 q){
    vec2 f = q - 0.5; vec2 i = floor(f); f -= i;
    vec2 w0 = f*(-0.5 + f*(1.0 - 0.5*f));
    vec2 w1 = 1.0 + f*f*(-2.5 + 1.5*f);
    vec2 w2 = f*(0.5 + f*(2.0 - 1.5*f));
    vec2 w3 = f*f*(-0.5 + 0.5*f);
    ivec2 b = ivec2(i);
    vec3 r = vec3(0.);
    float wy[4] = float[4](w0.y, w1.y, w2.y, w3.y);
    float wx[4] = float[4](w0.x, w1.x, w2.x, w3.x);
    vec3 mn = vec3(1e9), mx = vec3(-1e9);
    for(int y=0;y<4;y++) for(int x=0;x<4;x++){
        vec3 t = fetchS(b + ivec2(x-1,y-1));
        r += t * wx[x]*wy[y];
        if(x>0&&x<3&&y>0&&y<3){ mn=min(mn,t); mx=max(mx,t); }
    }
    return clamp(r, mn, mx);   // no ringing around bright sparkles
}

const int NW = 6;
const float KV[NW] = float[NW](15., 22., 31., 47., 68., 95.);
const float KX[NW] = float[NW](-2.0, 1.4, -3.6, 5.0, -7.0, 9.5);
const float MM[NW] = float[NW](2., 3., 4., 5., 6., 7.);     // integer cycles per loop
const float AA[NW] = float[NW](0.8, 1.0, 0.8, 0.55, 0.40, 0.30);
const float P0[NW] = float[NW](0.3, 2.1, 4.4, 1.2, 5.3, 3.7);

void main(){
    vec2 p = gl_FragCoord.xy;            // row 0 = top of the picture (textures are stored the same way)
    vec2 uv = p / SZ;
    vec4 a0 = texture(A, uv);
    vec3 col;
    vec2 q = p;
    float lumGain = 1.0; float glint = 0.0;
    float d = p.y - HOR;
    if(a0.y > 0.0 && d > 0.0){
        float dd = d + D0;
        float u = (p.x - CX)/dd, v = log(1.0 + d/D0);
        float grp = clamp(0.85 + 0.45*texture(NZ, vec2(u*0.05, v*0.3)).a, 0.2, 1.7);     // wave groups, fixed in space
        float sd = 0., sx = 0., sc = 0.;
        for(int i=0;i<NW;i++){
            float ph = KX[i]*u + KV[i]*v - MM[i]*th + P0[i];
            float fy = abs(KV[i]/dd - KX[i]*u/dd), fx = abs(KX[i])/dd;
            float att = 1.0 - smoothstep(0.30, 0.90, max(fy, fx));       // drop ripples finer than ~8 px
            float w = AA[i]*att;
            sd += w*sin(ph)*(22.0/KV[i]);
            sx += w*cos(ph + 1.3)*(22.0/KV[i])*sign(KX[i]);
            sc += w*cos(ph);
        }
        float env = smoothstep(0.0, 320.0, d);
        float near = exp(-d/150.0);
        float shim = sin(d*0.33 - 4.0*th + p.x*0.004) + 0.6*sin(d*0.19 + 3.0*th + p.x*0.011 + 1.0);
        vec2 disp = vec2(0.55*sx*env + 0.9*near*shim*smoothstep(3.0, 20.0, d), 2.1*sd*env) * grp;
        q = p + amp * a0.x * disp;
        float le = a0.y * smoothstep(0.0, 110.0, d) * grp;
        lumGain = 1.0 + amp * 0.13 * le * sc;
        float cr = max(sc, 0.0);
        glint = amp * 0.0045 * le * cr * cr;                 // faint teal sheen on the crests, visible on the darkest water too
    }
    if(q == p) col = fetchS(ivec2(p)); else col = sampleS(q);
    vec2 quv = q / SZ;
    vec4 a = texture(A, quv);
    vec4 b = texture(Bm, quv);
    vec4 dq = texture(D, quv);
    vec4 e = texture(E, quv);
    col = col*lumGain + glint*vec3(0.05, 0.52, 0.60);

    // ---- bioluminescent glow: wash arriving at the rocks + independent sparkles on open water
    if(a.z > 0.0){
        float sdist = b.x*512.0;
        float t1 = 2.0*th + sdist*(TAU/240.0) + dq.z*2.2;
        float t2 = 3.0*th + sdist*(TAU/150.0) + dq.z*3.1 + 1.7;
        float wash = 0.65*(0.5+0.5*sin(t1 + 0.6*sin(t1))) + 0.35*(0.5+0.5*sin(t2));
        float gd = 1.0 + 0.78*(wash - 0.60);
        float ms = 2.0 + floor(clamp(e.z,0.,0.999)*3.0);
        float gs = 1.0 + 0.40*sin(ms*th + TAU*dq.w) ;
        float g = mix(gs, gd, a.w);
        float mxc = max(col.r, max(col.g, col.b));
        float head = g > 1.0 ? 1.0 - smoothstep(0.70, 1.0, mxc) : 1.0;
        col += amp*(g - 1.0)*a.z*col*head;
        col += amp*(wash - 0.60)*0.55*texture(C, quv).a*vec3(0.31, 0.84, 0.82);
    }
    // ---- amber reflections of the harbour lamps
    if(b.z > 0.0){
        float hx = p.x*0.05;
        float r = 0.6*sin(d*0.55 - 5.0*th + hx) + 0.4*sin(d*0.21 + 3.0*th + hx*2.0);
        col += amp*0.32*b.z*r*col;
    }
    // ---- everything below is in the sky: nothing is displaced there
    vec4 b0 = texture(Bm, uv);
    if(b0.y > 0.0){
        vec4 e0 = texture(E, uv);
        float n1 = texture(NZ, vec2(e0.x*2.2 - th/TAU, e0.y*0.35)).r;
        float n2 = texture(NZ, vec2(e0.x*0.9 + 0.3, e0.y*0.5 + 0.5)).g*cos(th + 1.0)
                 + texture(NZ, vec2(e0.x*0.9 + 0.7, e0.y*0.5 + 0.1)).b*sin(th + 1.0);
        float g = 0.10*sin(th - 1.2) + 0.050*n1 + 0.035*n2;
        col += amp*b0.y*g*col;
    }
    if(b0.w > 0.0){
        float id = floor(p.x/24.0);
        float m = 3.0 + mod(id, 3.0);
        col += amp*0.09*b0.w*sin(m*th + id*2.4)*col;
    }
    vec4 c0 = texture(C, uv);
    if(c0.r + c0.g + c0.b > 0.0){
        vec4 d0 = texture(D, uv);
        float m = floor(d0.y + 0.5);
        float tw = 0.38*sin(m*th + TAU*d0.x) + 0.17*sin((m+3.0)*th + TAU*d0.x*3.0);
        col += amp*tw*c0.rgb;
    }
    col = clamp(col, 0.0, 1.0);
    if(yuv == 1){
        float Y = dot(col, vec3(0.2126, 0.7152, 0.0722));
        float Cb = (col.b - Y)/1.8556, Cr = (col.r - Y)/1.5748;
        o = vec4(64.0 + 876.0*Y, 512.0 + 896.0*Cb, 512.0 + 896.0*Cr, 1.0);
    } else o = vec4(col, 1.0);
}
"""

class Renderer:
    def __init__(self):
        self.ctx = ctx = moderngl.create_standalone_context(backend='egl', require=330)
        src = cv2.imread(f'{HERE}/source.png', cv2.IMREAD_COLOR)[..., ::-1]
        src = np.dstack([src, np.full((H, W), 255, np.uint8)])
        L = np.load(f'{HERE}/work/layers.npz')
        self.static = L['static']
        self.prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.tex = []
        t = ctx.texture((W, H), 4, np.ascontiguousarray(src).tobytes()); t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self._bind('S', t)
        for name, key in (('A', 'A'), ('Bm', 'Bm'), ('C', 'C'), ('D', 'D'), ('E', 'E')):
            t = ctx.texture((W, H), 4, np.ascontiguousarray(L[key]).astype('f2').tobytes(), dtype='f2')
            t.filter = (moderngl.LINEAR, moderngl.LINEAR); t.repeat_x = t.repeat_y = False
            self._bind(name, t)
        t = ctx.texture((256, 256), 4, np.ascontiguousarray(L['noise']).astype('f4').tobytes(), dtype='f4')
        t.filter = (moderngl.LINEAR, moderngl.LINEAR); t.repeat_x = t.repeat_y = True
        self._bind('NZ', t)
        self.fbo = ctx.framebuffer([ctx.texture((W, H), 4, dtype='f4')])
        self.buf = np.empty((H, W, 3), 'f4')
        del L, src
        vbo = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], 'f4').tobytes())
        self.vao = ctx.vertex_array(self.prog, [(vbo, '2f', 'p')])

    def _bind(self, name, t):
        i = len(self.tex); self.tex.append(t); t.use(i); self.prog[name].value = i

    def render(self, f, yuv=False, amp=1.0, tiles=8):
        """frame f -> float32 (H, W, 3). Drawn in horizontal strips so no draw call hogs the GPU."""
        self.fbo.use()
        self.prog['th'].value = float(2.0 * np.pi * (f % N) / N)
        self.prog['amp'].value = amp
        self.prog['yuv'].value = 1 if yuv else 0
        step = H // tiles
        for i in range(tiles):
            self.ctx.scissor = (0, i * step, W, step)
            self.vao.render(moderngl.TRIANGLE_STRIP)
            self.ctx.finish()
        self.ctx.scissor = None
        self.fbo.read_into(self.buf, components=3, dtype='f4')
        return self.buf

def make_dither(shape, seed):
    """static (frame-independent) high-pass dither, +-0.5 LSB: still areas stay bit-identical in every frame"""
    r = np.random.default_rng(seed).random(shape, dtype=np.float32)
    r = r - cv2.GaussianBlur(r, (0, 0), 1.5)         # push the noise spectrum to high frequencies
    r = (r - r.mean()) / (r.std() * 3.46) * 1.0      # same variance as uniform(-0.5, 0.5)
    return np.clip(r, -0.5, 0.5)

def to_yuv420p10(fr, dth):
    """float Y'CbCr code values (H, W, 3) -> planar yuv420p10le bytes with static dither"""
    y = np.clip(np.rint(fr[..., 0] + dth[0]), 64, 940).astype('<u2')
    u = fr[..., 1].reshape(H // 2, 2, W // 2, 2).mean(axis=(1, 3))
    v = fr[..., 2].reshape(H // 2, 2, W // 2, 2).mean(axis=(1, 3))
    u = np.clip(np.rint(u + dth[1]), 64, 960).astype('<u2')
    v = np.clip(np.rint(v + dth[2]), 64, 960).astype('<u2')
    return y.tobytes() + u.tobytes() + v.tobytes()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['still', 'frames', 'video', 'identity'])
    ap.add_argument('args', nargs='*')
    ap.add_argument('--crf', type=float, default=12.0)
    ap.add_argument('--preset', default='medium')
    ap.add_argument('--frames', type=int, default=N)
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--amp', type=float, default=1.0)
    ap.add_argument('--pingpong', type=int, default=0, help='encoder test: frames 0..n..1 so that last and first are neighbours')
    ap.add_argument('--ramp', default='', help='comma list of forced QPs for the frames next to the loop point, nearest first')
    ap.add_argument('--x265', default='', help='extra x265 params, appended')
    o = ap.parse_args()
    R = Renderer()
    if o.mode == 'identity':
        src = cv2.imread(f'{HERE}/source.png', cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32) / 255
        fr = R.render(0, amp=0.0).copy()
        print('identity max abs diff (8-bit units):', float(np.abs(fr - src).max() * 255))
    elif o.mode == 'still':
        f = int(o.args[0]); fr = R.render(f, amp=o.amp)
        d = make_dither((H, W, 3), 7)
        im = np.clip(np.rint(fr * 255 + d), 0, 255).astype(np.uint8)
        cv2.imwrite(o.args[1], im[..., ::-1])
    elif o.mode == 'frames':
        fs = [int(a) for a in o.args[1:]]
        np.save(o.args[0], np.stack([R.render(f, amp=o.amp).astype(np.float16) for f in fs]).astype(np.float16))
    elif o.mode == 'video':
        out = o.args[0]
        dth = [make_dither((H, W), 1), make_dither((H // 2, W // 2), 2), make_dither((H // 2, W // 2), 3)]
        x265 = ('pools=2:frame-threads=1:rc-lookahead=3:bframes=0:ref=2:aq-mode=3:aq-strength=0.9:psy-rd=1.0:psy-rdoq=1.0:'
                'deblock=-1,-1:no-sao=1:keyint=%d:min-keyint=%d:open-gop=0:repeat-headers=1:'
                'colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited' % (N, N))
        cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'info', '-nostats', '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le',
               '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-an', '-c:v', 'libx265', '-preset', o.preset,
               '-crf', str(o.crf), '-pix_fmt', 'yuv420p10le', '-profile:v', 'main10', '-tag:v', 'hvc1',
               '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv',
               '-x265-params', x265 + (':' + o.x265 if o.x265 else ''), '-movflags', '+faststart', out]
        seq = range(0, o.frames, o.step)
        if o.pingpong: seq = list(range(0, o.pingpong + 1)) + list(range(o.pingpong - 1, 0, -1))
        if o.ramp:
            # x265 keeps one keyframe per loop; without help the fresh keyframe is cleaner than the last P frame and the
            # loop point shows as a tiny quality step. Raise quality smoothly towards both ends instead.
            # (x265 zone frame numbers are display number + 1.)
            qs = [int(q) for q in o.ramp.split(',')]; T = len(seq); z = []
            for k, q in enumerate(qs): z.append('%d,%d,q=%d' % (k + 1, k + 1, q))
            for k, q in enumerate(qs): z.append('%d,%d,q=%d' % (T - k, T - k, q))
            cmd[cmd.index('-x265-params') + 1] += ':zones=' + '/'.join(z)
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for f in seq:
                p.stdin.write(to_yuv420p10(R.render(f, yuv=True, amp=o.amp), dth))
                if f % 48 == 0: print('frame', f, flush=True)
        finally:
            p.stdin.close(); p.wait()
        print('ffmpeg exit', p.returncode)

if __name__ == '__main__':
    main()
