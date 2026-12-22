#!/usr/bin/env python
"""Animated wallpaper: Kaohsiung harbour at night, humpback below.
Everything is a function of the loop phase tau = 2*pi*i/N, so the loop is exact.
Usage:
  render.py still  FRAME OUT.png [x0 y0 w h]
  render.py video  OUT.mp4 [--step K] [--roi x0 y0 w h] [--crf C]
  render.py raw    [--step K] [--roi ...]     (rgb48le frames to stdout)
"""
import sys, os, subprocess, argparse, time
import numpy as np, cv2, moderngl
import prep

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 2560, 1600
FPS, SECONDS = 24, 16
N = FPS * SECONDS            # 384 frames, frame N == frame 0
SEED = 20261220

VERT = """#version 330
in vec2 a; void main(){ gl_Position = vec4(a,0.,1.); }"""

FRAG = """#version 330
uniform sampler2D uSrc;    // the painting, sRGB-encoded, untouched
uniform sampler2D uM1;     // lights, cyan crests, whale, whale envelope
uniform sampler2D uM2;     // shaft light rgb, whale highlights
uniform sampler2D uM3;     // specks, underwater
uniform sampler2D uSurf;   // waterline y per column
uniform vec2 uOff;         // roi offset
uniform float uTau;        // loop phase 0..2pi
uniform float uFx;         // 1 = effects on, 0 = identity
uniform float uSeed;
uniform float uDbg;
out vec4 o;
const vec2 R = vec2(2560., 1600.);
const float PI2 = 6.28318530718;
const float HOR = 459.0;   // shoreline row: nothing at or above it is ever resampled

float h1(float n){ return fract(sin(n*12.9898 + uSeed)*43758.5453); }
float h2(vec2 p){ vec3 q = fract(vec3(p.xyx)*vec3(.1031,.1030,.0973) + uSeed*0.013);
  q += dot(q, q.yzx + 33.33); return fract((q.x+q.y)*q.z); }
float h3(vec3 p){ p = fract(p*vec3(.1031,.1030,.0973) + uSeed*0.007);
  p += dot(p, p.zyx + 31.32); return fract((p.x+p.y)*p.z); }
float vn2(vec2 p){ vec2 i=floor(p), f=fract(p); f=f*f*(3.-2.*f);
  return mix(mix(h2(i),h2(i+vec2(1,0)),f.x), mix(h2(i+vec2(0,1)),h2(i+vec2(1,1)),f.x), f.y); }
float vn3(vec3 p){ vec3 i=floor(p), f=fract(p); f=f*f*(3.-2.*f);
  return mix(mix(mix(h3(i),h3(i+vec3(1,0,0)),f.x), mix(h3(i+vec3(0,1,0)),h3(i+vec3(1,1,0)),f.x), f.y),
             mix(mix(h3(i+vec3(0,0,1)),h3(i+vec3(1,0,1)),f.x), mix(h3(i+vec3(0,1,1)),h3(i+vec3(1,1,1)),f.x), f.y), f.z); }
// 1-D noise in s that loops exactly in time: time runs round a circle in two extra dimensions
float loopn(float s, float rad, float off){
  return vn3(vec3(s, rad*cos(uTau+off)+17.3+off, rad*sin(uTau+off)+41.7)) * 2. - 1.; }

vec3 fetch(ivec2 q){ return texelFetch(uSrc, clamp(q, ivec2(0), ivec2(R)-1), 0).rgb; }
// Catmull-Rom, clamped to the local range: sharp, and no ringing at lamp edges
vec3 sampleCR(vec2 p){
  vec2 t = p - 0.5; vec2 i = floor(t); vec2 f = t - i; ivec2 b = ivec2(i);
  vec2 w0 = f*(-.5 + f*(1. - .5*f)); vec2 w1 = 1. + f*f*(-2.5 + 1.5*f);
  vec2 w2 = f*(.5 + f*(2. - 1.5*f)); vec2 w3 = f*f*(-.5 + .5*f);
  float wx[4] = float[4](w0.x,w1.x,w2.x,w3.x); float wy[4] = float[4](w0.y,w1.y,w2.y,w3.y);
  vec3 acc = vec3(0.), lo = vec3(9.), hi = vec3(-9.);
  for(int y=0;y<4;y++) for(int x=0;x<4;x++){
    vec3 c = fetch(b + ivec2(x-1,y-1)); acc += c*wx[x]*wy[y];
    if(x>0&&x<3&&y>0&&y<3){ lo=min(lo,c); hi=max(hi,c); } }
  return clamp(acc, lo, hi); }

// ---- the single smooth displacement field (inverse map: colour(p) = src(p + D))
vec2 disp(vec2 p){
  vec2 d = vec2(0.);
  float s = texture(uSurf, vec2(p.x/R.x, .5)).r;
  // water band: 0 at the shoreline, 1 at the waterline
  float u = (p.y - HOR)/(s - HOR);
  if(p.y > HOR && p.y < s + 110.){
    float uc = clamp(u, 0., 1.);
    float below = 1. - smoothstep(0., 100., p.y - s);          // fades out under the surface
    float wb = smoothstep(0.0, 0.22, u) * below;
    // reflections: a small sideways shimmer, fast in y (perspective), slow in x
    float q = 3.0/(uc + 0.30);
    float rip = sin(q*5.0 + p.x*0.013 + 2.*uTau + 1.3*sin(p.x*0.0041 + uTau))
              + 0.6*sin(q*8.3 - p.x*0.021 - 3.*uTau + 2.1*sin(p.x*0.0063 - uTau + 1.));
    d.x += wb * (1. - smoothstep(0.9, 1.25, u)) * (0.25 + 0.75*uc) * 1.7 * rip;
    // swell: long travelling waves lift and lower the crests and the waterline
    float sw = 1.6*(2.6*sin(p.x*PI2/820. - uTau + 0.6) + 1.5*sin(p.x*PI2/470. + 2.*uTau + 2.2)
             + 0.8*sin(p.x*PI2/233. - 3.*uTau + 4.0));
    d.y += smoothstep(0.05, 1.0, u) * uc * below * sw;
  }
  // whale: body wave travelling head -> fluke, breath, pectoral fin; weighted by the soft envelope
  float env = texture(uM1, p/R).a;
  if(env > 0.001){
    float a = clamp((p.x - 1560.)/880., 0., 1.);
    float amp = 1.6 + 17.0*pow(smoothstep(0.30, 1.0, a), 1.5);
    vec2 w = vec2(0., amp*sin(uTau - 2.4*a + 0.4));
    w.x += 0.25*amp*cos(uTau - 2.4*a + 0.4) * smoothstep(0.5, 1., a);
    w.y += 4.5*sin(uTau + 2.0);                                   // whole-body bob
    // breath: the chest swells about the body axis
    float chest = exp(-pow((p.x - 1760.)/170., 2.));
    float yc = 1128. + (p.x - 1760.)*0.02;
    w.y += (p.y - yc) * 0.022 * chest * sin(uTau + 3.3) * (1. - smoothstep(60., 120., abs(p.y - yc)));
    // pectoral fin: a small rotation about the shoulder
    vec2 r = p - vec2(1742., 1178.);
    float fin = exp(-dot(p - vec2(1850.,1258.), p - vec2(1850.,1258.))/(2.*85.*85.)) * smoothstep(-70., 30., r.y);
    w += fin * 0.030 * sin(uTau - 1.1) * vec2(-r.y, r.x);
    d -= env * w;
  }
  return d * uFx;
}

// ---- drifting plankton, one layer
vec3 plankton(vec2 p, float cell, float sig, float speed, float bright, float lay, float dens){
  vec3 acc = vec3(0.);
  vec2 g = floor(p/cell);
  for(int j=-1;j<=1;j++) for(int i=-1;i<=1;i++){
    vec2 c = g + vec2(i,j);
    float k = c.x*157.31 + c.y*311.7 + lay*71.3;
    float e = h1(k+0.1);
    vec2 base = (c + 0.15 + 0.7*vec2(h1(k+1.3), h1(k+2.7))) * cell;
    // more of them where the painting has them: right side and lower down
    float want = dens * (0.18 + 0.82*smoothstep(500., 2100., base.x)) * (0.45 + 0.55*smoothstep(650., 1300., base.y));
    if(e > want) continue;
    float ph = fract(uTau/PI2 + h1(k+4.1));            // one life per loop, own start time
    float life = sin(3.14159265*ph); life *= life;       // fades in and out: no pop at the wrap
    vec2 v = speed * vec2(h1(k+5.5)*2.-1.2, -(0.35 + 0.65*h1(k+6.9)));
    vec2 pos = base + v*(ph - 0.5)*16.0
             + 2.5*vec2(sin(uTau*2. + PI2*h1(k+8.2)), cos(uTau + PI2*h1(k+9.4)));
    float sg = sig * (0.8 + 0.5*h1(k+10.6));
    vec2 dd = p - pos; float r2 = dot(dd,dd);
    if(r2 > 36.*sg*sg) continue;
    float tw = 0.8 + 0.2*sin(uTau*3. + PI2*h1(k+11.8));
    float a = bright * (0.35 + 0.65*h1(k+12.9)) * life * tw * exp(-r2/(2.*sg*sg));
    float hue = h1(k+14.2);
    vec3 col = vec3(0.31, 0.84, 0.82);                               // #4fd6d2
    if(hue > 0.955) col = vec3(0.95, 0.70, 0.37);                    // #f2b35e, rare
    else if(hue > 0.925) col = vec3(0.95, 0.48, 0.37);               // #f27a5e, rare
    else col = mix(col, vec3(0.55, 0.92, 0.95), h1(k+15.5)*0.5);
    acc += col * a;
  }
  return acc;
}

void main(){
  vec2 p = gl_FragCoord.xy + uOff;       // pixel centre, y down (fbo row 0 = image row 0)
  vec2 D = disp(p);
  vec2 ps = p + D;
  vec3 col = (dot(D,D) < 1e-10) ? fetch(ivec2(floor(p))) : sampleCR(ps);
  if(uFx > 0.5){
    vec4 m1 = texture(uM1, ps/R);
    vec4 m2 = texture(uM2, ps/R);
    vec4 m3 = texture(uM3, ps/R);
    float surf = texture(uSurf, vec2(p.x/R.x, .5)).r;

    // light shafts: the painting's own underwater light, breathing along rays from the surface
    vec2 rv = p - vec2(2500., -50.);
    float th = atan(rv.x, rv.y) + 0.012*sin(uTau + rv.y*0.003);
    float sh = 0.62*loopn(th*16., 0.55, 0.) + 0.38*loopn(th*41. + 9., 0.8, 2.1);
    float shg = 0.80*sh;
    col += m2.rgb * shg;
    // caustic glint on the whale's back
    float ca = loopn(ps.x*0.021 + ps.y*0.013, 0.9, 4.2);
    col *= 1. + m2.a * 0.30 * ca;

    // harbour lamps and their reflections: slow independent twinkle
    if(m1.r > 0.002){
      vec2 lc = vec2(ps.x/17., ps.y/70.);
      float tw = 0.;
      tw += (vn2(lc + 11.)      - 0.35) * sin(     uTau + PI2*vn2(lc*0.5 + 3.));
      tw += (vn2(lc*1.3 + 37.)  - 0.40) * sin(2.*uTau + PI2*vn2(lc*0.5 + 23.));
      tw += (vn2(lc*1.7 + 71.)  - 0.45) * sin(3.*uTau + PI2*vn2(lc*0.5 + 47.));
      tw += 0.6*(vn2(lc*2.1 + 93.) - 0.55) * sin(5.*uTau + PI2*vn2(lc*0.5 + 61.));
      col *= 1. + m1.r * clamp(0.34*tw, -0.22, 0.18);
    }
    // bioluminescent crests: a slow glow travelling along the wave line
    float cg = sin(ps.x*0.0105 - 2.*uTau + 2.5*sin(ps.x*0.0031 + uTau)) * (0.6 + 0.4*sin(ps.x*0.0047 + uTau + 1.));
    col *= 1. + m1.g * 0.45 * cg;
    // the painting's own specks twinkle a little
    col *= 1. + m3.r * (0.26*sin(uTau + PI2*3.*vn2(p/160. + 5.)) + 0.14*sin(2.*uTau + PI2*3.*vn2(p/130. + 29.)));

    // drifting plankton, three depths; the far layer passes behind the whale
    float uw = smoothstep(20., 150., p.y - surf);
    if(uw > 0.){
      vec3 pl = plankton(p, 84., 0.95, 4.0, 0.60, 1., 0.75) * (1. - m1.b);
      pl += plankton(p, 150., 1.35, 8.0, 0.85, 2., 0.60) * (1. - 0.5*m1.b);
      pl += plankton(p, 300., 2.5, 14.0, 0.30, 3., 0.50);
      col += pl * uw;
    }
    // top 4%: keep the bar zone exactly the painting's plain dark
  }
  // static triangular dither, one 10-bit step: identical every frame, costs no bitrate
  float n = h2(gl_FragCoord.xy + uOff + 0.37) + h2(gl_FragCoord.xy + uOff + 91.7) - 1.;
  col += n / 1023.;
  o = vec4(clamp(col, 0., 1.), 1.);
  if(uDbg > 0.5) o = vec4(D/64. + 0.5, 0., 1.);   // displacement field, for the smoothness check
}
"""

class Renderer:
    def __init__(self):
        m = prep.build()
        self.ctx = ctx = moderngl.create_standalone_context(backend='egl', require=330)
        src = cv2.imread(os.path.join(HERE, 'source.png'), cv2.IMREAD_COLOR)[..., ::-1]
        self.src8 = np.ascontiguousarray(src)
        t = ctx.texture((W, H), 3, self.src8.tobytes(), dtype='f1'); t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.tex = [t]
        def ftex(arr):
            arr = np.ascontiguousarray(arr.astype(np.float16))
            tx = ctx.texture((arr.shape[1], arr.shape[0]), arr.shape[2], arr.tobytes(), dtype='f2')
            tx.filter = (moderngl.LINEAR, moderngl.LINEAR); tx.repeat_x = False; tx.repeat_y = False
            return tx
        self.tex.append(ftex(np.dstack([m['lights'], m['cyan'], m['whale'], m['env']])))
        self.tex.append(ftex(np.dstack([m['shaft'], m['hi']])))
        self.tex.append(ftex(np.dstack([m['speck'], m['under'], m['under'], m['under']])))
        self.tex.append(ftex(m['surf'][None, :, None]))
        del m
        self.prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        for i, nme in enumerate(['uSrc', 'uM1', 'uM2', 'uM3', 'uSurf']):
            self.tex[i].use(i); self.prog[nme].value = i
        self.prog['uSeed'].value = float(SEED % 1000) / 10.0
        vbo = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], 'f4').tobytes())
        self.vao = ctx.vertex_array(self.prog, [(vbo, '2f', 'a')])
        self.fbo = None

    def frame_f(self, i, roi=(0, 0, W, H), fx=1.0, tiles=None):
        """float32 RGB (h, w, 3) in 0..1, sRGB-encoded like the painting."""
        x0, y0, w, h = roi
        if self.fbo is None or self.fbo.size != (w, h):
            self.fbo = self.ctx.framebuffer([self.ctx.texture((w, h), 4, dtype='f4')])
        self.fbo.use()
        self.prog['uOff'].value = (float(x0), float(y0))
        self.prog['uTau'].value = float(2.0 * np.pi * (i % N) / N)
        self.prog['uFx'].value = float(fx)
        self.prog['uDbg'].value = float(getattr(self, 'dbg', 0.0))
        if tiles is None:
            tiles = max(1, (w * h) // (2560 * 100))     # strips of ~100 rows: short draw calls
        edges = np.linspace(0, h, tiles + 1).astype(int)
        for a, b in zip(edges[:-1], edges[1:]):
            self.ctx.scissor = (0, int(a), w, int(b - a))
            self.vao.render(moderngl.TRIANGLE_STRIP)
            self.ctx.finish()
        self.ctx.scissor = None
        return np.frombuffer(self.fbo.read(components=3, dtype='f4'), np.float32).reshape(h, w, 3)

    def frame(self, i, roi=(0, 0, W, H), fx=1.0, tiles=None):
        """uint16 RGB (h, w, 3), full 16-bit range."""
        return np.round(self.frame_f(i, roi, fx, tiles) * 65535.0).astype(np.uint16)

    def frame_yuv(self, i, roi=(0, 0, W, H), fx=1.0):
        """yuv420p10le bytes, BT.709 limited range, chroma sited left. The shader has already added the
        static one-step dither, so rounding here does not band."""
        f = self.frame_f(i, roi, fx)
        r, g, b = f[..., 0], f[..., 1], f[..., 2]
        y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        def sub(c):                                  # [1 2 1]/4 across, mean of two rows down
            c = c[0::2] + c[1::2]
            p = np.pad(c, ((0, 0), (1, 1)), mode='edge')
            return (p[:, 0:-2:2] + 2.0 * p[:, 1:-1:2] + p[:, 2::2]) * 0.125
        cb = sub((b - y) * (896.0 / 1.8556)); cr = sub((r - y) * (896.0 / 1.5748))
        q = lambda a, lo, hi: np.clip(np.rint(a), lo, hi).astype('<u2').tobytes()
        return q(64.0 + 876.0 * y, 64, 940) + q(512.0 + cb, 64, 960) + q(512.0 + cr, 64, 960)

def to8(a16, seed=1):
    rng = np.random.default_rng(seed)
    f = a16.astype(np.float32) / 257.0
    f += rng.random(f.shape[:2], dtype=np.float32)[..., None] - 0.5
    return np.clip(np.round(f), 0, 255).astype(np.uint8)

def ffmpeg_cmd(out, w, h, crf, fps=FPS, keyint=N, extra=''):
    # aq-mode 3 gives the dark water extra bits; no SAO and a weak deblock keep the painted grain.
    # lookahead, refs and threads are kept small so the encoder stays under about 1 GB.
    # One keyframe for the whole loop, and every other frame a P frame at the keyframe's quantiser
    # (no B frames, no cutree, no skip shortcuts): the motion is a fraction of a code value per frame,
    # and with cheap B frames or a keyframe every 4 s it arrived in blocks and snapped at each keyframe.
    x265 = ('crf=%s:keyint=%d:min-keyint=%d:scenecut=0:open-gop=0:aq-mode=3:aq-strength=0.8:psy-rd=1.0:'
            'no-sao=1:deblock=-1,-1:rc-lookahead=8:bframes=0:ref=2:pools=3:frame-threads=1:'
            'ipratio=1.0:pbratio=1.0:cutree=0:rskip=0:early-skip=0:'
            'colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited:log-level=warning%s'
            % (crf, keyint, keyint, extra))
    return ['ffmpeg', '-hide_banner', '-loglevel', 'warning', '-y',
            '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-color_range', 'tv', '-colorspace', 'bt709', '-s', '%dx%d' % (w, h), '-r', str(fps), '-i', '-',
            '-pix_fmt', 'yuv420p10le',
            '-c:v', 'libx265', '-preset', 'medium', '-x265-params', x265, '-tag:v', 'hvc1',
            '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv',
            '-movflags', '+faststart', '-an', out]

def hwm(pid):
    try:
        for ln in open('/proc/%d/status' % pid):
            if ln.startswith('VmHWM'): return int(ln.split()[1]) // 1024
    except OSError: pass
    return -1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode'); ap.add_argument('args', nargs='*')
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--roi', type=int, nargs=4, default=[0, 0, W, H])
    ap.add_argument('--crf', default='6')
    ap.add_argument('--fx', type=float, default=1.0)
    ap.add_argument('--frames', type=int, default=N)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--keyint', type=int, default=N)
    ap.add_argument('--x265', default='')
    a = ap.parse_args()
    r = Renderer()
    if a.mode == 'still':
        img = to8(r.frame(int(a.args[0]), tuple(a.roi), a.fx))
        cv2.imwrite(a.args[1], img[..., ::-1])
    elif a.mode == 'video':
        x0, y0, w, h = a.roi
        p = subprocess.Popen(ffmpeg_cmd(a.args[0], w, h, a.crf, FPS / a.step, a.keyint, a.x265), stdin=subprocess.PIPE)
        peak = 0
        try:
            for k in range(0, a.frames, a.step):   # frames 0..N-1 only; frame N would repeat frame 0
                p.stdin.write(r.frame_yuv((a.start + k) % N, tuple(a.roi), a.fx))
                if k % 16 == 0: peak = max(peak, hwm(p.pid))
            peak = max(peak, hwm(p.pid))
        finally:
            p.stdin.close()
            while p.poll() is None:
                peak = max(peak, hwm(p.pid)); time.sleep(0.2)
        print('ffmpeg peak RSS %d MB, renderer peak RSS %d MB, exit %d' % (peak, hwm(os.getpid()), p.returncode))
    elif a.mode == 'npy':                          # raw frames for analysis
        fr = [r.frame(int(i), tuple(a.roi), a.fx) for i in a.args[1:]]
        np.save(a.args[0], np.stack(fr))

if __name__ == '__main__':
    main()
