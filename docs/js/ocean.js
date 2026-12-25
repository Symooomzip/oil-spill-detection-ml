// Hero: a live oil film on water. One half-float texture holds film thickness (r)
// and a decaying push velocity (gb). The display pass colours the film with
// thin-film interference and draws a containment line at a fixed thickness.
const VERT = `#version 300 es
in vec2 p; out vec2 uv; void main(){ uv = p*.5+.5; gl_Position = vec4(p,0.,1.); }`;

const NOISE = `
float hash(vec2 p){ p=fract(p*vec2(123.34,456.21)); p+=dot(p,p+45.32); return fract(p.x*p.y); }
float vn(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f);
  return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x),f.y); }
float fbm(vec2 p){ float s=0.,a=.5; for(int i=0;i<5;i++){ s+=a*vn(p); p=mat2(1.6,1.2,-1.2,1.6)*p; a*=.5; } return s; }`;

const SIM = `#version 300 es
precision highp float; in vec2 uv; out vec4 o;
uniform sampler2D s; uniform float t, aspect, init, tall; uniform vec4 ptr; uniform float down;
${NOISE}
float source(vec2 q){
  vec2 c = tall>.5 ? vec2(.52*aspect,.70) : vec2(.68*aspect,.56);
  vec2 d = q-c; float a=-.45; d=mat2(cos(a),-sin(a),sin(a),cos(a))*d;
  vec2 w = vec2(fbm(q*2.6+t*.02),fbm(q*2.6+9.-t*.017))-.5;
  d += w*.55; float k = tall>.5 ? 1.5 : 1.;
  float r = length(d*vec2(1.25,2.7)*k);
  float body = smoothstep(.62,.0,r);
  float streak = fbm(vec2(d.x*2.,d.y*13.)+t*.01);
  return clamp(body*(.45+1.1*streak),0.,1.2);
}
void main(){
  vec2 q=vec2(uv.x*aspect,uv.y); float e=.01;
  vec2 n=q*3.; float T=t*.05;
  vec2 curl=vec2(fbm(n+vec2(0,e)+T)-fbm(n-vec2(0,e)+T),-(fbm(n+vec2(e,0)+T)-fbm(n-vec2(e,0)+T)))/(2.*e);
  vec2 v=texture(s,uv).gb;
  vec2 flow=(curl*.00045+v)/vec2(aspect,1.);
  vec4 c=texture(s,uv-flow);
  float src=source(q);
  float h = init>.5 ? src : mix(c.r,src,.006);
  vec2 vel=c.gb*.965;
  vec2 dp=q-vec2(ptr.x*aspect,ptr.y); float g=exp(-dot(dp,dp)/.0032)*down;
  vel+=g*ptr.zw*.32;
  h*=1.-g*min(1.,length(ptr.zw)*18.);
  o=vec4(h,init>.5?vec2(0):vel,1.);
}`;

const DRAW = `#version 300 es
precision highp float; in vec2 uv; out vec4 o;
uniform sampler2D s; uniform float t, aspect; uniform vec2 px;
${NOISE}
float sea(vec2 p){ return fbm(p*vec2(5.,9.)+vec2(t*.10,-t*.05))*.65+fbm(p*vec2(19.,31.)-vec2(t*.16,t*.09))*.35; }
void main(){
  vec2 q=vec2(uv.x*aspect,uv.y);
  float h=texture(s,uv).r;
  float e=.004; float a=sea(q),bx=sea(q+vec2(e,0)),by=sea(q+vec2(0,e));
  float calm=mix(1.,.28,smoothstep(.05,.3,h));           // oil damps short waves
  vec3 n=normalize(vec3(-(bx-a)/e*.10*calm,-(by-a)/e*.10*calm,1.));
  vec3 L=normalize(vec3(-.55,.6,.62));
  float dif=max(dot(n,L),0.); float sp=pow(max(dot(reflect(-L,n),vec3(0,0,1)),0.),26.);
  vec3 water=mix(vec3(.010,.060,.066),vec3(.050,.215,.215),dif*dif*1.15)+sp*vec3(.42,.55,.52)*.55;
  // film: thickness in nm, interference at three wavelengths
  float nm=60.+h*1150.+(fbm(q*7.+t*.03)-.5)*190.;
  vec3 ph=6.28318*1.42*nm*n.z/vec3(640.,535.,450.);
  vec3 film=pow(sin(ph)*sin(ph),vec3(1.25));
  film=mix(vec3(dot(film,vec3(.3,.5,.2))),film,.62)*vec3(1.05,.98,1.);
  float fade=exp(-h*2.1);                                 // thick oil loses its colours
  vec3 crude=vec3(.030,.024,.020)+sp*.35;
  vec3 oil=crude+film*(.10+.95*fade)*(.32+.85*dif*dif);
  vec3 col=mix(water,oil,smoothstep(.02,.20,h));
  // containment line
  float lvl=.17, fw=length(vec2(texture(s,uv+vec2(px.x,0)).r-texture(s,uv-vec2(px.x,0)).r,
                               texture(s,uv+vec2(0,px.y)).r-texture(s,uv-vec2(0,px.y)).r))*.5+1e-4;
  float dist=abs(h-lvl)/fw;
  col=mix(col,vec3(0.),(1.-smoothstep(2.,5.,dist))*.35);
  col=mix(col,vec3(1.,.36,.12),1.-smoothstep(1.1,2.1,dist));
  o=vec4(pow(col,vec3(.80)),1.);
}`;

export function startOcean(canvas, onFail) {
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'low-power' });
  if (!gl || !gl.getExtension('EXT_color_buffer_float') && !gl.getExtension('EXT_color_buffer_half_float')) return onFail();
  gl.getExtension('OES_texture_float_linear');
  const prog = (fs) => {
    const p = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, fs]]) {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src); gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      gl.attachShader(p, sh);
    }
    gl.bindAttribLocation(p, 0, 'p'); gl.linkProgram(p);
    return { p, u: (n) => gl.getUniformLocation(p, n) };
  };
  let sim, draw;
  try { sim = prog(SIM); draw = prog(DRAW); } catch (e) { console.warn(e); return onFail(); }
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

  let buf = [], sw, sh, fresh = true, t = 40, raf = 0, visible = true;
  const still = matchMedia('(prefers-reduced-motion: reduce)');
  const ptr = { x: .5, y: .5, dx: 0, dy: 0, on: 0 };

  function size() {
    const dpr = Math.min(devicePixelRatio || 1, 1.5);
    const w = Math.max(1, Math.round(canvas.clientWidth * dpr)), h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (w === canvas.width && h === canvas.height && buf.length) return;
    canvas.width = w; canvas.height = h;
    for (const b of buf) { gl.deleteTexture(b.tex); gl.deleteFramebuffer(b.fb); }
    const k = 420 / Math.max(w, h); sw = Math.round(w * k); sh = Math.round(h * k);
    buf = [0, 1].map(() => {
      const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, sw, sh, 0, gl.RGBA, gl.HALF_FLOAT, null);
      for (const [a, b] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, a, b);
      const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      return { tex, fb };
    });
    fresh = true;
  }
  function step() {
    const aspect = canvas.width / canvas.height;
    gl.useProgram(sim.p); gl.viewport(0, 0, sw, sh);
    gl.bindFramebuffer(gl.FRAMEBUFFER, buf[1].fb); gl.bindTexture(gl.TEXTURE_2D, buf[0].tex);
    gl.uniform1f(sim.u('t'), t); gl.uniform1f(sim.u('aspect'), aspect); gl.uniform1f(sim.u('init'), fresh ? 1 : 0);
    gl.uniform1f(sim.u('tall'), aspect < 1 ? 1 : 0);
    gl.uniform4f(sim.u('ptr'), ptr.x, ptr.y, ptr.dx * aspect, ptr.dy); gl.uniform1f(sim.u('down'), ptr.on);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    buf.reverse(); fresh = false; ptr.on = 0; ptr.dx = ptr.dy = 0;
  }
  function paint() {
    gl.useProgram(draw.p); gl.viewport(0, 0, canvas.width, canvas.height);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.bindTexture(gl.TEXTURE_2D, buf[0].tex);
    gl.uniform1f(draw.u('t'), t); gl.uniform1f(draw.u('aspect'), canvas.width / canvas.height);
    gl.uniform2f(draw.u('px'), 1 / canvas.width, 1 / canvas.height);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
  function frame() {
    raf = 0; size(); t += 1 / 60; step(); paint();
    if (visible && !still.matches && !document.hidden) raf = requestAnimationFrame(frame);
  }
  const wake = () => { if (!raf) raf = requestAnimationFrame(frame); };
  const host = canvas.parentElement;
  let last = null;
  host.addEventListener('pointermove', (e) => {
    const r = canvas.getBoundingClientRect(), x = (e.clientX - r.left) / r.width, y = 1 - (e.clientY - r.top) / r.height;
    if (last) { ptr.dx += x - last.x; ptr.dy += y - last.y; ptr.on = 1; }
    last = { x, y }; ptr.x = x; ptr.y = y; wake();
  });
  host.addEventListener('pointerleave', () => { last = null; });
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible) wake(); }).observe(canvas);
  new ResizeObserver(wake).observe(canvas);
  document.addEventListener('visibilitychange', wake);
  still.addEventListener('change', wake);
  canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); cancelAnimationFrame(raf); onFail(); });
}
