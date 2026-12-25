// Hero: a live oil film on water, with the headline floating in it and a skimmer boat cutting through.
// One half-float texture holds film thickness (r) and a decaying push velocity (gb).
// The display pass colours the film with thin-film interference, draws a containment
// line at a fixed thickness, and stains the headline wherever oil covers it.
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
  vec2 c = tall>.5 ? vec2(.55*aspect,.66) : vec2(.64*aspect,.58);
  vec2 d = q-c; float a=-.38; d=mat2(cos(a),-sin(a),sin(a),cos(a))*d;
  vec2 w = vec2(fbm(q*2.6+t*.02),fbm(q*2.6+9.-t*.017))-.5;
  d += w*.55; float k = tall>.5 ? 1.45 : .86;
  float r = length(d*vec2(1.15,2.5)*k);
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
  vec2 dp=q-vec2(ptr.x*aspect,ptr.y); float g=exp(-dot(dp,dp)/.0026)*down;
  vel+=g*ptr.zw*.32;
  h*=1.-g*min(1.,length(ptr.zw)*18.);
  o=vec4(h,init>.5?vec2(0):vel,1.);
}`;

const DRAW = `#version 300 es
precision highp float; in vec2 uv; out vec4 o;
uniform sampler2D s, title; uniform float t, aspect, rise; uniform vec2 px;
${NOISE}
float sea(vec2 p){ return fbm(p*vec2(5.,9.)+vec2(t*.10,-t*.05))*.65+fbm(p*vec2(19.,31.)-vec2(t*.16,t*.09))*.35; }
void main(){
  vec2 q=vec2(uv.x*aspect,uv.y);
  vec3 st=texture(s,uv).rgb; float h=st.r;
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
  // foam where the boat has just pushed the water
  float wake=smoothstep(.0012,.0085,length(st.gb));
  col+=wake*smoothstep(.42,.72,fbm(q*46.-st.gb*900.))*vec3(.50,.60,.58)*(1.-.6*smoothstep(.1,.5,h));
  // containment line
  float lvl=.17, fw=length(vec2(texture(s,uv+vec2(px.x,0)).r-texture(s,uv-vec2(px.x,0)).r,
                               texture(s,uv+vec2(0,px.y)).r-texture(s,uv-vec2(0,px.y)).r))*.5+1e-4;
  float dist=abs(h-lvl)/fw;
  col=mix(col,vec3(0.),(1.-smoothstep(2.,5.,dist))*.35);
  col=mix(col,vec3(1.,.36,.12),1.-smoothstep(1.1,2.1,dist));
  col=pow(col,vec3(.80));
  // headline: floats on the surface, refracted by the swell, stained where the film covers it
  float up=1.-pow(1.-rise,3.);
  vec2 wob=n.xy*vec2(1./aspect,1.)*mix(.07,.0014,up);
  float shade=textureLod(title,uv+wob+vec2(-.004/aspect,.009),3.2).r;
  col*=1.-.55*shade*up;
  float m=texture(title,uv+wob).r*smoothstep(.0,.55,rise);
  float oiled=smoothstep(.06,.34,h);
  vec3 ink=mix(vec3(.93,.965,.95),.50+.62*film,oiled*.85)+sp*.12;
  o=vec4(mix(col,ink,m),1.);
}`;

const FULLSCREEN = new Float32Array([-1, -1, 3, -1, -1, 3]);
const STEP = 1 / 60;
const IDLE_AFTER = 2600; // ms without a pointer before the boat goes back on patrol

function program(gl, fragment) {
  const p = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, fragment]]) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
    gl.attachShader(p, sh);
  }
  gl.bindAttribLocation(p, 0, 'p');
  gl.linkProgram(p);
  const cache = {};
  return { p, u: (name) => cache[name] ??= gl.getUniformLocation(p, name) };
}

/**
 * Draw the heading's lines at the exact place the browser laid them out.
 * Returns null when this browser's canvas cannot reproduce the font, and then the HTML text stays visible.
 */
function rasterise(heading, canvas) {
  const out = document.createElement('canvas');
  out.width = canvas.width;
  out.height = canvas.height;
  const c = out.getContext('2d'), css = getComputedStyle(heading), size = parseFloat(css.fontSize);
  const box = canvas.getBoundingClientRect(), k = canvas.width / box.width;
  c.scale(k, k);
  c.font = `${css.fontWeight} expanded ${size}px Archivo`;
  if ('letterSpacing' in c) c.letterSpacing = css.letterSpacing;
  c.fillStyle = '#fff';
  for (const line of heading.children) {
    const r = line.getBoundingClientRect(), m = c.measureText(line.textContent);
    const range = document.createRange();
    range.selectNodeContents(line);
    if (Math.abs(m.width - range.getBoundingClientRect().width) > size * .08) return null;
    const { fontBoundingBoxAscent: up, fontBoundingBoxDescent: down } = m;
    c.fillText(line.textContent, r.left - box.left, r.top - box.top + (r.height - up - down) / 2 + up);
  }
  return out;
}

export function startOcean({ canvas, heading, boat: boatEl }, onFail) {
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'low-power' });
  if (!gl || !gl.getExtension('EXT_color_buffer_float') && !gl.getExtension('EXT_color_buffer_half_float')) return onFail();
  gl.getExtension('OES_texture_float_linear');
  let sim, draw;
  try { sim = program(gl, SIM); draw = program(gl, DRAW); } catch (e) { console.warn(e); return onFail(); }
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, FULLSCREEN, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

  const still = matchMedia('(prefers-reduced-motion: reduce)');
  const titleTex = gl.createTexture();
  let buf = [], simW, simH, fresh = true, fontReady = false;
  let t = 40, raf = 0, visible = true, before = 0, debt = 0, rise = 0;
  let quality = 1, slow = 0; // the picture is drawn smaller when the graphics card cannot keep up
  const push = { x: .5, y: .5, dx: 0, dy: 0, on: 0 };
  const boat = { x: 0, y: 0, vx: 0, vy: 0, turn: 0, placed: false };
  const mouse = { x: 0, y: 0, at: -Infinity };

  function floatTarget() {
    const tex = gl.createTexture(), fb = gl.createFramebuffer();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, simW, simH, 0, gl.RGBA, gl.HALF_FLOAT, null);
    for (const f of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, f, gl.LINEAR);
    for (const w of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, w, gl.CLAMP_TO_EDGE);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    return { tex, fb };
  }
  function uploadTitle() {
    const art = fontReady && rasterise(heading, canvas);
    heading.classList.toggle('afloat', !!art);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, titleTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    if (art) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, art);
    else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    for (const w of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, w, gl.CLAMP_TO_EDGE);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.activeTexture(gl.TEXTURE0);
  }
  function resize() {
    const dpr = Math.min(devicePixelRatio || 1, 1.5) * quality;
    const w = Math.max(1, Math.round(canvas.clientWidth * dpr)), h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (w === canvas.width && h === canvas.height && buf.length) return;
    canvas.width = w;
    canvas.height = h;
    for (const b of buf) { gl.deleteTexture(b.tex); gl.deleteFramebuffer(b.fb); }
    const k = 420 / Math.max(w, h);
    simW = Math.round(w * k);
    simH = Math.round(h * k);
    buf = [floatTarget(), floatTarget()];
    fresh = true;
    uploadTitle();
  }

  // The boat chases the pointer, or patrols the slick when nobody is steering.
  function steer(now) {
    const w = canvas.clientWidth, h = canvas.clientHeight, idle = now - mouse.at > IDLE_AFTER;
    if (!boat.placed) Object.assign(boat, { x: w * .92, y: h * .62, placed: true });
    const tx = idle ? w * (.6 + .3 * Math.sin(t * .42)) : mouse.x, ty = idle ? h * (.46 + .22 * Math.sin(t * .67 + 1)) : mouse.y;
    let vx = (tx - boat.x) * .1, vy = (ty - boat.y) * .1;
    const speed = Math.hypot(vx, vy), top = h * (idle ? .0034 : .026);
    if (speed > top) { vx *= top / speed; vy *= top / speed; }
    boat.vx += (vx - boat.vx) * .16;
    boat.vy += (vy - boat.vy) * .16;
    boat.x += boat.vx;
    boat.y += boat.vy;
    const going = Math.hypot(boat.vx, boat.vy);
    if (going > .25) {
      const gap = Math.atan2(boat.vy, boat.vx) - boat.turn;
      boat.turn += Math.atan2(Math.sin(gap), Math.cos(gap)) * .12;
    }
    Object.assign(push, { x: boat.x / w, y: 1 - boat.y / h, dx: boat.vx / w, dy: -boat.vy / h, on: going > .1 ? 1 : 0 });
  }
  function step(now) {
    steer(now);
    const aspect = canvas.width / canvas.height;
    gl.useProgram(sim.p);
    gl.viewport(0, 0, simW, simH);
    gl.bindFramebuffer(gl.FRAMEBUFFER, buf[1].fb);
    gl.bindTexture(gl.TEXTURE_2D, buf[0].tex);
    gl.uniform1f(sim.u('t'), t);
    gl.uniform1f(sim.u('aspect'), aspect);
    gl.uniform1f(sim.u('init'), fresh ? 1 : 0);
    gl.uniform1f(sim.u('tall'), aspect < 1 ? 1 : 0);
    gl.uniform4f(sim.u('ptr'), push.x, push.y, push.dx * aspect, push.dy);
    gl.uniform1f(sim.u('down'), push.on);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    buf.reverse();
    fresh = false;
  }
  function paint() {
    gl.useProgram(draw.p);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindTexture(gl.TEXTURE_2D, buf[0].tex);
    gl.uniform1i(draw.u('title'), 1);
    gl.uniform1f(draw.u('t'), t);
    gl.uniform1f(draw.u('rise'), still.matches ? 1 : rise);
    gl.uniform1f(draw.u('aspect'), canvas.width / canvas.height);
    gl.uniform2f(draw.u('px'), 1 / canvas.width, 1 / canvas.height);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    boatEl.style.transform = `translate(${boat.x}px,${boat.y}px) translate(-50%,-50%) rotate(${boat.turn}rad)`;
  }
  // Fixed 60 Hz steps, so the sea moves at the same speed on every screen.
  function frame(now) {
    raf = 0;
    resize();
    const took = before ? (now - before) / 1000 : STEP;
    before = now;
    debt = Math.min(debt + took, 3 * STEP);
    if (fontReady) rise = Math.min(1, rise + Math.min(took, .25) / 1.5);
    slow = took > .03 && took < .25 ? slow + 1 : Math.max(0, slow - 1);
    if (slow > 45 && quality > .5) { quality *= .75; slow = 0; }
    if (fresh) debt = Math.max(debt, STEP);
    while (debt >= STEP * .9) {
      debt -= STEP;
      t += STEP;
      step(now);
    }
    paint();
    if (visible && !still.matches && !document.hidden) raf = requestAnimationFrame(frame);
    else before = 0;
  }
  const wake = () => { if (!raf) raf = requestAnimationFrame(frame); };

  const follow = (e) => {
    const r = canvas.getBoundingClientRect();
    Object.assign(mouse, { x: e.clientX - r.left, y: e.clientY - r.top, at: performance.now() });
    wake();
  };
  canvas.parentElement.addEventListener('pointermove', follow);
  canvas.parentElement.addEventListener('pointerdown', follow);
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible) wake(); }).observe(canvas);
  new ResizeObserver(wake).observe(canvas);
  document.addEventListener('visibilitychange', wake);
  still.addEventListener('change', wake);
  canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); cancelAnimationFrame(raf); heading.classList.remove('afloat'); onFail(); });
  document.fonts.load('800 expanded 80px Archivo').catch(() => {}).then(() => { fontReady = true; if (buf.length) uploadTitle(); wake(); });
}
