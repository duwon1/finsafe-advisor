// 기계를 화면에 그린다. 그물을 한 번 올려 두고, 장면마다 눈의 자리와 벽의 각도와 빛만 바꾼다.
import { build, height } from './rings.js';
import * as SRC from './shaders.js';
import { METAL } from './poses.js';

const rgba16 = g => [g.RGBA16F, g.RGBA, g.HALF_FLOAT];
export async function machine(canvas, quality = 1) {
  const g = canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
  if (!g || !g.getExtension('EXT_color_buffer_float')) throw new Error('WebGL2가 없다');
  g.getExtension('OES_texture_float_linear'); const af = g.getExtension('EXT_texture_filter_anisotropic');
  const later = g.getExtension('KHR_parallel_shader_compile'), program = (vs, fs) => {
    const p = g.createProgram(), u = {}, parts = [[g.VERTEX_SHADER, vs], [g.FRAGMENT_SHADER, fs]].map(([type, src]) => { const s = g.createShader(type); g.shaderSource(s, src); g.compileShader(s); g.attachShader(p, s); return s; });
    g.linkProgram(p);
    return { done: () => !later || g.getProgramParameter(p, later.COMPLETION_STATUS_KHR), check() { if (!g.getProgramParameter(p, g.LINK_STATUS)) throw new Error(parts.map(s => g.getShaderInfoLog(s)).join('\n') + g.getProgramInfoLog(p)); },
      use() { g.useProgram(p); return this; }, set(name, kind, ...v) { g['uniform' + kind](u[name] ??= g.getUniformLocation(p, name), ...v); return this; } };
  };
  const ring = program(SRC.RING_VS, SRC.RING_FS), air = program(SRC.FULL_VS, SRC.AIR_FS), down = program(SRC.FULL_VS, SRC.DOWN_FS), up = program(SRC.FULL_VS, SRC.UP_FS), film = program(SRC.FULL_VS, SRC.FILM_FS), all = [ring, air, down, up, film];

  // 그물
  const { vertices, indices, still } = build(), mesh = g.createVertexArray(), empty = g.createVertexArray();
  g.bindVertexArray(mesh); g.bindBuffer(g.ARRAY_BUFFER, g.createBuffer()); g.bufferData(g.ARRAY_BUFFER, vertices, g.STATIC_DRAW);
  [[3, 0], [3, 12], [3, 24]].forEach(([n, at], i) => { g.enableVertexAttribArray(i); g.vertexAttribPointer(i, n, g.FLOAT, false, 36, at); });
  g.bindBuffer(g.ELEMENT_ARRAY_BUFFER, g.createBuffer()); g.bufferData(g.ELEMENT_ARRAY_BUFFER, indices, g.STATIC_DRAW); g.bindVertexArray(empty);

  const texture = (w, h, [inner, form, type], data = null, { mips = false, wrap = g.CLAMP_TO_EDGE } = {}) => {
    const t = g.createTexture(); g.bindTexture(g.TEXTURE_2D, t); g.texImage2D(g.TEXTURE_2D, 0, inner, w, h, 0, form, type, data);
    g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, mips ? g.LINEAR_MIPMAP_LINEAR : g.LINEAR); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MAG_FILTER, g.LINEAR);
    g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_S, wrap); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_T, wrap); if (mips && data) g.generateMipmap(g.TEXTURE_2D); return t;
  };
  const heights = texture(1024, 1, [g.R32F, g.RED, g.FLOAT], Float32Array.from({ length: 1024 }, (_, i) => height((i + .5) / 102.4)));
  const noise = texture(512, 512, [g.RGBA8, g.RGBA, g.UNSIGNED_BYTE], grains(512), { mips: true, wrap: g.REPEAT });
  if (af) g.texParameterf(g.TEXTURE_2D, af.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(4, g.getParameter(af.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));

  const target = (w, h, depth) => { const t = texture(w, h, rgba16(g), null, { mips: depth === 'mips' }), b = g.createFramebuffer(); g.bindFramebuffer(g.FRAMEBUFFER, b); g.framebufferTexture2D(g.FRAMEBUFFER, g.COLOR_ATTACHMENT0, g.TEXTURE_2D, t, 0);
    let r; if (depth) { r = g.createRenderbuffer(); g.bindRenderbuffer(g.RENDERBUFFER, r); g.renderbufferStorage(g.RENDERBUFFER, g.DEPTH_COMPONENT24, w, h); g.framebufferRenderbuffer(g.FRAMEBUFFER, g.DEPTH_ATTACHMENT, g.RENDERBUFFER, r); }
    return { t, b, w, h, free() { g.deleteTexture(t); g.deleteFramebuffer(b); if (r) g.deleteRenderbuffer(r); } }; };
  const smooth = (w, h) => { const b = g.createFramebuffer(), n = Math.min(4, g.getParameter(g.MAX_SAMPLES)), rb = [g.RGBA16F, g.DEPTH_COMPONENT24].map((f, i) => { const r = g.createRenderbuffer(); g.bindRenderbuffer(g.RENDERBUFFER, r); g.renderbufferStorageMultisample(g.RENDERBUFFER, n, f, w, h); return r; });
    g.bindFramebuffer(g.FRAMEBUFFER, b); g.framebufferRenderbuffer(g.FRAMEBUFFER, g.COLOR_ATTACHMENT0, g.RENDERBUFFER, rb[0]); g.framebufferRenderbuffer(g.FRAMEBUFFER, g.DEPTH_ATTACHMENT, g.RENDERBUFFER, rb[1]);
    return { b, w, h, free() { g.deleteFramebuffer(b); rb.forEach(r => g.deleteRenderbuffer(r)); } }; };

  while (!all.every(p => p.done())) await new Promise(r => setTimeout(r, 30));   // 셰이더를 준비하는 동안 화면을 붙잡지 않는다
  all.forEach(p => p.check());

  let W, H, big, flat, pool, hist, glow, n = 0;
  function size() {
    const r = canvas.getBoundingClientRect(), d = Math.min(2, window.devicePixelRatio || 1); for (const x of [big, flat, pool, ...hist ?? [], ...glow ?? []]) x?.free();
    canvas.width = Math.max(1, Math.round(r.width * d)); canvas.height = Math.max(1, Math.round(r.height * d)); const k = Math.min(quality, Math.sqrt(1.4e6 / (canvas.width * canvas.height))); W = Math.max(8, Math.round(canvas.width * k)); H = Math.max(8, Math.round(canvas.height * k));
    big = smooth(W, H); flat = target(W, H); pool = target(W >> 1, H >> 1, 'mips'); hist = [target(W, H), target(W, H)]; glow = []; for (let w = Math.max(4, W >> 1), h = Math.max(4, H >> 1); !glow.length || glow.length < 6 && w > 8 && h > 8; w >>= 1, h >>= 1) glow.push(target(w, h)); n = 0;
  }
  size();
  const bind = (unit, t) => { g.activeTexture(g.TEXTURE0 + unit); g.bindTexture(g.TEXTURE_2D, t); };
  const into = t => { g.bindFramebuffer(g.FRAMEBUFFER, t?.b ?? null); g.viewport(0, 0, t?.w ?? canvas.width, t?.h ?? canvas.height); };
  const full = () => g.drawArrays(g.TRIANGLES, 0, 3);
  const halton = (i, b) => { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; };

  return {
    resize: size, quality(q) { quality = q; size(); }, reset() { n = 0; },
    // s: { eye, turn, f, at, ring[1~6], sky, fill, key, lamp, exp }. keep: 새 그림을 섞는 비율. 비워 두면 처음부터 고르게 쌓는다. lens: 렌즈 구멍의 크기(앞뒤가 흐려진다)
    draw(s, keep, lens = 0) {
      const aspect = W / H, jx = lens ? (halton(n % 64 + 1, 2) - .5) * 2 / W : 0, jy = lens ? (halton(n % 64 + 1, 3) - .5) * 2 / H : 0, at = [s.at[0] + jx, s.at[1] + jy];
      const la = halton(n % 64 + 1, 5) * Math.PI * 2, lr = Math.sqrt(halton(n % 64 + 1, 7)) * lens, lx = lr * Math.cos(la), lz = lr * Math.sin(la), focus = 3 - s.eye[0];   // 렌즈의 여러 자리에서 본 것을 포개면 초점이 생긴다
      at[0] += s.f / aspect * lx / focus; at[1] += s.f * lz / focus;
      const yaw = s.turn, fw = [Math.cos(yaw), Math.sin(yaw), 0], rt = [Math.sin(yaw), -Math.cos(yaw), 0], near = .08, far = 40;
      const ex = s.eye[0] + rt[0] * lx, ey = s.eye[1] + rt[1] * lx, ez = s.eye[2] + lz;
      const matrix = mz => { const a = s.f / aspect, z = (far + near) / (far - near), row = (v, w) => [v[0], v[1], v[2], w];
        const F = row(fw, -(fw[0] * ex + fw[1] * ey)), R = row(rt, -(rt[0] * ex + rt[1] * ey)), U = [0, 0, 1, -ez];
        const x = F.map((q, i) => a * R[i] + at[0] * q), y = F.map((q, i) => s.f * U[i] + at[1] * q), rc = Math.cos(s.roll), rs = Math.sin(s.roll), pan = s.pan;   // roll: 화면 한가운데를 축으로 카메라를 기울인다. pan: 기울인 그림을 화면에서 옮긴다(-1~1)
        const X = x.map((v, i) => rc * v - rs * y[i] / aspect + pan[0] * F[i]), Y = y.map((v, i) => rs * aspect * x[i] + rc * v + pan[1] * F[i]), Z = F.map((q, i) => z * q - (i === 3 ? 2 * near * far / (far - near) : 0));
        return [0, 1, 2, 3].flatMap(i => [X[i], Y[i], Z[i], F[i]]); };
      const ang = [0, ...s.ring], sky = s.sky, c = Math.cos(s.lamp), d = Math.sin(s.lamp), hang = r => [r * c, r * d, 5.2 + r * .18];   // 등은 기계 한가운데 위에서 뒤쪽으로 뻗어 있다

      const scene = (t, mz, w, h) => {
        g.bindFramebuffer(g.FRAMEBUFFER, t.b); g.viewport(0, 0, w, h); g.enable(g.DEPTH_TEST); g.depthMask(true); g.clearColor(0, 0, 0, 0); g.clear(g.COLOR_BUFFER_BIT | g.DEPTH_BUFFER_BIT); g.bindVertexArray(mesh);
        ring.use().set('P', 'Matrix4fv', false, matrix(mz)).set('A', '1fv', ang).set('Q', '2f', s.fill, s.key).set('KA', '3f', ...hang(1.5)).set('KB', '3f', ...hang(11)).set('MZ', '1f', mz).set('C', '3f', ex, ey, ez).set('F', '3f', fw[0], fw[1], s.f).set('TS', '3f', ...METAL.steel).set('TG', '3f', ...METAL.gold).set('TO', '4f', ...METAL.outer).set('CH', '1f', METAL.gloss).set('LX', '4f', ...METAL.luxe).set('RS', '2f', w, h)
          .set('LP', '4f', ...s.light.lamp).set('LR', '2f', ...s.light.rest)
          .set('SKY', '3f', .757 * Math.cos(sky), .757 * Math.sin(sky), .653).set('BACK', '3f', -.597, .398, .697).set('tH', '1i', 0).set('tN', '1i', 1).set('tM', '1i', 2);
        bind(0, heights); bind(1, noise); bind(2, mz > 0 ? pool.t : heights);
        { const from = mz < 0 ? still : 0; g.drawElements(g.TRIANGLES, indices.length - from, g.UNSIGNED_INT, from * 4); } g.disable(g.DEPTH_TEST); g.bindVertexArray(empty);
      };
      scene(pool, -1, pool.w, pool.h); bind(0, pool.t); g.generateMipmap(g.TEXTURE_2D);
      scene(big, 1, W, H);
      g.bindFramebuffer(g.READ_FRAMEBUFFER, big.b); g.bindFramebuffer(g.DRAW_FRAMEBUFFER, flat.b); g.blitFramebuffer(0, 0, W, H, 0, 0, W, H, g.COLOR_BUFFER_BIT, g.NEAREST);

      const now = hist[n & 1], old = hist[1 - (n & 1)]; into(now); bind(0, flat.t); bind(1, old.t);
      air.use().set('Q', '2f', s.fill, s.key).set('K', '1f', n === 0 ? 1 : keep ?? 1 / (n + 1)).set('tC', '1i', 0).set('tP', '1i', 1); full();

      let from = now; down.use().set('T', '1i', 0); for (const t of glow) { into(t); bind(0, from.t); down.set('RS', '2f', t.w, t.h); full(); from = t; }
      up.use().set('T', '1i', 0); g.enable(g.BLEND); g.blendFunc(g.ONE, g.ONE);
      for (let i = glow.length - 1; i > 0; i--) { into(glow[i - 1]); bind(0, glow[i].t); up.set('RS', '2f', glow[i - 1].w, glow[i - 1].h).set('G', '1f', .85); full(); } g.disable(g.BLEND);
      into(null); bind(0, now.t); bind(1, glow[0].t); film.use().set('T', '1i', 0).set('G', '1i', 1).set('RS', '2f', canvas.width, canvas.height).set('X', '1f', s.exp).set('VA', '2f', ...s.dim).set('VG', '2f', ...s.veil.map(v => v.angle * Math.PI / 180)).set('VP', '1fv', s.veil.flatMap(v => v.at)).set('VD', '1fv', s.veil.flatMap(v => v.dark)).set('SEED', '1f', n % 13 * 7.7); full();
      n++;
    },
    wait() { g.readPixels(0, 0, 1, 1, g.RGBA, g.UNSIGNED_BYTE, new Uint8Array(4)); },   // 다 그릴 때까지 기다린다
  };
}

// 깎은 자국(R: 가로로 긴 줄), 돌 알갱이(G), 부드러운 얼룩(B)
function grains(n) {
  let seed = 7; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647, out = new Uint8ClampedArray(n * n * 4), a = new Float32Array(n * n), b = new Float32Array(n * n);
  for (let o = 0; o < 6; o++) { const step = 1 << o, amp = [.5, .6, .7, .7, .6, .5][o], cut = 4;
    for (let y = 0; y < n; y += step) { const v = Array.from({ length: cut }, rnd), shift = rnd() * n; for (let x = 0; x < n; x++) { const u = ((x + shift) % n) / n * cut, i = Math.floor(u), k = u - i, s = k * k * (3 - 2 * k), w = (v[i % cut] * (1 - s) + v[(i + 1) % cut] * s - .5) * amp; for (let j = 0; j < step; j++) a[(y + j) * n + x] += w; } } }
  for (const [cells, amp] of [[4, .5], [8, .3], [16, .2], [32, .12]]) { const v = Float32Array.from({ length: cells * cells }, rnd);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const u = x / n * cells, w = y / n * cells, i = Math.floor(u), j = Math.floor(w), p = u - i, q = w - j, s = p * p * (3 - 2 * p), t = q * q * (3 - 2 * q), at = (X, Y) => v[(Y % cells) * cells + X % cells];
      b[y * n + x] += ((at(i, j) * (1 - s) + at(i + 1, j) * s) * (1 - t) + (at(i, j + 1) * (1 - s) + at(i + 1, j + 1) * s) * t) * amp; } }
  for (let i = 0; i < n * n; i++) { out[i * 4] = 128 + a[i] * 105; const r = rnd(); out[i * 4 + 1] = r * r * 255; out[i * 4 + 2] = Math.min(255, b[i] / 1.12 * 255); out[i * 4 + 3] = 255; }
  return new Uint8Array(out.buffer);
}
