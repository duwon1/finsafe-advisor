// 기계의 모양. 길이 1은 1미터쯤이고 z가 위다. 눈은 가운데 위에서 +x 쪽을 본다.
// 벽마다 좁은 틈이 45도(STEP)마다 하나씩 있다. 벽의 모든 무늬는 45도마다 되풀이되어, 한 칸 돌면 처음과 똑같다.
export const HALF = .045;   // 틈의 반너비
export const STEP = Math.PI / 4, ROLL = { n: 96, r: 4.14, a: .09, z0: 1.10, z1: 1.62 };   // 굴림대(롤러) 96개
// 벽마다 안쪽과 바깥 반지름, 꼭대기 높이.
export const RINGS = [[0, 0, 0], [3, 3.9, 1.18], [4.045, 4.235, 1.69], [4.36, 5.4, 1.8], [5.44, 6.25, 2.22], [6.29, 7.15, 2.6], [7.19, 8.35, 2.95]];
export const HOUSE = [8.42, 9.6, 3.46];   // 돌지 않는 바깥 벽
const TAU = Math.PI * 2;

// 재질 번호: 0 돌려 깎은 강철, 1 광낸 모서리, 2 샴페인색 눈금 띠, 3 세로 골, 4 굴림대, 5 틈의 옆면, 6 돌 바닥, 7 틈의 바닥, 8 톱니, 9 바깥 벽
export function build() {
  const V = [], I = []; let n = 0;
  const put = (x, y, z, nx, ny, nz, m, k, s) => { V.push(x, y, z, nx, ny, nz, m, k, s); return n++; };
  const quad = (a, b, c, d) => I.push(a, b, c, a, c, d);
  // 선(안쪽 아래에서 위로, 바깥으로)을 z축 둘레로 돌린다. cuts가 있으면 그 수만큼 고르게 틈을 낸다
  function lathe(k, pts, cuts = 0) {
    const arcs = cuts || 1, seg = 360 / arcs, half = cuts ? HALF : 0;
    for (let e = 0; e + 1 < pts.length; e++) {
      const [ra, za, m] = pts[e], [rb, zb] = pts[e + 1], dr = rb - ra, dz = zb - za, l = Math.hypot(dr, dz); if (l < 1e-6) continue;
      const nr = -dz / l, nz = dr / l, ea = half ? Math.asin(half / Math.max(ra, half)) : 0, eb = half ? Math.asin(half / Math.max(rb, half)) : 0, wide = TAU / arcs;
      for (let s = 0; s < arcs; s++) {
        for (let j = 0; j <= seg; j++) {
          const t = j / seg, fa = wide * s + ea + (wide - 2 * ea) * t, fb = wide * s + eb + (wide - 2 * eb) * t;
          const a = put(ra * Math.cos(fa), ra * Math.sin(fa), za, nr * Math.cos(fa), nr * Math.sin(fa), nz, m, k, 0);
          put(rb * Math.cos(fb), rb * Math.sin(fb), zb, nr * Math.cos(fb), nr * Math.sin(fb), nz, m, k, .999);
          if (j) quad(a - 2, a - 1, a + 1, a);
        }
        if (half && dr > 1e-6) for (const y of [half, -half]) {   // 틈의 옆면
          const c = Math.cos(wide * s), d = Math.sin(wide * s), g = -Math.sign(y), at = (r, z) => { const x = Math.sqrt(r * r - y * y); return put(x * c - y * d, x * d + y * c, z, -g * d, g * c, 0, 5, k, 0); };
          quad(at(ra, 0), at(rb, 0), at(rb, zb), at(ra, za));
        }
      }
    }
  }
  // 0: 돌지 않는 것. 돌 바닥, 틈의 바닥, 바깥 벽
  lathe(0, [[.0005, 0, 6], [2.915, 0, 1], [2.935, -.02, 7], [2.94, -.3, 7]]);
  lathe(0, [[2.94, -.3, 7], [3, -.3, 7], [3.01, 0, 7], [9.6, 0, 7]]);
  // 1: 맨 앞 벽. 눈금을 새긴 비스듬한 띠가 윗모서리에 있다
  const still = I.length;   // 여기까지가 바닥이다. 바닥에 비친 모습을 그릴 때 뺀다
  lathe(0, [[8.42, 0, 9], [8.42, HOUSE[2], 9]]); lathe(0, [[8.42, HOUSE[2], 9], [8.42, 9, 9]]);
  lathe(1, [[3, 0, 0], [3, .1, 1], [3.02, .12, 0], [3.02, .84, 1], [3.05, .86, 0], [3.05, .905, 1], [3.02, .925, 1], [3.02, .935, 2], [3.15, 1.125, 1], [3.165, 1.135, 0], [3.165, 1.16, 1], [3.185, 1.18, 0], [3.86, 1.18, 1], [3.89, 1.15, 0], [3.89, 0, 0]], 8);
  // 2: 굴림대와 그것을 잡는 샴페인색 테
  lathe(2, [[3.96, 1.0, 2], [3.96, 1.06, 1], [3.98, 1.08, 2], [4.3, 1.08, 2], [4.32, 1.0, 2]]);
  lathe(2, [[4.02, 1.625, 2], [4.02, 1.67, 1], [4.04, 1.69, 2], [4.24, 1.69, 1], [4.26, 1.67, 2], [4.26, 1.625, 2]]);
  for (let i = 0; i < ROLL.n; i++) {
    const f = (i + .5) / ROLL.n * TAU, cx = ROLL.r * Math.cos(f), cy = ROLL.r * Math.sin(f), a = ROLL.a, c = .014, seg = 20;
    const P = [[a, ROLL.z0], [a, ROLL.z1 - c], [a - c, ROLL.z1]], q = [[1, 0], [.7071, .7071]];
    for (let e = 0; e < 2; e++) for (let j = 0; j <= seg; j++) {
      const g = j / seg * TAU, C = Math.cos(g), S = Math.sin(g);
      const v = put(cx + P[e][0] * C, cy + P[e][0] * S, P[e][1], q[e][0] * C, q[e][0] * S, q[e][1], 4, 2, 0);
      put(cx + P[e + 1][0] * C, cy + P[e + 1][0] * S, P[e + 1][1], q[e][0] * C, q[e][0] * S, q[e][1], 4, 2, 0);
      if (j) quad(v - 2, v - 1, v + 1, v);
    }
  }
  // 3~6: 뒤쪽 벽들
  lathe(3, [[4.36, 1, 0], [4.36, 1.775, 1], [4.385, 1.8, 0], [4.7, 1.8, 1], [4.71, 1.785, 0], [4.76, 1.785, 1], [4.77, 1.8, 0], [5.37, 1.8, 1], [5.4, 1.77, 0], [5.4, 0, 0]], 8);
  lathe(4, [[5.44, 1.6, 3], [5.44, 2.19, 1], [5.47, 2.22, 0], [6.22, 2.22, 1], [6.25, 2.19, 0], [6.25, 0, 0]], 8);
  teeth(5, 200, 6.29, 6.4, 6.46, 2, 2.6);
  lathe(5, [[6.46, 2.6, 0], [7.12, 2.6, 1], [7.15, 2.57, 0], [7.15, 0, 0]], 8);
  lathe(6, [[7.19, 2.2, 0], [7.19, 2.92, 1], [7.22, 2.95, 0], [8.32, 2.95, 1], [8.35, 2.92, 0], [8.35, 0, 0]], 8);
  // 안쪽으로 난 톱니
  function teeth(k, count, tip, root, back, zb, zt) {
    const p = TAU / count, path = [];
    for (let i = 0; i < count; i++) { const o = i * p; path.push([root, o + p * .17], [tip, o + p * .30], [tip, o + p * .70], [root, o + p * .83]); }
    for (let i = 0; i < path.length; i++) {
      const [ra, fa] = path[i], [rb, f] = path[(i + 1) % path.length], fb = i + 1 === path.length ? f + TAU : f;
      const ax = ra * Math.cos(fa), ay = ra * Math.sin(fa), bx = rb * Math.cos(fb), by = rb * Math.sin(fb), l = Math.hypot(bx - ax, by - ay), nx = -(by - ay) / l, ny = (bx - ax) / l;
      quad(put(ax, ay, zb, nx, ny, 0, 8, k, 0), put(bx, by, zb, nx, ny, 0, 8, k, 0), put(bx, by, zt, nx, ny, 0, 8, k, 0), put(ax, ay, zt, nx, ny, 0, 8, k, 0));
      quad(put(ax, ay, zt, 0, 0, 1, 0, k, 0), put(bx, by, zt, 0, 0, 1, 0, k, 0), put(back * Math.cos(fb), back * Math.sin(fb), zt, 0, 0, 1, 0, k, 0), put(back * Math.cos(fa), back * Math.sin(fa), zt, 0, 0, 1, 0, k, 0));
    }
  }
  return { vertices: new Float32Array(V), indices: new Uint32Array(I), still };
}

// 반지름마다 꼭대기 높이. 그늘을 셀 때 쓴다
export function height(r) {
  if (r < 3) return 0; if (r < 3.16) return .935 + (r - 3) * 1.4; if (r < 3.89) return 1.18; if (r < 4.02) return 1.06; if (r < 4.26) return 1.69;
  for (const [a, b, h] of RINGS.slice(3)) if (r >= a && r < b) return h; return r > 4.36 && r < 8.42 ? 1.2 : 0;
}
