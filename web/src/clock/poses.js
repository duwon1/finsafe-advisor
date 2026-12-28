// 장면마다 눈의 자리(eye), 보는 방향(turn), 렌즈(f: 화면 높이 절반을 1로 본 초점거리), 소실점의 자리(at: 화면 -1~1), 천장 빛(fill)과 오는 쪽(sky), 길게 걸린 등(key)과 그 각도(lamp), 노출(exp), 카메라를 기울인 각도(roll)와 기울인 그림을 옮기는 만큼(pan), 글자 쪽의 그늘(shade), 멈춘 그림으로 보여 줄 순간(rest: loop.js의 tau)
export const POSES = {
  hero: { pan: [.32, .20], roll: -.72, eye: [-2.2, .3, 3.9], turn: 0, f: 1.9, at: [0, .6], sky: .5, fill: 1.25, key: 1, lamp: -.10, exp: 1.38, shade: 0, rest: 4.4 },
  ask: { pan: [.34, .20], roll: -.60, eye: [-1.4, .3, 3.4], turn: 0, f: 1.8, at: [0, .7], sky: .5, fill: 1.4, key: 1, lamp: -.10, exp: 1.40, shade: 0, rest: 4.4 },
  out: { pan: [.36, .24], roll: -.52, eye: [-3.4, .3, 5.6], turn: 0, f: 1.8, at: [0, .9], sky: .5, fill: 1.0, key: .75, lamp: -.10, exp: 1.05, shade: 0, rest: 4.4 },
  lit: { pan: [.36, .20], roll: -.85, eye: [-1.7, .3, 3.6], turn: 0, f: 2.0, at: [0, .66], sky: .5, fill: 1.4, key: 1.25, lamp: -.10, exp: 1.42, shade: 0, rest: 4.4 },
  how: { pan: [.36, .20], roll: -.85, eye: [-1.7, .3, 3.6], turn: 0, f: 2.0, at: [0, .66], sky: .5, fill: .4, key: .3, lamp: -.10, exp: .7, shade: 1, rest: 4.4 },
  gate: { pan: [.64, .34], roll: -.70, eye: [-2.2, .3, 3.9], turn: 0, f: 1.9, at: [0, .6], sky: .5, fill: .9, key: .8, lamp: -.10, exp: 1.30, shade: 1, rest: 4.4 },
  chat: { pan: [.62, .30], roll: -.62, eye: [-2.2, .3, 3.9], turn: 0, f: 1.7, at: [0, .6], sky: .5, fill: 1, key: 1, lamp: -.2, exp: 1.45, shade: 0, rest: -2.4 },
  shut: { pan: [.62, .30], roll: -.62, eye: [-2.2, .3, 3.9], turn: 0, f: 1.7, at: [0, .6], sky: .5, fill: .4, key: .3, lamp: -.2, exp: 1.0, shade: 0, rest: -2.4 },   // 챗봇에서 AI가 자기 말을 버리는 동안
};
// 글자가 놓이는 쪽의 그늘. shade가 0이면 첫째(글이 왼쪽 아래), 1이면 둘째(글이 왼쪽을 길게 차지하는 로그인), -1이면 없다. angle: 어두운 쪽에서 밝은 쪽으로 가는 각도, at: 그 길의 자리(0~1), dark: 그 자리의 어둡기
// 까만 막을 덮는 것이 아니라 필름에 닿는 빛을 줄인다. 그래서 어두운 쪽에서도 금이 금색으로 남는다(shaders.js의 veil)
export const SHADES = {
  desk: [{ angle: 38, at: [0, .20, .38, .54, .68], dark: [.90, .80, .58, .27, 0] }, { angle: 90, at: [.10, .28, .44, .60, .76], dark: [.93, .80, .53, .20, 0] }],
  phone: [{ angle: 16, at: [0, .22, .38, .52, .64], dark: [.90, .81, .64, .29, 0] }, { angle: 8, at: [.46, .60, .78, .99, 1], dark: [1, .82, .44, .13, .13] }],
};
// 휴대폰(세로로 긴 화면). 시계가 화면을 다 채운다. 밝은 쪽은 오른쪽 위, 글은 왼쪽 아래다. 컴퓨터의 자세에서 다른 값만 적는다
const P = { turn: 0, pace: .05, sky: .5, lamp: -.10, rest: 4.4 };
export const PHONE = {
  hero: { ...P, roll: -.60, eye: [-2.2, .30, 3.9], f: 1.62, at: [0, .30], pan: [.10, .62] },
  ask: { ...P, roll: -.60, eye: [-1.2, .30, 3.4], f: 1.50, at: [0, .50], pan: [.20, .60] },
  out: { ...P, roll: -.70, eye: [-3.0, .30, 5.4], f: 1.60, at: [0, .60], pan: [.20, .58] },
  lit: { ...P, roll: -.80, eye: [-2.2, .35, 3.9], f: 1.50, at: [0, .40], pan: [.26, .62] },
  how: { ...P, roll: -.80, eye: [-2.2, .35, 3.9], f: 1.50, at: [0, .40], pan: [.26, .62], shade: 0 },
  chat: { shade: -1 }, shut: { shade: -1 },
};
// 시계의 금속: 블랙 크롬과 18K 금. steel은 강철에, gold는 눈금 띠와 굴림대 테에, outer는 바깥 고리로 갈수록 강철에 섞는 색과 정도다. gloss는 크롬의 광택. luxe는 모서리의 금테, 나사의 금, 굴림대의 금, 검은 면의 깊이
export const METAL = { steel: [.26, .26, .285], gold: [1.38, .94, .62], outer: [.20, .20, .225, .7], gloss: 1.15, luxe: [.9, 1, 0, .85] };
