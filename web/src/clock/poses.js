// 카메라: 눈의 자리(eye), 보는 방향(turn), 렌즈(f: 화면 높이 절반을 1로 본 초점거리), 소실점의 자리(at: 화면 -1~1), 카메라를 기울인 각도(roll)와 기울인 그림을 옮기는 만큼(pan)
// 메인, 로그인, 투자성향, 설문, 개인정보가 카메라 하나를 함께 쓴다. 장면이 바뀌어도 구도는 그대로이고 시계만 돈다
const DESK = { eye: [-1.788, .322, 3.657], turn: 0, f: 1.929, at: [0, .596], roll: -.704, pan: [.341, .263] };
const HAND = { eye: [-1.531, .345, 3.483], turn: 0, f: 1.593, at: [0, .355], roll: -.61, pan: [.131, .64], pace: .05 };
// 장면마다 다른 밝기: 천장 빛(fill)과 오는 쪽(sky), 길게 걸린 등(key)과 그 각도(lamp), 노출(exp), 글자 쪽의 그늘(shade). 멈춘 그림으로 보여 줄 순간(rest: loop.js의 tau)
export const POSES = {
  hero: { ...DESK, sky: .5, fill: 1.25, key: 1, lamp: -.10, exp: 1.38, shade: 0, rest: 4.4 },
  ask: { ...DESK, sky: .5, fill: 1.4, key: 1, lamp: -.10, exp: 1.40, shade: 0, rest: 4.4 },
  out: { ...DESK, sky: .5, fill: 1.0, key: .75, lamp: -.10, exp: 1.05, shade: 0, rest: 4.4 },
  lit: { ...DESK, sky: .5, fill: 1.4, key: 1.25, lamp: -.10, exp: 1.42, shade: 0, rest: 4.4 },
  how: { ...DESK, sky: .5, fill: .4, key: .3, lamp: -.10, exp: .7, shade: 1, rest: 4.4 },
  gate: { ...DESK, sky: .5, fill: .9, key: .8, lamp: -.10, exp: 1.30, shade: 1, rest: 4.4 },
  chat: { pan: [.62, .30], roll: -.62, eye: [-2.2, .3, 3.9], turn: 0, f: 1.7, at: [0, .6], sky: .5, fill: 1, key: 1, lamp: -.2, exp: 1.45, shade: 0, rest: -2.4 },
  shut: { pan: [.62, .30], roll: -.62, eye: [-2.2, .3, 3.9], turn: 0, f: 1.7, at: [0, .6], sky: .5, fill: .4, key: .3, lamp: -.2, exp: 1.0, shade: 0, rest: -2.4 },   // 챗봇에서 AI가 자기 말을 버리는 동안
};
// 글자가 놓이는 쪽의 그늘. shade가 0이면 첫째(글이 왼쪽 아래), 1이면 둘째(글이 왼쪽을 길게 차지하는 로그인), -1이면 없다. angle: 어두운 쪽에서 밝은 쪽으로 가는 각도, at: 그 길의 자리(0~1), dark: 그 자리의 어둡기
// 까만 막을 덮는 것이 아니라 필름에 닿는 빛을 줄인다. 그래서 어두운 쪽에서도 금이 금색으로 남는다(shaders.js의 veil)
export const SHADES = {
  desk: [{ angle: 38, at: [0, .20, .38, .54, .68], dark: [.90, .80, .58, .27, 0] }, { angle: 90, at: [.10, .28, .44, .60, .76], dark: [.93, .80, .53, .20, 0] }],
  phone: [{ angle: 16, at: [0, .22, .38, .52, .64], dark: [.90, .81, .64, .29, 0] }, { angle: 8, at: [.46, .60, .78, .99, 1], dark: [1, .82, .44, .13, .13] }],
};
// 휴대폰(세로로 긴 화면). 시계가 화면을 다 채운다. 밝은 쪽은 오른쪽 위, 글은 왼쪽 아래다. 컴퓨터와 다른 값만 적는다
export const PHONE = { hero: HAND, ask: HAND, out: HAND, lit: HAND, how: { ...HAND, shade: 0 }, gate: HAND, chat: { shade: -1 }, shut: { shade: -1 } };
// 시계의 금속: 블랙 크롬과 18K 금. steel은 강철에, gold는 눈금 띠와 굴림대 테에, outer는 바깥 고리로 갈수록 강철에 섞는 색과 정도다. gloss는 크롬의 광택. luxe는 모서리의 금테, 나사의 금, 굴림대의 금, 검은 면의 깊이
export const METAL = { steel: [.26, .26, .285], gold: [1.38, .94, .62], outer: [.20, .20, .225, .7], gloss: 1.15, luxe: [.9, 1, 0, .85] };
