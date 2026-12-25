// 무대의 모든 움직임은 이 시계로만 시간을 얻는다. 찍을 때 느리게 돌리거나(__slow) 한 장씩 넘길(__t) 수 있어야 그림과 영상이 컴퓨터 속도와 상관없이 똑같이 나온다.
const P0 = performance.now() / 1000;
export const now = () => window.__t ?? (window.__slow ? P0 + (performance.now() / 1000 - P0) * window.__slow : performance.now() / 1000);
