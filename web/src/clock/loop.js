// 한 바퀴(T초)의 시간표. 모든 것이 시계만의 함수라서, T초 뒤에는 처음과 똑같은 그림이 된다.
// 고리는 벽마다 정해진 빠르기로 쉬지 않고 돈다. 벽의 무늬는 45도(STEP)마다 되풀이되므로 한 바퀴에 온 칸만큼 돌면 제자리다.
// 빛은 등 하나다. 해처럼 왼쪽에서 들어와 한 방향으로, 늘 같은 빠르기로 시계 위를 한 번 지나간다. 가운데쯤에서 천천히 넓게 열려 시계 전체를 밝히고, 다시 천천히 닫히며 오른쪽으로 나간다. 선 하나가 남고, 등이 다시 왼쪽에서 들어온다
import { STEP } from './rings.js';
export const T = 24;
const LEAD = 9.5;   // 페이지를 연 지 몇 초 만에 tau 0(다 켜진 가운데)이 오는가. 열면 선 하나와 막 들어오는 등이 있고, 7초쯤 시계 전체가 켜진다
export const REST = LEAD;   // 움직임을 줄인 화면에서 멈춰 보여 줄 때
export const soft = x => x <= 0 ? 0 : x >= 1 ? 1 : x * x * x * (x * (6 * x - 15) + 10);
const ease = x => x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x), ramp = (t, a, b) => soft((t - a) / (b - a));
// 앞에서부터 벽마다 한 바퀴에 도는 칸(45도). 이웃한 벽은 서로 반대로 돈다. tau 0에 모든 틈이 한 줄로 선다
export const STEPS = [2, -2, 1, -2, 3, -1];
export const angles = time => STEPS.map(n => n * STEP * (time - LEAD) / T);

export function light(time, pace = .08) {
  const t = (((time - LEAD + T / 2) % T) + T) % T - T / 2;   // tau: -12초에서 12초까지. 0이 다 켜진 가운데다
  const at = -.03 - pace * t;   // 등의 방위각. pace: 지나가는 빠르기
  const open = ramp(t, -7.2, -2.6) * (1 - ramp(t, 4.8, 9.4)), here = (ease((t + 12) / 6) * (1 - ease((t - 7.2) / 4.8))) ** 1.3, sink = Math.max(0, 1 - open) ** 1.5;   // open: 넓은 빛이 열린 정도. here: 등이 떠 있는 정도. sink: 넓은 빛이 열리면 선은 면에 자리를 내준다
  const rest = Math.max(ramp(t, 7.5, 11.5), 1 - ramp(t, -11, -7));   // 끝까지 남는 선 하나
  return { open, lamp: [at, .8 * here * sink, .75 * here * sink, .74 * here * (1 - .8 * open)], rest: [.16 - .035 * (t > 0 ? t - 12 : t + 12), rest] };
}
