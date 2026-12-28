// 화면 옮기기. 시계가 있는 화면에서는 entries/move.js가 앞의 글만 갈아 끼우고, 상담 화면에서는 보통의 이동이다.
let way = path => { location.href = path; };
export const go = path => way(path);
export const through = next => { way = next; };
