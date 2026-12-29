// 화면 옮기기. 시계가 있는 화면에서는 entries/move.js가 앞의 글만 갈아 끼우고, 상담 화면에서는 보통의 이동이다.
let way = path => { location.href = path; };
export const go = path => way(path);
/** 앞 화면으로. 새 탭이나 주소로 바로 열어 앞 화면이 없으면(at은 entries/move.js가 적는다) path로 간다. */
export const back = path => history.state?.at ? history.back() : go(path);
export const through = next => { way = next; };
