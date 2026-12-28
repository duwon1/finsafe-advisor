// 설문의 상태. given[n]은 n번째 문항에서 고른 보기의 번호들이고, chosen은 지금 문항에서 고르고 있는 것이다.
export const start = { view: null, questions: [], at: 0, given: [], chosen: [], fixing: false, result: null };

const ask = (s, at) => ({ ...s, view: 'question', at, chosen: s.given[at] ?? [] });
const review = s => ({ ...s, view: 'review', fixing: false });
function answer(s, chosen) {
  const given = [...s.given];
  given[s.at] = chosen;
  const next = { ...s, given };
  return s.fixing || s.at === s.questions.length - 1 ? review(next) : ask(next, s.at + 1);
}

export function survey(s, act) {
  switch (act.type) {
    case 'open': return ask({ ...start, questions: act.questions }, 0);
    case 'pick':
      if (!s.questions[s.at].many) return answer(s, [act.i]);
      return { ...s, chosen: s.chosen.includes(act.i) ? s.chosen.filter(i => i !== act.i) : [...s.chosen, act.i] };
    case 'next': return answer(s, [...s.chosen].sort((a, b) => a - b));
    case 'before': return s.fixing ? review(s) : ask(s, s.at - 1);
    case 'fix': return ask({ ...s, fixing: true }, act.n);
    case 'result': return { ...s, view: 'result', result: act.result };
    case 'again': return ask({ ...s, given: [], result: null }, 0);
  }
}
