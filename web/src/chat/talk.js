// 상담 화면의 상태와 규칙. 무엇을 누를 수 있는지는 적어 두지 않고 marks가 대화를 보고 계산한다.
export const start = { ready: false, me: null, chat_id: null, messages: [], suggestions: [], choosable: [], talks: null, notices: [], busy: false, live: null, past: null };

export const mine = m => m.role === '고객';
export const customer = (text, more) => ({ role: '고객', text, cards: [], options: [], sources: [], summary: null, ...more });
const shown = s => s.past?.messages ?? s.messages;

let count = 0;
export function talk(s, act) {
  switch (act.type) {
    case 'loaded': {   // 서버의 대화를 통째로 받았다. 답을 만드는 중이었으면 기다리던 말도 보여 준다. talks: false면 목록만 받지 못했다
      const { type, pending, talks, me, ...view } = act;
      return { ...s, ...view, ready: true, me: me ?? s.me, talks: view.busy ? s.talks : talks ?? false, notices: [], past: null, messages: view.busy && pending ? [...view.messages, customer(pending)] : view.messages, live: view.busy ? { words: '답변 준비 중' } : null };
    }
    case 'asked':      // 고객이 말했다. 답이 올 때까지 잠근다
      return { ...s, busy: true, messages: [...s.messages, customer(act.words, { fresh: true })], notices: s.notices.filter(n => !n.problem), live: { words: act.doing, fresh: true } };
    case 'answered':
      return { ...s, busy: false, live: null, messages: [...s.messages, ...act.messages], suggestions: act.suggestions, choosable: act.choosable };
    case 'unsaid':     // 답하지 못했다. 서버의 대화를 다시 볼 때까지는 잠근 채로 둔다
      return { ...s, live: null, messages: s.messages.slice(0, -1) };
    case 'free': return { ...s, busy: false };
    case 'past': return { ...s, past: act.talk, notices: [] };
    case 'deleted': return { ...s, talks: s.talks && s.talks.filter(t => t.chat_id !== act.chat_id) };
    case 'notice':     // after: 몇 번째 말 뒤에 놓을지
      return { ...s, notices: [...s.notices, { id: ++count, words: act.words, problem: !!act.problem, after: shown(s).length }] };
  }
}

/** 말마다: 고를 수 있는 상품(canPick), 고른 상품(chosen), 보기를 누를 수 있는지(canAnswer), 고른 보기(answered). */
export function marks(s) {
  const messages = shown(s), open = !s.busy && !s.past, offered = messages.findLastIndex(m => m.cards.length);
  const chosen = {};   // 상담을 정리하면 바로 앞에 권한 상품 가운데 하나를 고른 것이다
  messages.forEach((m, i) => { if (m.summary) chosen[messages.slice(0, i).findLastIndex(b => b.cards.length)] = m.summary.product_id; });
  return messages.map((m, i) => {
    const next = messages[i + 1];
    return {
      canPick: open && i === offered ? s.choosable : [],
      chosen: chosen[i] ?? null,
      canAnswer: open && !!m.options.length && !next,
      answered: m.options.length && next && mine(next) ? next.text : null,
    };
  });
}

/** 고객이 말하기 전인지. 인사말을 다르게 보여 준다. */
export const isFirst = s => s.ready && !s.past && !s.live && !s.messages.some(mine);
