// 수록 펀드 찾기의 규칙. 화면은 Funds.jsx가 그린다.
const flat = words => words.toLowerCase().replace(/\s/g, ''), split = words => words.normalize('NFC').toLowerCase().split(/[\s,]+/).filter(Boolean);
const order = new Intl.Collator('ko').compare;

/** 낱말이 모두 운용사나 펀드 이름에 있는 펀드를 운용사별로 묶는다. 펀드가 많은 운용사가 먼저다. */
export function find(funds, words) {
  const wanted = split(words), groups = new Map();
  for (const fund of funds) {
    const company = fund.company || '운용사 정보 없음', all = `${flat(company)}\n${flat(fund.name)}`;
    if (!wanted.every(word => all.includes(word))) continue;
    if (!groups.has(company)) groups.set(company, []);
    groups.get(company).push(fund);
  }
  return [...groups].map(([company, found]) => ({ company, funds: found.sort((a, b) => order(a.name, b.name)) })).sort((a, b) => b.funds.length - a.funds.length || order(a.company, b.company));
}

/** 찾은 말이 있는 자리에서 글을 나눈다: [조각, 찾은 말인지]. find처럼 띄어쓰기는 달라도 된다. */
export function cut(text, words) {
  const wanted = split(words).sort((a, b) => b.length - a.length).map(word => [...word].map(c => c.replace(/[.*+?^${}()|[\]\\]/, '\\$&')).join('\\s*'));
  if (!wanted.length) return [[text, false]];
  return text.split(new RegExp(`(${wanted.join('|')})`, 'gi')).map((part, i) => [part, i % 2 === 1]).filter(([part]) => part);
}
