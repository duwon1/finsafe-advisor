// 화면 조각을 만드는 도구. 글은 언제나 글자로만 넣는다.
export const el = (tag, cls, ...kids) => { const e = document.createElement(tag); if (cls) e.className = cls; e.append(...kids.filter(k => k !== null && k !== undefined)); return e; };
export const still = () => matchMedia('(prefers-reduced-motion:reduce)').matches;
