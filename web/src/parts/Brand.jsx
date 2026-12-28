/** 왼쪽 위의 로고와 이름. 이름은 다른 글과 같은 글꼴의 글자다. S의 색과 크기는 작성자가 정했다(docs/decisions.md 4-24). */
export const Brand = ({ href = '/' }) => {
  const inside = <><img src="/static/mark.svg" width="16.95" height="25" alt="" />핀세이프</>;
  return href ? <a className="brand" href={href}>{inside}</a> : <span className="brand">{inside}</span>;
};
