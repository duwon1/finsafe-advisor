/** 왼쪽 위의 로고. S와 이름이 한 그림이다. 색과 비율은 작성자가 정했다(docs/decisions.md 4-24). */
export const Brand = ({ href = '/' }) => {
  const logo = <img src="/static/brand.svg" width="132.22" height="31" alt="핀세이프" />;
  return href ? <a className="brand" href={href}>{logo}</a> : <span className="brand">{logo}</span>;
};
