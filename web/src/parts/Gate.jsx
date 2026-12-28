import { Brand } from './Brand.jsx';

/** 로그인, 투자성향, 설문, 개인정보가 함께 쓰는 틀. 위에 이름, 아래에 내용. */
export function Gate({ children, home = true }) {
  return (
    <div className="gate">
      <header><Brand href={home ? '/' : null} /></header>
      {children}
    </div>
  );
}

export const Problem = ({ children }) => <p className="problem" role="alert" hidden={!children}>{children}</p>;
