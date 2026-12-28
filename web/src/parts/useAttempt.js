import { useState } from 'react';
import { told } from './server.js';

/** 하는 일이 잘 안되면 까닭을 화면에 남긴다. [까닭, 감싸는 함수]를 준다. */
export function useAttempt() {
  const [problem, setProblem] = useState('');
  const attempt = work => async (...args) => {
    setProblem('');
    try { await work(...args); } catch (error) { setProblem(told(error)); }
  };
  return [problem, attempt];
}
