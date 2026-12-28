import { hydrateRoot } from 'react-dom/client';
import { Login } from '../pages/Login.jsx';

export function start(root) {
  const screen = hydrateRoot(root, <Login />);
  return () => screen.unmount();
}
