import { hydrateRoot } from 'react-dom/client';
import { Profile } from '../pages/Profile.jsx';

export function start(root) {
  const screen = hydrateRoot(root, <Profile />);
  return () => screen.unmount();
}
