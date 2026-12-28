import { hydrateRoot } from 'react-dom/client';
import { Survey } from '../pages/Survey.jsx';

export function start(root) {
  const screen = hydrateRoot(root, <Survey />);
  return () => screen.unmount();
}
