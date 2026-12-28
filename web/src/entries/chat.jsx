import { hydrateRoot } from 'react-dom/client';
import { Chat } from '../pages/Chat.jsx';

hydrateRoot(document.getElementById('root'), <Chat />);
