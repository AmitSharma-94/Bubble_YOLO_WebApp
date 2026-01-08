import ReactDOM from 'react-dom/client';
import App from './App';
import { ThemeProvider, CssBaseline } from '@mui/material';
import rwthTheme from './theme';
import './index.css';

ReactDOM.createRoot(document.getElementById('root')!).render(
  <ThemeProvider theme={rwthTheme}>
    <CssBaseline />
    <App />
  </ThemeProvider>
);