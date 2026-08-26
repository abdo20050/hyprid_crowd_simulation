import { createTheme } from '@mui/material/styles';

export const PEDFLOW = {
  bg: '#1a1a1a',
  panel: '#2a2a2a',
  border: '#3a3a3a',
  borderHover: '#4a4a4a',
  text: '#f5f5f5',
  textMuted: '#999',
  green: '#22c55e',
  greenHover: '#16a34a',
  red: '#ef4444',
  yellow: '#f59e0b',
  magenta: '#ec4899',
  purple: '#a855f7',
  cyan: '#3b82f6',
};

const theme = createTheme({
  palette: {
    mode: 'dark',
    primary: {
      main: '#f5f5f5',
    },
    secondary: {
      main: '#3b3b3b',
    },
    background: {
      default: '#1a1a1a',
      paper: '#2a2a2a',
    },
  },
  typography: {
    fontFamily:
      '"Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", "Helvetica Neue", Arial, sans-serif',
    fontSize: 13,
  },
  shape: {
    borderRadius: 6,
  },
});

export default theme;
