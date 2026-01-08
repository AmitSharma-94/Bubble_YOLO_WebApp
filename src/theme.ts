import { createTheme } from '@mui/material/styles';

const rwthTheme = createTheme({
  palette: {
    primary: {
      main: '#00539C',      // RWTH deep blue
    },
    secondary: {
      main: '#FFFFFF',      // White accent
    },
    background: {
      default: '#F5F7FA',   // Very light gray / off-white
      paper: '#FFFFFF',     // Pure white cards
    },
    text: {
      primary: '#0A0A0A',   // Almost black
      secondary: '#555555', // Dark gray
    },
  },
  typography: {
    fontFamily: '"Roboto","Helvetica","Arial",sans-serif',
    h1: { fontWeight: 700 },
    h5: { fontWeight: 500 },
  },
  components: {
    MuiAppBar: {
      styleOverrides: {
        root: {
          backgroundColor: '#00539C',
        }
      }
    }
  }
});

export default rwthTheme;