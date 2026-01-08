import { ThemeProvider, CssBaseline, Box, Container } from '@mui/material';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import rwthTheme from './theme';              
import HomePage from './components/HomePage';
import ImageUpload from './components/ImageUpload';
import CameraCapture from './components/CameraCapture';
import ModelSelector from './components/ModelSelector';
import Results from './components/Results';
import VideoResult from './components/VideoResult';
import { AppProvider } from './context/AppContext';
import Background from './components/Background';
import Footer from './components/Footer';
import Navbar from './components/Navbar';     

function App() {
  return (
    <ThemeProvider theme={rwthTheme}>
      <CssBaseline />
      <AppProvider>
        <Router>
          <Navbar />                          {/* add fixed top navbar */}
          <Background />
          <Box
            sx={{
              display: 'flex',
              flexDirection: 'column',
              minHeight: '100vh',
              position: 'relative',
              zIndex: 1,
            }}
          >
            <Container maxWidth="lg" sx={{ py: 4, flex: 1 }}>
              <Routes>
                <Route path="/" element={<HomePage />} />
                <Route path="/upload" element={<ImageUpload />} />
                <Route path="/camera" element={<CameraCapture />} />
                <Route path="/model-select" element={<ModelSelector />} />
                <Route path="/results" element={<Results />} />
                <Route path="/video-results" element={<VideoResult />} />
              </Routes>
            </Container>
            <Footer />
          </Box>
        </Router>
      </AppProvider>
    </ThemeProvider>
  );
}
export default App;