import { Box, Card, CardContent, Typography, Grid, IconButton, Container } from '@mui/material';
import { useNavigate } from 'react-router-dom';
import CloudUploadIcon from '@mui/icons-material/CloudUpload';
import CameraAltIcon from '@mui/icons-material/CameraAlt';
import '../App.css';

const HomePage = () => {
  const navigate = useNavigate();

  return (
    <Container
      maxWidth="xl"
      sx={{
        position: 'relative',
        py: 4,
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        flexDirection: 'column',
        minHeight: '100vh',
      }}
      className="homepage-container"
    >
      {/* Floating bubbles background */}
      <Box className="homepage-bubbles" />

      {/* Main content wrapper */}
      <Box
        sx={{
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          maxWidth: '800px',
          width: '100%',
          zIndex: 1,
        }}
      >
        <Typography
          variant="h1"
          align="center"
          gutterBottom
          sx={{
            fontSize: { xs: '2rem', sm: '2.5rem', md: '3rem' },
            fontWeight: 700,
            mb: 2,
            background: 'linear-gradient(45deg, #00539C, #66B2FF)',
            WebkitBackgroundClip: 'text',
            WebkitTextFillColor: 'transparent',
          }}
        >
          Bubble Detection
        </Typography>
        <Typography
          variant="h5"
          align="center"
          color="text.secondary"
          sx={{
            mb: 6,
            fontSize: { xs: '1.1rem', sm: '1.25rem', md: '1.5rem' },
            maxWidth: '700px',
            color: '#555',
          }}
        >
          Choose your input method to begin
        </Typography>

        <Grid
          container
          spacing={4}
          justifyContent="center"
          sx={{ width: '100%' }}
        >
          <Grid size={{ xs: 12, sm: 6, md: 4 }}>
            <Card
              sx={{
                height: '100%',
                cursor: 'pointer',
                transition: 'all 0.3s ease',
                background: 'linear-gradient(135deg, #6BCB77, #4D96FF)',
                color: 'white',
                '&:hover': {
                  transform: 'translateY(-8px)',
                  boxShadow: '0 8px 16px rgba(0, 0, 0, 0.2)',
                },
              }}
              onClick={() => navigate('/upload')}
            >
              <CardContent
                sx={{
                  textAlign: 'center',
                  py: 4,
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  gap: 2,
                }}
              >
                <IconButton
                  size="large"
                  sx={{
                    bgcolor: 'rgba(255, 255, 255, 0.3)',
                    color: 'white',
                    '&:hover': { bgcolor: 'rgba(255, 255, 255, 0.4)' },
                    width: 80,
                    height: 80,
                  }}
                >
                  <CloudUploadIcon fontSize="large" />
                </IconButton>
                <Typography variant="h5" component="h2" gutterBottom>
                  Upload Image/Video
                </Typography>
                <Typography>
                  Upload an image or video from your device
                </Typography>
              </CardContent>
            </Card>
          </Grid>

          <Grid size={{ xs: 12, sm: 6, md: 4 }}>
            <Card
              sx={{
                height: '100%',
                cursor: 'pointer',
                transition: 'all 0.3s ease',
                background: 'linear-gradient(135deg, #0c95f0ff, #f709bbff)',
                color: 'white',
                '&:hover': {
                  transform: 'translateY(-8px)',
                  boxShadow: '0 8px 16px rgba(0, 0, 0, 0.2)',
                },
              }}
              onClick={() => navigate('/camera')}
            >
              <CardContent
                sx={{
                  textAlign: 'center',
                  py: 4,
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  gap: 2,
                }}
              >
                <IconButton
                  size="large"
                  sx={{
                    bgcolor: 'rgba(255, 255, 255, 0.3)',
                    color: 'white',
                    '&:hover': { bgcolor: 'rgba(255, 255, 255, 0.4)' },
                    width: 80,
                    height: 80,
                  }}
                >
                  <CameraAltIcon fontSize="large" />
                </IconButton>
                <Typography variant="h5" component="h2" gutterBottom>
                  Use Camera
                </Typography>
                <Typography>
                  Capture an image using your camera
                </Typography>
              </CardContent>
            </Card>
          </Grid>
        </Grid>
      </Box>
    </Container>
  );
};

export default HomePage;
