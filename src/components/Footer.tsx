import { Box, Typography, Link } from '@mui/material';
import GitHubIcon from '@mui/icons-material/GitHub';
import LinkedInIcon from '@mui/icons-material/LinkedIn';

const Footer = () => {
  return (
    <Box
      component="footer"
      sx={{
        py: 3,
        px: 2,
        mt: 'auto',
        backgroundColor: (theme) =>
          theme.palette.mode === 'light'
            ? theme.palette.grey[200]
            : theme.palette.grey[800],
      }}
    >
      <Box
        sx={{
          maxWidth: 1200,
          mx: 'auto',
          textAlign: 'center',
        }}
      >
        <Typography variant="body2" color="text.secondary" gutterBottom>
          Based on{' '}
          <Link
            href="https://git.rwth-aachen.de/sharma1/yolov5_bubble"
            target="_blank"
            rel="noopener noreferrer"
            sx={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 0.5,
              color: 'primary.main',
              '&:hover': {
                color: 'primary.dark',
              },
            }}
          >
            <GitHubIcon fontSize="small" />
            YOLOv5_Bubble
          </Link>
        </Typography>
        <Typography variant="body2" color="text.secondary">
          Developed by Amit Sharma
        </Typography>
        {/* Social links */}
        <Box sx={{ mt: 2, display: 'flex', justifyContent: 'center', gap: 2 }}>
          <Link
            href="https://www.researchgate.net/profile/Amit-Sharma-299"
            target="_blank"
            rel="noopener noreferrer"
            color="text.secondary"
            sx={{
              '&:hover': { color: 'primary.main' }
            }}
          >
            <GitHubIcon />
          </Link>
          <Link
            href="https://www.linkedin.com/in/amit-sharma-533001a8/?originalSubdomain=de"
            target="_blank"
            rel="noopener noreferrer"
            color="text.secondary"
            sx={{
              '&:hover': { color: 'primary.main' }
            }}
          >
            <LinkedInIcon />
          </Link>
        </Box>
      </Box>
    </Box>
  );
};

export default Footer;