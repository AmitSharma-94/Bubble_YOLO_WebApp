import { AppBar, Toolbar, Box, Typography } from '@mui/material';
import { Link } from 'react-router-dom';
import iobLogo from '../assets/iob-logo.jpeg'; 

const Navbar = () => (
  <AppBar position="fixed" color="primary" elevation={1}>
    <Toolbar sx={{ px: 2 }}>
      <Box component="img" src={iobLogo} alt="IOB" sx={{ height: 40, mr: 5 }} />
      <Typography
        variant="h6"
        component={Link}
        to="/"
        sx={{ color: 'inherit', textDecoration: 'none' }}
      >
        Bubble Detection Using YOLO Architecture
      </Typography>
    </Toolbar>
  </AppBar>
);

export default Navbar;