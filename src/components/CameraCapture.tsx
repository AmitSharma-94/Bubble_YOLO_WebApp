import { useState, useRef, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Dialog, DialogTitle, DialogContent, DialogActions,
  Button, Box, Typography, IconButton
} from '@mui/material';
import CameraAltIcon from '@mui/icons-material/CameraAlt';
import FlipCameraIosIcon from '@mui/icons-material/FlipCameraIos';
import { useAppContext } from '../context/AppContext';

const CameraCapture = () => {
  const navigate = useNavigate();
  const { setUploadedImage, setUploadedFile } = useAppContext();
  const [open, setOpen] = useState(true);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [facingMode, setFacingMode] = useState<'user' | 'environment'>('environment');
  const videoRef = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    if (open) startCamera();
    return stopCamera;
  }, [open, facingMode]);

  const startCamera = async () => {
    try {
      const mediaStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode }
      });
      setStream(mediaStream);
      if (videoRef.current) videoRef.current.srcObject = mediaStream;
    } catch (err) {
      console.error('Camera error', err);
    }
  };

  const stopCamera = () => {
    stream?.getTracks().forEach(t => t.stop());
    setStream(null);
  };

  const handleCapture = () => {
    const video = videoRef.current;
    if (!video) return;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d')!.drawImage(video, 0, 0);
    canvas.toBlob(blob => {
      if (!blob) return;
      const file = new File([blob], 'capture.png', { type: 'image/png' });
      const reader = new FileReader();
      reader.onload = e => {
        if (e.target?.result) {
          setUploadedImage(e.target.result as string);
          setUploadedFile(file);
          stopCamera();
          setOpen(false);
          navigate('/model-select');
        }
      };
      reader.readAsDataURL(blob);
    }, 'image/png');
  };

  const toggleCamera = () =>
    setFacingMode(prev => (prev === 'user' ? 'environment' : 'user'));

  const handleClose = () => {
    stopCamera();
    setOpen(false);
    navigate('/');
  };

  return (
    <Dialog open={open} onClose={handleClose} maxWidth="md" fullWidth
      PaperProps={{ sx: { borderRadius: 2, minHeight: '70vh' } }}>
      <DialogTitle>
        <Typography align="center" variant="h5">Camera Capture</Typography>
        <Typography align="center" color="text.secondary">Take a photo</Typography>
      </DialogTitle>
      <DialogContent>
        <Box sx={{
          position: 'relative',
          width: '100%', height: '400px',
          bgcolor: 'black', borderRadius: 2, overflow: 'hidden'
        }}>
          <video
            ref={videoRef}
            autoPlay
            playsInline
            style={{ width: '100%', height: '100%', objectFit: 'cover' }}
          />
          <Box sx={{
            position: 'absolute', bottom: 16,
            width: '100%', display: 'flex',
            justifyContent: 'center', gap: 2
          }}>
            <IconButton
              onClick={toggleCamera}
              sx={{ bgcolor: 'rgba(255,255,255,0.2)', '&:hover': { bgcolor: 'rgba(255,255,255,0.3)' } }}
            >
              <FlipCameraIosIcon sx={{ color: 'white' }} />
            </IconButton>
            <IconButton
              onClick={handleCapture}
              sx={{ bgcolor: 'rgba(255,255,255,0.2)', '&:hover': { bgcolor: 'rgba(255,255,255,0.3)' } }}
            >
              <CameraAltIcon sx={{ color: 'white', fontSize: 32 }} />
            </IconButton>
          </Box>
        </Box>
      </DialogContent>
      <DialogActions sx={{ p: 3 }}>
        <Button onClick={handleClose} color="inherit">Cancel</Button>
      </DialogActions>
    </Dialog>
  );
};

export default CameraCapture;
