import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Dialog, DialogTitle, DialogContent, DialogActions,
  Button, Box, Typography, Paper
} from '@mui/material';
import CloudUploadIcon from '@mui/icons-material/CloudUpload';
import { useAppContext } from '../context/AppContext';

const ImageUpload = () => {
  const navigate = useNavigate();
  const { setUploadedImage, setUploadedFile, setUploadedVideoUrl, setIsVideo } = useAppContext();
  const [open, setOpen] = useState(true);
  const [dragActive, setDragActive] = useState(false);

  const handleClose = () => {
    setOpen(false);
    navigate('/');
  };

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(e.type !== 'dragleave');
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
  };

  const handleFile = (file: File) => {
    setUploadedFile(file);
    if (file.type.startsWith('video/')) {
      const url = URL.createObjectURL(file);
      setUploadedVideoUrl(url);
      setUploadedImage(null);
      setIsVideo(true);
      setOpen(false);
      navigate('/model-select');
      return;
    }
    if (file.type.startsWith('image/')) {
      const reader = new FileReader();
      reader.onload = e => {
        if (e.target?.result) {
          setUploadedImage(e.target.result as string);
          setUploadedVideoUrl(null);
          setIsVideo(false);
          setOpen(false);
          navigate('/model-select');
        }
      };
      reader.readAsDataURL(file);
    }
  };

  const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files?.[0]) handleFile(e.target.files[0]);
  };

  return (
    <Dialog open={open} onClose={handleClose} maxWidth="sm" fullWidth
      PaperProps={{ sx: { borderRadius: 2, minHeight: '50vh' } }}>
      <DialogTitle>
        <Typography align="center" variant="h5">Upload Image/Video</Typography>
        <Typography align="center" color="text.secondary">
          Drag and drop or click to upload an image or video
        </Typography>
      </DialogTitle>
      <DialogContent>
        <Box sx={{
          height: '300px',
          display: 'flex', alignItems: 'center', justifyContent: 'center'
        }}>
          <Paper component="label"
            onDragEnter={handleDrag}
            onDragLeave={handleDrag}
            onDragOver={handleDrag}
            onDrop={handleDrop}
            sx={{
              width: '100%', height: '100%',
              display: 'flex', flexDirection: 'column',
              alignItems: 'center', justifyContent: 'center',
              border: '2px dashed',
              borderColor: dragActive ? 'primary.main' : 'grey.300',
              bgcolor: dragActive ? 'action.hover' : 'background.paper',
              cursor: 'pointer', transition: 'all 0.2s'
            }}>
            <input type="file" accept="image/*,video/*" onChange={handleFileInput} hidden />
            <CloudUploadIcon sx={{ fontSize: 64, color: 'primary.main', mb: 2 }} />
            <Typography variant="h6">Drag &amp; drop your image or video</Typography>
            <Typography variant="body2" color="text.secondary">
              or click to browse
            </Typography>
          </Paper>
        </Box>
      </DialogContent>
      <DialogActions sx={{ p: 3 }}>
        <Button onClick={handleClose} color="inherit">Cancel</Button>
      </DialogActions>
    </Dialog>
  );
};

export default ImageUpload;
