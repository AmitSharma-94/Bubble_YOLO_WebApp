import { useMemo, useRef, useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Dialog, DialogTitle, DialogContent, DialogActions,
  Button, Box, Typography, Paper,
  ToggleButtonGroup, ToggleButton, LinearProgress, Slider, Tooltip
} from '@mui/material';
import Grid from '@mui/material/Grid';
import AutoAwesomeIcon from '@mui/icons-material/AutoAwesome';
import CropSquareIcon from '@mui/icons-material/CropSquare';
import InfoOutlinedIcon from '@mui/icons-material/InfoOutlined';
import { useAppContext } from '../context/AppContext';
import { runInference, runVideoInference, cancelVideoInference } from '../api/inference';

const ModelSelector = () => {
  const navigate = useNavigate();
  const {
    uploadedFile,
    uploadedImage,
    setProcessedImage,
    uploadedVideoUrl,
    setProcessedVideoUrl,
    isVideo,
    setFrameCount,
    setDetections,
    setModelDetails,
    loading,
    setLoading,
    modelType, setModelType,
    modelSize, setModelSize,
    detectionType, setDetectionType,
    confidence, setConfidence,
    setVideoStats,
    setVoidFraction,
  } = useAppContext();
  const [open] = useState(true);
  const abortRef = useRef<AbortController | null>(null);
  const cancelToken = useMemo(() => Math.random().toString(36).slice(2), []);

  // Video trimming state
  const videoRef = useRef<HTMLVideoElement>(null);
  const [videoDuration, setVideoDuration] = useState<number>(0);
  const [startTime, setStartTime] = useState<number>(0);
  const [endTime, setEndTime] = useState<number>(0);

  useEffect(() => {
    return () => {
      // Abort on unmount
      cancelVideoInference(cancelToken).catch(() => { });
      abortRef.current?.abort();
    };
  }, [cancelToken]);

  const sizeOptions = modelType === 'yolov5'
    ? [
      { value: 'small', label: 'Small (S)' },
      { value: 'medium', label: 'Medium (M)' },
      { value: 'extra-large', label: 'Extra Large (XL)' },
    ]
    : [
      { value: 'standard', label: 'Standard' },
      { value: 'extra-large', label: 'Extra Large (XL)' },
    ];

  const handleModelTypeChange = (_: any, newType: 'yolov5' | 'yolov7') => {
    if (newType) {
      setModelType(newType);
      setModelSize(sizeOptions[0].value); // reset size
    }
  };

  const handleProcess = () => {
    if (!uploadedFile) return;
    setLoading(true);
    // abort any previous in-flight
    abortRef.current?.abort();
    abortRef.current = new AbortController();
    const signal = abortRef.current.signal;
    if (isVideo) {
      runVideoInference(
        uploadedFile,
        detectionType,
        modelType,
        modelSize,
        confidence,
        { signal, cancelToken, startTime, endTime }
      )
        .then(({ url, frameCount, stats }) => {
          setProcessedVideoUrl(url);
          setFrameCount(frameCount || null);
          setModelDetails({ detectionType, modelType, modelSize });
          if (stats) {
            console.log('[ModelSelector] Setting video stats with histogram:', stats.histogram);
            setVideoStats({
              trackedCount: stats.trackedCount,
              confAvg: stats.confAvg,
              confMin: stats.confMin,
              confMax: stats.confMax,
              voidFractionAvg: stats.voidFractionAvg ?? null,
              meanVelocityY: stats.meanVelocityY ?? null,
              videoWidth: stats.videoWidth ?? null,
              videoHeight: stats.videoHeight ?? null,
              histogram: stats.histogram,
              tracks: stats.tracks,
            });
          } else {
            setVideoStats(null);
          }
          navigate('/video-results');
        })
        .catch(err => {
          console.error(err);
        })
        .finally(() => setLoading(false));
    } else {
      runInference(uploadedFile, detectionType, modelType, modelSize, confidence, { signal, cancelToken })
        .then(({ image, detections, voidFraction, modelDetails }) => {
          setProcessedImage(image);
          setDetections(detections);
          setVoidFraction(voidFraction || 0);
          setModelDetails(modelDetails);
          navigate('/results');
        })
        .catch(err => {
          console.error(err);
        })
        .finally(() => setLoading(false));
    }
  };

  const handleCancel = async () => {
    if (isVideo && loading) {
      // Request backend to stop, keep fetch alive to get partial video
      try { await cancelVideoInference(cancelToken); } catch { }
      return; // stay on dialog until response arrives, then success handler will navigate
    }
    // No in-flight video inference: abort any pending and go home
    abortRef.current?.abort();
    navigate('/');
  };

  return (
    <Dialog open={open} fullWidth maxWidth="lg" onClose={handleCancel}
      PaperProps={{ sx: { borderRadius: 2, minHeight: '70vh' } }}>
      {loading && <LinearProgress />}
      <DialogTitle>
        <Typography align="center" variant="h5">Select Model Configuration</Typography>
        <Typography align="center" color="text.secondary">
          Configure your detection settings
        </Typography>
      </DialogTitle>
      <DialogContent>
        <Grid container spacing={3} alignItems="stretch" sx={{ mt: 1 }}>
          {/* Configuration Panel */}
          <Grid size={{ xs: 12, md: 6 }}>
            <Paper sx={{ p: 3, height: '100%', display: 'flex', flexDirection: 'column' }}>
              <Typography variant="h6">Detection Type</Typography>
              <ToggleButtonGroup
                value={detectionType}
                exclusive
                fullWidth
                onChange={(_, v) => v && setDetectionType(v)}
                sx={{ mb: 3 }}
              >
                <ToggleButton value="detect" sx={{ flex: 1 }}>
                  <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                    <CropSquareIcon /> Detection
                  </Box>
                </ToggleButton>
                <ToggleButton value="segment" sx={{ flex: 1 }}>
                  <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                    <AutoAwesomeIcon /> Segmentation
                  </Box>
                </ToggleButton>
              </ToggleButtonGroup>

              <Typography variant="h6">YOLO Version</Typography>
              <ToggleButtonGroup
                value={modelType}
                exclusive
                fullWidth
                onChange={handleModelTypeChange}
                sx={{ mb: 3 }}
              >
                <ToggleButton value="yolov5" sx={{ flex: 1 }}>YOLOv5</ToggleButton>
                <ToggleButton value="yolov7" sx={{ flex: 1 }}>YOLOv7</ToggleButton>
              </ToggleButtonGroup>

              <Typography variant="h6">Model Size</Typography>
              <ToggleButtonGroup
                value={modelSize}
                exclusive
                fullWidth
                onChange={(_, v) => v && setModelSize(v)}
                sx={{ mb: 1 }}
              >
                {sizeOptions.map(opt => (
                  <ToggleButton key={opt.value} value={opt.value} sx={{ flex: 1 }}>
                    {opt.label}
                  </ToggleButton>
                ))}
              </ToggleButtonGroup>

              <Box sx={{ mt: 2, display: 'flex', alignItems: 'center', gap: 1 }}>
                <Typography variant="h6">Minimum confidence (%)</Typography>
                <Tooltip title="It helps filter out low-probability detections by allowing users to set a threshold, and while high confidence suggests a higher likelihood of accuracy, it doesn't guarantee it." arrow>
                  <InfoOutlinedIcon fontSize="small" color="action" sx={{ cursor: 'help' }} />
                </Tooltip>
              </Box>
              <Slider
                min={0}
                max={100}
                step={1}
                value={confidence}
                onChange={(_, v) => setConfidence(v as number)}
                valueLabelDisplay="auto"
                sx={{ mb: 3 }}
              />
            </Paper>
          </Grid>

          {/* Preview Panel */}
          <Grid size={{ xs: 12, md: 6 }}>
            <Paper sx={{
              p: 3,
              height: '100%',
              bgcolor: 'grey.100',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'flex-start',
            }}>
              <Typography variant="h6" gutterBottom>{isVideo ? 'Video Preview & Trim Selection' : 'Image Preview'}</Typography>
              {isVideo ? (
                uploadedVideoUrl ? (
                  <Box sx={{ width: '100%', display: 'flex', flexDirection: 'column', gap: 2 }}>
                    {/* Video Player */}
                    <video
                      ref={videoRef}
                      src={uploadedVideoUrl}
                      controls
                      style={{ width: '100%', maxHeight: 300, borderRadius: 8, boxShadow: '0 2px 8px rgba(0,0,0,0.2)' }}
                      onLoadedMetadata={() => {
                        if (videoRef.current) {
                          const duration = videoRef.current.duration;
                          setVideoDuration(duration);
                          setStartTime(0);
                          setEndTime(duration);
                        }
                      }}
                    />

                    {/* Trim Selection UI */}
                    {videoDuration > 0 && (
                      <Box sx={{ width: '100%', px: 1 }}>
                        <Typography variant="body2" sx={{ mb: 1, fontWeight: 600 }}>
                          Select Video Range to Process
                        </Typography>

                        {/* Timeline visualization */}
                        <Box sx={{ position: 'relative', height: 60, bgcolor: 'grey.300', borderRadius: 1, mb: 2 }}>
                          {/* Selected range highlight */}
                          <Box sx={{
                            position: 'absolute',
                            left: `${(startTime / videoDuration) * 100}%`,
                            width: `${((endTime - startTime) / videoDuration) * 100}%`,
                            height: '100%',
                            bgcolor: 'primary.light',
                            opacity: 0.4,
                            borderRadius: 1,
                          }} />

                          {/* Start marker */}
                          <Box sx={{
                            position: 'absolute',
                            left: `${(startTime / videoDuration) * 100}%`,
                            top: 0,
                            bottom: 0,
                            width: 3,
                            bgcolor: 'primary.main',
                            cursor: 'ew-resize',
                            '&::before': {
                              content: '""',
                              position: 'absolute',
                              top: '50%',
                              left: '50%',
                              transform: 'translate(-50%, -50%)',
                              width: 12,
                              height: 30,
                              bgcolor: 'primary.main',
                              borderRadius: 1,
                            }
                          }} />

                          {/* End marker */}
                          <Box sx={{
                            position: 'absolute',
                            left: `${(endTime / videoDuration) * 100}%`,
                            top: 0,
                            bottom: 0,
                            width: 3,
                            bgcolor: 'primary.main',
                            cursor: 'ew-resize',
                            '&::before': {
                              content: '""',
                              position: 'absolute',
                              top: '50%',
                              left: '50%',
                              transform: 'translate(-50%, -50%)',
                              width: 12,
                              height: 30,
                              bgcolor: 'primary.main',
                              borderRadius: 1,
                            }
                          }} />
                        </Box>

                        {/* Range sliders */}
                        <Box sx={{ mb: 1 }}>
                          <Typography variant="caption" gutterBottom>
                            Start Time: {startTime.toFixed(2)}s
                          </Typography>
                          <Slider
                            value={startTime}
                            min={0}
                            max={videoDuration}
                            step={0.1}
                            onChange={(_, value) => {
                              const newStart = value as number;
                              if (newStart < endTime - 0.1) {
                                setStartTime(newStart);
                                if (videoRef.current) videoRef.current.currentTime = newStart;
                              }
                            }}
                            valueLabelDisplay="auto"
                            valueLabelFormat={(value) => `${value.toFixed(1)}s`}
                          />
                        </Box>

                        <Box>
                          <Typography variant="caption" gutterBottom>
                            End Time: {endTime.toFixed(2)}s
                          </Typography>
                          <Slider
                            value={endTime}
                            min={0}
                            max={videoDuration}
                            step={0.1}
                            onChange={(_, value) => {
                              const newEnd = value as number;
                              if (newEnd > startTime + 0.1) {
                                setEndTime(newEnd);
                                if (videoRef.current) videoRef.current.currentTime = newEnd;
                              }
                            }}
                            valueLabelDisplay="auto"
                            valueLabelFormat={(value) => `${value.toFixed(1)}s`}
                          />
                        </Box>

                        {/* Duration display */}
                        <Typography variant="body2" sx={{ mt: 1, textAlign: 'center', fontWeight: 600, color: 'primary.main' }}>
                          Selected Duration: {(endTime - startTime).toFixed(2)}s
                        </Typography>
                      </Box>
                    )}
                  </Box>
                ) : (
                  <Typography color="text.secondary" align="center">No video selected</Typography>
                )
              ) : (
                uploadedImage ? (
                  <Box sx={{
                    width: '100%',
                    height: 'calc(100% - 32px)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                  }}>
                    <Box
                      component="img"
                      src={uploadedImage}
                      alt="Uploaded"
                      sx={{
                        maxWidth: '100%',
                        maxHeight: '100%',
                        objectFit: 'contain',
                        borderRadius: 1,
                        boxShadow: 2,
                      }}
                    />
                  </Box>
                ) : (
                  <Typography color="text.secondary" align="center">No image selected</Typography>
                )
              )}
            </Paper>
          </Grid>
        </Grid>
      </DialogContent>
      <DialogActions sx={{ p: 3 }}>
        <Button onClick={handleCancel} color="inherit">Cancel</Button>
        <Button onClick={handleProcess} variant="contained" disabled={loading}>
          Process
        </Button>
      </DialogActions>
    </Dialog>
  );
};

export default ModelSelector;
