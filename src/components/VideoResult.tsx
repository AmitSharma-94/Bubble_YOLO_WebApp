import { Box, Typography, Paper, Button, Grid, Divider, TextField, FormControl, InputLabel, Select, MenuItem } from '@mui/material';
import DownloadIcon from '@mui/icons-material/Download';
import HomeIcon from '@mui/icons-material/Home';
import { useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useAppContext } from '../context/AppContext';
import '../App.css';
import { saveResults } from '../api/inference';
import SaveIcon from '@mui/icons-material/Save';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  BarElement,
  Title,
  Tooltip,
  Legend,
} from 'chart.js';
import { Bar } from 'react-chartjs-2';

ChartJS.register(
  CategoryScale,
  LinearScale,
  BarElement,
  Title,
  Tooltip,
  Legend
);

const VideoResult = () => {
  const navigate = useNavigate();
  const { processedVideoUrl, frameCount, modelDetails, videoStats, uploadedFile } = useAppContext();
  const [realWorldWidth, setRealWorldWidth] = useState<string>('');
  const [realWorldHeight, setRealWorldHeight] = useState<string>('');
  // Active values used for internal calculations and scaling
  const [activeRWWidth, setActiveRWWidth] = useState<string>('');
  const [activeRWHeight, setActiveRWHeight] = useState<string>('');
  const [unit, setUnit] = useState<'cm' | 'mm'>('cm');

  const videoUrl = useMemo(() => processedVideoUrl || '', [processedVideoUrl]);

  useEffect(() => {
    return () => {
      // Cleanup video URL object when component unmounts
    };
  }, [videoUrl]);

  const handleDownload = () => {
    if (!videoUrl) return;
    const link = document.createElement('a');
    link.href = videoUrl;
    link.download = 'annotated-video.mp4';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const realVelocityY = useMemo(() => {
    if (!videoStats?.meanVelocityY || !videoStats?.videoHeight || !activeRWHeight) return null;
    const rwH = parseFloat(activeRWHeight);
    if (isNaN(rwH) || rwH <= 0) return null;
    const pxH = videoStats.videoHeight;
    const factor = rwH / pxH;
    return videoStats.meanVelocityY * factor;
  }, [videoStats, activeRWHeight]);

  // Histogram Logic
  const hasHistogram = useMemo(() => {
    return !!videoStats?.histogram &&
      videoStats.histogram.binEdges &&
      videoStats.histogram.binEdges.length > 1;
  }, [videoStats]);

  const histogramData = useMemo(() => {
    if (!videoStats?.histogram || videoStats.histogram.binEdges.length < 2) return { px: null, real: null };
    const { binEdges, counts } = videoStats.histogram;

    // Pixel Data
    const pxLabels = binEdges.slice(0, -1).map((e, i) => {
      const start = Math.round(e);
      const end = Math.round(binEdges[i + 1]);
      return `${start}-${end}`;
    });

    const pxData = {
      labels: pxLabels,
      datasets: [{
        label: 'Bubble Count',
        data: counts,
        backgroundColor: 'rgba(53, 162, 235, 0.5)',
        borderColor: 'rgb(53, 162, 235)',
        borderWidth: 1,
      }]
    };

    // Real World Data
    let realData = null;
    if (activeRWWidth && videoStats.videoWidth && videoStats.videoWidth > 0) {
      const rwW = parseFloat(activeRWWidth);
      if (!isNaN(rwW) && rwW > 0) {
        const factor = rwW / videoStats.videoWidth;
        const realLabels = binEdges.slice(0, -1).map((e, i) => {
          const start = e * factor;
          const end = binEdges[i + 1] * factor;
          return `${start.toFixed(2)}-${end.toFixed(2)}`;
        });

        realData = {
          labels: realLabels,
          datasets: [{
            label: `Bubble Count`,
            data: counts,
            backgroundColor: 'rgba(75, 192, 192, 0.5)',
            borderColor: 'rgb(75, 192, 192)',
            borderWidth: 1,
          }]
        };
      }
    }
    return { px: pxData, real: realData };
  }, [videoStats, activeRWWidth]);

  const pxChartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: { position: 'top' as const },
      title: { display: true, text: 'Bubble Size Distribution (Diameter - Pixels)' },
    },
    scales: {
      y: { beginAtZero: true, title: { display: true, text: 'Count' } },
      x: { title: { display: true, text: 'Diameter (pixels)' } },
    },
  };

  const realChartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: { position: 'top' as const },
      title: { display: true, text: 'Bubble Size Distribution (Diameter - Real-World)' },
    },
    scales: {
      y: { beginAtZero: true, title: { display: true, text: 'Count' } },
      x: { title: { display: true, text: `Diameter (${unit})` } },
    },
  };

  const handleSave = async () => {
    try {
      // Calculate real velocity if not already available in memo
      let rwVelocity = null;
      if (videoStats?.meanVelocityY && videoStats?.videoHeight && activeRWHeight) {
        const rwH = parseFloat(activeRWHeight);
        if (!isNaN(rwH) && rwH > 0) {
          const pxH = videoStats.videoHeight;
          const factor = rwH / pxH;
          rwVelocity = videoStats.meanVelocityY * factor;
        }
      }

      await saveResults({
        type: 'video',
        videoStats,
        modelDetails,
        imgDimensions: { width: videoStats?.videoWidth, height: videoStats?.videoHeight },
        realWorldUnit: unit,
        conversionFactor: (activeRWWidth && videoStats?.videoWidth)
          ? (parseFloat(activeRWWidth) / videoStats.videoWidth)
          : null,
        realWorldVelocity: rwVelocity,
        fileName: uploadedFile?.name,
        histogramData: histogramData.real ? {
          labels: histogramData.px.labels,
          pxCounts: histogramData.px.datasets[0].data,
          realCounts: histogramData.real.datasets[0].data
        } : (histogramData.px ? {
          labels: histogramData.px.labels,
          pxCounts: histogramData.px.datasets[0].data,
          realCounts: null
        } : null)
      });
      alert('Results saved successfully!');
    } catch (err) {
      console.error(err);
      alert('Failed to save results.');
    }
  };

  const handleUnitChange = (newUnit: 'cm' | 'mm') => {
    if (newUnit === unit) return;
    const multiplier = (unit === 'cm' && newUnit === 'mm') ? 10 :
      (unit === 'mm' && newUnit === 'cm') ? 0.1 : 1;
    if (multiplier !== 1) {
      if (activeRWWidth && !isNaN(parseFloat(activeRWWidth))) setActiveRWWidth((parseFloat(activeRWWidth) * multiplier).toString());
      if (activeRWHeight && !isNaN(parseFloat(activeRWHeight))) setActiveRWHeight((parseFloat(activeRWHeight) * multiplier).toString());
    }
    setUnit(newUnit);
  };

  return (
    <Box
      sx={{
        py: 4,
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        minHeight: '100vh',
        position: 'relative',
        zIndex: 0,
      }}
      className="homepage-container"
    >
      <Box className="homepage-bubbles" />

      <Typography
        variant="h4"
        align="center"
        gutterBottom
        sx={{
          fontSize: { xs: '2rem', sm: '2.5rem', md: '3rem' },
          fontWeight: 700,
          mb: 2,
          background: 'linear-gradient(45deg, #00539C, #66B2FF)',
          WebkitBackgroundClip: 'text',
          WebkitTextFillColor: 'transparent',
          zIndex: 1,
        }}
      >
        Video Results
      </Typography>

      <Grid container spacing={4} sx={{ width: '100%', maxWidth: 1200, zIndex: 1 }}>
        <Grid size={{ xs: 12, md: 8 }}>
          <Paper sx={{ p: 2, display: 'flex', alignItems: 'center', justifyContent: 'center', borderRadius: 3, boxShadow: 4 }}>
            {videoUrl ? (
              <video src={videoUrl} controls style={{ width: '100%', maxHeight: 600, borderRadius: 8 }} />
            ) : (
              <Typography color="text.secondary">No video available</Typography>
            )}
          </Paper>
        </Grid>
        <Grid size={{ xs: 12, md: 4 }}>
          <Paper sx={{ p: 3, display: 'flex', flexDirection: 'column', height: '100%', borderRadius: 3, boxShadow: 4 }}>
            <Typography variant="h6" gutterBottom>Video Details</Typography>
            <Typography sx={{ mb: 1 }}><b>Total frames:</b> {frameCount ?? '—'}</Typography>
            <Typography sx={{ mb: 1 }}><b>Tracked bubbles:</b> {videoStats?.trackedCount ?? '—'}</Typography>
            <Typography sx={{ mb: 1 }}>
              <b>Dimensions:</b> {videoStats?.videoWidth ? `${videoStats.videoWidth} x ${videoStats.videoHeight} px` : '—'}
            </Typography>
            <Typography sx={{ mb: 3 }}>
              <b>Model:</b>{' '}
              {modelDetails ? `${modelDetails.modelType} (${modelDetails.modelSize}), ${modelDetails.detectionType}` : 'N/A'}
            </Typography>
            <Divider sx={{ my: 2, borderColor: 'rgba(255,255,255,0.3)' }} />
            <Typography><b>Confidence avg:</b> {videoStats?.confAvg != null ? (videoStats.confAvg * 100).toFixed(1) + '%' : '—'}</Typography>
            <Typography><b>Confidence min:</b> {videoStats?.confMin != null ? (videoStats.confMin * 100).toFixed(1) + '%' : '—'}</Typography>
            <Typography><b>Void Fraction (avg):</b> {videoStats?.voidFractionAvg != null ? (videoStats.voidFractionAvg * 100).toFixed(2) + '%' : '—'}</Typography>
            <Typography><b>Mean Velocity Y:</b> {videoStats?.meanVelocityY != null ? videoStats.meanVelocityY.toFixed(2) + ' px/s' : '—'}</Typography>

            <Divider sx={{ my: 2 }} />
            <Typography variant="h6" gutterBottom>Real-World Velocity</Typography>
            <Box sx={{ display: 'flex', gap: 1, mb: 1 }}>
              <TextField
                label="Width"
                size="small"
                value={realWorldWidth}
                onChange={(e) => {
                  setRealWorldWidth(e.target.value);
                  setActiveRWWidth(e.target.value);
                }}
                type="number"
                fullWidth
              />
              <TextField
                label="Height"
                size="small"
                value={realWorldHeight}
                onChange={(e) => {
                  setRealWorldHeight(e.target.value);
                  setActiveRWHeight(e.target.value);
                }}
                type="number"
                fullWidth
              />
            </Box>
            <FormControl fullWidth size="small" sx={{ mb: 2 }}>
              <InputLabel>Unit</InputLabel>
              <Select
                value={unit}
                label="Unit"
                onChange={(e) => handleUnitChange(e.target.value as 'cm' | 'mm')}
              >
                <MenuItem value="cm">Centimeters (cm)</MenuItem>
                <MenuItem value="mm">Millimeters (mm)</MenuItem>
              </Select>
            </FormControl>

            {realVelocityY !== null && (
              <Typography variant="h6" color="primary" align="center" sx={{ mb: 2 }}>
                {realVelocityY.toFixed(2)} {unit}/s
              </Typography>
            )}

            <Box sx={{ mt: 'auto', display: 'flex', flexDirection: 'column', gap: 2 }}>
              <Button startIcon={<DownloadIcon />} variant="contained" onClick={handleDownload}
                sx={{
                  background: 'linear-gradient(135deg, #0c95f0ff, #f709bbff)',
                  color: 'white', fontWeight: 600,
                  '&:hover': { background: 'linear-gradient(135deg, #6BCB77, #4D96FF)' },
                }}
              >
                Download Video
              </Button>
              <Button startIcon={<SaveIcon />} variant="contained" onClick={handleSave}
                sx={{
                  background: 'linear-gradient(135deg, #0c95f0ff, #f709bbff)',
                  color: 'white', fontWeight: 600,
                  '&:hover': { background: 'linear-gradient(135deg, #6BCB77, #4D96FF)' },
                }}
              >
                Save Results
              </Button>
              <Button startIcon={<HomeIcon />} variant="text" onClick={() => navigate('/')}
                sx={{
                  background: 'linear-gradient(135deg, #0c95f0ff, #f709bbff)',
                  color: 'white', fontWeight: 600,
                  '&:hover': { background: 'linear-gradient(135deg, #6BCB77, #4D96FF)' },
                }}
              >
                Back to Home
              </Button>
            </Box>
          </Paper>

          {/* Histogram Section */}
          {hasHistogram && histogramData.px && (
            <Paper sx={{ p: 2, mt: 4, borderRadius: 3, boxShadow: 4 }}>
              <Box sx={{ width: '100%', height: 300, bgcolor: 'white', p: 2, borderRadius: 2 }}>
                <Bar options={pxChartOptions} data={histogramData.px} />
              </Box>
              {histogramData.real && (
                <Box sx={{ width: '100%', height: 300, mt: 2, bgcolor: 'white', p: 2, borderRadius: 2 }}>
                  <Bar options={realChartOptions} data={histogramData.real} />
                </Box>
              )}
            </Paper>
          )}

          {/* DEBUG SECTION - TO BE REMOVED */}
          <Paper sx={{ p: 2, mt: 2, bgcolor: '#f0f0f0' }}>
            <Typography variant="h6" color="error">DEBUG INFO</Typography>
            <Typography variant="body2" component="pre" sx={{ overflowX: 'auto' }}>
              {JSON.stringify({
                hasHistogram,
                videoStatsHistogram: videoStats?.histogram,
                binEdgesLen: videoStats?.histogram?.binEdges?.length,
                videoWidth: videoStats?.videoWidth,
                histogramDataPx: histogramData?.px ? 'Present' : 'Null'
              }, null, 2)}
            </Typography>
          </Paper>

        </Grid>
      </Grid>
    </Box>
  );
};

export default VideoResult;
