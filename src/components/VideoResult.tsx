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

  // Real-World Velocity state (independent section)
  const [velocityWidth, setVelocityWidth] = useState<string>('');
  const [velocityHeight, setVelocityHeight] = useState<string>('');
  const [velocityUnit, setVelocityUnit] = useState<'cm' | 'mm'>('cm');

  // Real-World Histogram state (independent section)
  const [histWidth, setHistWidth] = useState<string>('');
  const [histHeight, setHistHeight] = useState<string>('');
  const [histUnit, setHistUnit] = useState<'cm' | 'mm'>('cm');
  const [activeHistUnit, setActiveHistUnit] = useState<'cm' | 'mm'>('cm');
  const [conversionFactor, setConversionFactor] = useState<number | null>(null);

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

  // Calculate real-world velocity (updates live as user types)
  const realVelocityY = useMemo(() => {
    if (!videoStats?.meanVelocityY || !videoStats?.videoHeight || !velocityHeight) return null;
    const rwH = parseFloat(velocityHeight);
    if (isNaN(rwH) || rwH <= 0) return null;
    const pxH = videoStats.videoHeight;
    const factor = rwH / pxH;
    return videoStats.meanVelocityY * factor;
  }, [videoStats, velocityHeight]);

  // Histogram Logic
  const hasHistogram = useMemo(() => {
    const result = !!videoStats?.histogram &&
      videoStats.histogram.binEdges &&
      videoStats.histogram.binEdges.length > 1;

    console.log('[VideoResult] Histogram Check:', {
      videoStats: videoStats,
      hasHistogram: result,
      histogramObject: videoStats?.histogram,
      binEdgesLength: videoStats?.histogram?.binEdges?.length
    });

    return result;
  }, [videoStats]);

  const histogramData = useMemo(() => {
    console.log('[VideoResult] Computing histogramData...');

    if (!videoStats?.histogram || videoStats.histogram.binEdges.length < 2) {
      console.log('[VideoResult] No histogram data - returning null');
      return { px: null, real: null };
    }

    const { binEdges, counts } = videoStats.histogram;
    console.log('[VideoResult] Histogram raw data:', { binEdges, counts });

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

    console.log('[VideoResult] Pixel histogram data:', pxData);

    // Real World Data - only generate when conversionFactor is set
    let realData = null;
    if (conversionFactor && conversionFactor > 0) {
      const realLabels = binEdges.slice(0, -1).map((e, i) => {
        const start = e * conversionFactor;
        const end = binEdges[i + 1] * conversionFactor;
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

      console.log('[VideoResult] Real-world histogram data:', realData);
    } else {
      console.log('[VideoResult] No conversionFactor, skipping real-world histogram');
    }

    return { px: pxData, real: realData };
  }, [videoStats, conversionFactor]);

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
      x: { title: { display: true, text: `Diameter (${activeHistUnit})` } },
    },
  };

  const handleSave = async () => {
    try {
      // Calculate real velocity using velocity state
      let rwVelocity = null;
      if (videoStats?.meanVelocityY && videoStats?.videoHeight && velocityHeight) {
        const rwH = parseFloat(velocityHeight);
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
        realWorldUnit: conversionFactor ? activeHistUnit : null,
        conversionFactor: conversionFactor,
        realWorldVelocity: rwVelocity,
        fileName: uploadedFile?.name,
        histogramData: histogramData.real ? {
          labels: histogramData.px!.labels,
          pxCounts: histogramData.px!.datasets[0].data,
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

  const handleUpdateHistogram = () => {
    const rwW = parseFloat(histWidth);
    const rwH = parseFloat(histHeight);

    if (!isNaN(rwW) && !isNaN(rwH) && rwW > 0 && rwH > 0 && videoStats?.videoWidth && videoStats?.videoHeight) {
      const factor = rwW / videoStats.videoWidth;
      setConversionFactor(factor);
      setActiveHistUnit(histUnit);
    } else {
      setConversionFactor(null);
    }
  };

  const handleHistUnitChange = (newUnit: 'cm' | 'mm') => {
    if (newUnit === histUnit) return;
    const multiplier = (histUnit === 'cm' && newUnit === 'mm') ? 10 : (histUnit === 'mm' && newUnit === 'cm') ? 0.1 : 1;
    if (multiplier !== 1) {
      if (histWidth && !isNaN(parseFloat(histWidth))) {
        setHistWidth((parseFloat(histWidth) * multiplier).toString());
      }
      if (histHeight && !isNaN(parseFloat(histHeight))) {
        setHistHeight((parseFloat(histHeight) * multiplier).toString());
      }
    }
    setHistUnit(newUnit);
  };

  const handleVelocityUnitChange = (newUnit: 'cm' | 'mm') => {
    if (newUnit === velocityUnit) return;
    const multiplier = (velocityUnit === 'cm' && newUnit === 'mm') ? 10 : (velocityUnit === 'mm' && newUnit === 'cm') ? 0.1 : 1;
    if (multiplier !== 1) {
      if (velocityWidth && !isNaN(parseFloat(velocityWidth))) {
        setVelocityWidth((parseFloat(velocityWidth) * multiplier).toString());
      }
      if (velocityHeight && !isNaN(parseFloat(velocityHeight))) {
        setVelocityHeight((parseFloat(velocityHeight) * multiplier).toString());
      }
    }
    setVelocityUnit(newUnit);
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
          <Paper sx={{ p: 2, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', borderRadius: 3, boxShadow: 4 }}>
            {videoUrl ? (
              <video src={videoUrl} controls style={{ width: '100%', maxHeight: 600, borderRadius: 8 }} />
            ) : (
              <Typography color="text.secondary">No video available</Typography>
            )}

            {/* Pixel Histogram Section - Always visible if data exists */}
            {hasHistogram && histogramData.px && (
              <Box sx={{ width: '100%', height: 300, mt: 2, bgcolor: 'white', p: 2, borderRadius: 2 }}>
                <Bar options={pxChartOptions} data={histogramData.px} />
              </Box>
            )}

            {/* Real-World Histogram Section - Only visible after Update Histogram is clicked */}
            {conversionFactor && histogramData.real && (
              <Box sx={{ width: '100%', height: 300, mt: 2, bgcolor: 'white', p: 2, borderRadius: 2 }}>
                <Bar options={realChartOptions} data={histogramData.real} />
              </Box>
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

            {/* SECTION 1: Real-World Velocity */}
            <Divider sx={{ my: 2 }} />
            <Typography variant="h6" gutterBottom>Real-World Velocity</Typography>
            <Box sx={{ display: 'flex', gap: 1, mb: 1 }}>
              <TextField
                label="Width"
                size="small"
                value={velocityWidth}
                onChange={(e) => setVelocityWidth(e.target.value)}
                type="number"
                fullWidth
              />
              <TextField
                label="Height"
                size="small"
                value={velocityHeight}
                onChange={(e) => setVelocityHeight(e.target.value)}
                type="number"
                fullWidth
              />
            </Box>
            <FormControl fullWidth size="small" sx={{ mb: 2 }}>
              <InputLabel>Unit</InputLabel>
              <Select
                value={velocityUnit}
                label="Unit"
                onChange={(e) => handleVelocityUnitChange(e.target.value as 'cm' | 'mm')}
              >
                <MenuItem value="cm">Centimeters (cm)</MenuItem>
                <MenuItem value="mm">Millimeters (mm)</MenuItem>
              </Select>
            </FormControl>

            {realVelocityY !== null && (
              <Typography variant="h6" color="primary" align="center" sx={{ mb: 2 }}>
                {realVelocityY.toFixed(2)} {velocityUnit}/s
              </Typography>
            )}

            {/* SECTION 2: Real-World Units for Histogram */}
            <Divider sx={{ my: 2 }} />
            <Typography variant="h6" gutterBottom>Real-World Units (Histogram)</Typography>
            <Box sx={{ display: 'flex', gap: 1, mb: 1 }}>
              <TextField
                label="Width"
                size="small"
                value={histWidth}
                onChange={(e) => setHistWidth(e.target.value)}
                type="number"
                fullWidth
              />
              <TextField
                label="Height"
                size="small"
                value={histHeight}
                onChange={(e) => setHistHeight(e.target.value)}
                type="number"
                fullWidth
              />
            </Box>
            <FormControl fullWidth size="small" sx={{ mb: 2 }}>
              <InputLabel>Unit</InputLabel>
              <Select
                value={histUnit}
                label="Unit"
                onChange={(e) => handleHistUnitChange(e.target.value as 'cm' | 'mm')}
              >
                <MenuItem value="cm">Centimeters (cm)</MenuItem>
                <MenuItem value="mm">Millimeters (mm)</MenuItem>
              </Select>
            </FormControl>
            <Button
              variant="contained"
              onClick={handleUpdateHistogram}
              disabled={!histWidth || !histHeight}
              sx={{ mb: 2 }}
            >
              Update Histogram
            </Button>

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
        </Grid>
      </Grid>
    </Box>
  );
};

export default VideoResult;
