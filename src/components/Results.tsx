import {
  Box, Typography, Paper, Button, Grid,
  Divider, TextField, MenuItem, Select, InputLabel, FormControl
} from '@mui/material';
import { useNavigate } from 'react-router-dom';
import DownloadIcon from '@mui/icons-material/Download';
import AddPhotoAlternateIcon from '@mui/icons-material/AddPhotoAlternate';
import HomeIcon from '@mui/icons-material/Home';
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
import { useState } from 'react';

ChartJS.register(
  CategoryScale,
  LinearScale,
  BarElement,
  Title,
  Tooltip,
  Legend
);

const Results = () => {
  const navigate = useNavigate();
  const { processedImage, detections, modelDetails, voidFraction, uploadedFile } = useAppContext();
  const [imgDimensions, setImgDimensions] = useState<{ width: number, height: number }>({ width: 0, height: 0 });
  const [realWorldWidth, setRealWorldWidth] = useState<string>('');
  const [realWorldHeight, setRealWorldHeight] = useState<string>('');
  // Active values for scaling (values currently displayed in the histogram)
  const [activeRWWidth, setActiveRWWidth] = useState<string>('');
  const [activeRWHeight, setActiveRWHeight] = useState<string>('');
  const [unit, setUnit] = useState<'cm' | 'mm'>('cm'); // Selected unit (for input conversion)
  const [activeUnit, setActiveUnit] = useState<'cm' | 'mm'>('cm'); // Unit currently used in the histogram
  const [conversionFactor, setConversionFactor] = useState<number | null>(null);

  const handleDownload = () => {
    if (!processedImage) return;
    const link = document.createElement('a');
    link.href = processedImage;
    link.download = 'detected-bubbles.png';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const handleImageLoad = (e: React.SyntheticEvent<HTMLImageElement>) => {
    const { naturalWidth, naturalHeight } = e.currentTarget;
    setImgDimensions({ width: naturalWidth, height: naturalHeight });
  };

  const handleUpdateHistogram = () => {
    // Only update when button is clicked
    const widthSrc = activeRWWidth || realWorldWidth;
    const heightSrc = activeRWHeight || realWorldHeight;

    const rwW = parseFloat(widthSrc);
    const rwH = parseFloat(heightSrc);

    if (!isNaN(rwW) && !isNaN(rwH) && rwW > 0 && rwH > 0 && imgDimensions.width > 0 && imgDimensions.height > 0) {
      // Ensure active is set if it was empty (e.g. legacy/initial state edge case)
      if (!activeRWWidth) setActiveRWWidth(widthSrc);
      if (!activeRWHeight) setActiveRWHeight(heightSrc);

      const pxArea = imgDimensions.width * imgDimensions.height;
      const realArea = rwW * rwH;
      setConversionFactor(realArea / pxArea);

      // Capture the current unit as the active unit for the histogram
      setActiveUnit(unit);
    } else {
      setConversionFactor(null);
    }
  };

  // Detection summary
  const numBubbles = detections.length;
  const avgConf = numBubbles
    ? (detections.reduce((a, d) => a + d.conf, 0) / numBubbles) * 100
    : 0;
  const maxConf = numBubbles ? Math.max(...detections.map(d => d.conf)) * 100 : 0;
  const minConf = numBubbles ? Math.min(...detections.map(d => d.conf)) * 100 : 0;

  // Calculate Diameters (Linear)
  const pxDiameters = detections.map(d => {
    const width = d.box[2] - d.box[0];
    const height = d.box[3] - d.box[1];
    const area = width * height;
    // Equivalent Diameter = 2 * sqrt(Area / pi)
    return 2 * Math.sqrt(area / Math.PI);
  });

  // conversionFactor is Area Ratio (RealArea / PxArea).
  // Length Ratio = sqrt(Area Ratio)
  const realDiameters = conversionFactor
    ? pxDiameters.map(d => d * Math.sqrt(conversionFactor))
    : [];

  const generateHistogramData = (data: number[], binCount = 10, isPixel = false) => {
    if (data.length === 0) return { labels: [], datasets: [] };

    const min = Math.min(...data);
    const max = Math.max(...data);
    const range = max - min;
    const step = range / binCount || 1; // Avoid division by zero

    const bins = Array(binCount).fill(0);
    const labels = Array(binCount).fill('').map((_, i) => {
      const start = min + i * step;
      const end = min + (i + 1) * step;
      if (isPixel) {
        return `${Math.round(start)}-${Math.round(end)}`;
      }
      return `${start.toFixed(2)}-${end.toFixed(2)}`;
    });

    data.forEach(value => {
      const binIndex = Math.min(
        Math.floor((value - min) / step),
        binCount - 1
      );
      bins[binIndex]++;
    });

    return {
      labels,
      datasets: [
        {
          label: 'Bubble Count',
          data: bins,
          backgroundColor: 'rgba(53, 162, 235, 0.5)',
          borderColor: 'rgb(53, 162, 235)',
          borderWidth: 1,
        },
      ],
    };
  };

  const pxChartData = generateHistogramData(pxDiameters, 10, true);
  const realChartData = generateHistogramData(realDiameters, 10, false);

  const handleSave = async () => {
    try {
      // Generate histogram data for saving
      const pxHist = generateHistogramData(pxDiameters, 10, true);
      const realHist = conversionFactor ? generateHistogramData(realDiameters, 10, false) : null;

      const histogramData = {
        labels: pxHist.labels,
        pxCounts: pxHist.datasets[0].data,
        realCounts: realHist ? realHist.datasets[0].data : null
      };

      await saveResults({
        type: 'image',
        detections,
        realWorldUnit: conversionFactor ? activeUnit : null,
        conversionFactor,
        imgDimensions,
        modelDetails,
        voidFraction,
        histogramData,
        fileName: uploadedFile?.name
      });
      alert('Results saved successfully!');
    } catch (err) {
      console.error(err);
      alert('Failed to save results.');
    }
  };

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
      x: { title: { display: true, text: `Diameter (${activeUnit})` } },
    },
  };

  const handleUnitChange = (newUnit: 'cm' | 'mm') => {
    if (newUnit === unit) return;

    const multiplier = (unit === 'cm' && newUnit === 'mm') ? 10 :
      (unit === 'mm' && newUnit === 'cm') ? 0.1 : 1;

    // Convert the input field values for user convenience
    if (multiplier !== 1) {
      if (realWorldWidth && !isNaN(parseFloat(realWorldWidth))) {
        const convertedWidth = (parseFloat(realWorldWidth) * multiplier).toString();
        setRealWorldWidth(convertedWidth);
        setActiveRWWidth(convertedWidth);
      }
      if (realWorldHeight && !isNaN(parseFloat(realWorldHeight))) {
        const convertedHeight = (parseFloat(realWorldHeight) * multiplier).toString();
        setRealWorldHeight(convertedHeight);
        setActiveRWHeight(convertedHeight);
      }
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
      {/* Floating bubbles background */}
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
        Detection Results
      </Typography>
      <Grid container spacing={4} sx={{ width: '100%', maxWidth: 1200, zIndex: 1 }}>
        <Grid size={{ xs: 12, md: 8 }}>
          <Paper sx={{
            p: 2, display: 'flex', flexDirection: 'column', alignItems: 'center',
            justifyContent: 'center', height: '100%',
            color: 'white',
            borderRadius: 3,
            boxShadow: 4,
          }}>
            <Box
              component="img"
              src={processedImage!}
              alt="Results"
              onLoad={handleImageLoad}
              sx={{ width: '100%', maxHeight: 600, objectFit: 'contain', borderRadius: 2, mb: 4 }}
            />

            {/* Pixel Histogram Section */}
            <Box sx={{ width: '100%', height: 300, mt: 2, bgcolor: 'white', p: 2, borderRadius: 2 }}>
              {pxDiameters.length > 0 ? (
                <Bar options={pxChartOptions} data={pxChartData} />
              ) : (
                <Typography color="text.secondary" align="center">
                  No size data available
                </Typography>
              )}
            </Box>

            {/* Real-World Histogram Section */}
            {conversionFactor && (
              <Box sx={{ width: '100%', height: 300, mt: 2, bgcolor: 'white', p: 2, borderRadius: 2 }}>
                {realDiameters.length > 0 ? (
                  <Bar options={realChartOptions} data={realChartData} />
                ) : (
                  <Typography color="text.secondary" align="center">
                    No real-world data available
                  </Typography>
                )}
              </Box>
            )}
          </Paper>
        </Grid>
        <Grid size={{ xs: 12, md: 4 }}>
          <Paper sx={{
            p: 3,
            display: 'flex',
            flexDirection: 'column',
            height: '100%',
            borderRadius: 3,
            boxShadow: 4,
          }}>
            <Typography variant="h6" gutterBottom>Detection Details</Typography>
            <Box sx={{ mb: 2 }}>
              <Typography>
                <b>Image Dimensions:</b> {imgDimensions.width} x {imgDimensions.height} px
              </Typography>
              <Typography>
                <b>Number of bubbles:</b> {numBubbles}
              </Typography>
              <Typography>
                <b>Average confidence:</b> {avgConf.toFixed(1)}%
              </Typography>

              <Divider sx={{ my: 2, borderColor: 'rgba(255,255,255,0.3)' }} />
              <Typography>
                <b>Highest confidence:</b> {maxConf.toFixed(1)}%
              </Typography>
              <Typography>
                <b>Lowest confidence:</b> {minConf.toFixed(1)}%
              </Typography>
              <Typography>
                <b>Model:</b>{" "}
                {modelDetails
                  ? `${modelDetails.modelType} (${modelDetails.modelSize}), ${modelDetails.detectionType}`
                  : "N/A"}
              </Typography>
              <Typography>
                <b>Void Fraction:</b> {(voidFraction * 100).toFixed(2)}%
              </Typography>
            </Box>

            <Divider sx={{ my: 2 }} />
            <Typography variant="h6" gutterBottom>Real-World Units</Typography>
            <Box sx={{ display: 'flex', gap: 1, mb: 1 }}>
              <TextField
                label="Width"
                size="small"
                value={realWorldWidth}
                onChange={(e) => {
                  setRealWorldWidth(e.target.value);
                  // Reset active to input when user edits manually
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
            <Button
              variant="contained"
              onClick={handleUpdateHistogram}
              disabled={!realWorldWidth || !realWorldHeight}
              sx={{ mb: 2 }}
            >
              Update Histogram
            </Button>

            <Box sx={{ mt: 'auto', display: 'flex', flexDirection: 'column', gap: 2 }}>
              <Button
                fullWidth
                startIcon={<DownloadIcon />}
                variant="contained"
                onClick={handleDownload}
                sx={{
                  background: 'linear-gradient(135deg, #0c95f0ff, #f709bbff)',
                  color: 'white',
                  fontWeight: 600,
                  '&:hover': {
                    background: 'linear-gradient(135deg, #6BCB77, #4D96FF)',
                  },
                }}
              >
                Download Image
              </Button>
              <Button
                fullWidth
                startIcon={<SaveIcon />}
                variant="contained"
                onClick={handleSave}
                sx={{
                  background: 'linear-gradient(135deg, #0c95f0ff, #f709bbff)',
                  color: 'white',
                  fontWeight: 600,
                  '&:hover': {
                    background: 'linear-gradient(135deg, #6BCB77, #4D96FF)',
                  },
                }}
              >
                Save Results
              </Button>
              <Button
                fullWidth
                startIcon={<AddPhotoAlternateIcon />}
                variant="outlined"
                onClick={() => navigate('/')}
                sx={{
                  background: 'linear-gradient(135deg, #0c95f0ff, #f709bbff)',
                  color: 'white',
                  fontWeight: 600,
                  '&:hover': {
                    background: 'linear-gradient(135deg, #6BCB77, #4D96FF)',
                  },
                }}
              >
                New Detection
              </Button>
              <Button
                fullWidth
                startIcon={<HomeIcon />}
                variant="text"
                onClick={() => navigate('/')}
                sx={{
                  background: 'linear-gradient(135deg, #0c95f0ff, #f709bbff)',
                  color: 'white',
                  fontWeight: 600,
                  '&:hover': {
                    background: 'linear-gradient(135deg, #6BCB77, #4D96FF)',
                  },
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

export default Results;