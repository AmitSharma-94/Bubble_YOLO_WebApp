import { createContext, useContext, useState, type ReactNode } from 'react';

export interface Detection {
  box: number[];
  conf: number;
  class: number;
}

export interface ModelDetails {
  detectionType: string;
  modelType: string;
  modelSize: string;
}

interface AppState {
  uploadedFile: File | null;
  setUploadedFile: (f: File) => void;
  uploadedImage: string | null;
  setUploadedImage: (b64: string | null) => void;
  uploadedVideoUrl: string | null;
  setUploadedVideoUrl: (url: string | null) => void;
  processedImage: string | null;
  setProcessedImage: (b64: string | null) => void;
  processedVideoUrl: string | null;
  setProcessedVideoUrl: (url: string | null) => void;
  detections: Detection[];
  setDetections: (d: Detection[]) => void;
  loading: boolean;
  setLoading: (v: boolean) => void;
  modelType: 'yolov5' | 'yolov7';
  setModelType: (t: 'yolov5' | 'yolov7') => void;
  modelSize: string;
  setModelSize: (s: string) => void;
  detectionType: 'detect' | 'segment';
  setDetectionType: (t: 'detect' | 'segment') => void;
  modelDetails: ModelDetails | null;
  setModelDetails: (d: ModelDetails | null) => void;
  isVideo: boolean;
  setIsVideo: (b: boolean) => void;
  frameCount: number | null;
  setFrameCount: (n: number | null) => void;
  confidence: number;
  setConfidence: (n: number) => void;
  videoStats: {
    trackedCount: number | null;
    confAvg: number | null;
    confMin: number | null;
    confMax: number | null;
    voidFractionAvg: number | null;
    meanVelocityY: number | null;
    videoWidth: number | null;
    videoHeight: number | null;
    histogram?: { binEdges: number[]; counts: number[] };
    tracks?: Array<{ id: number; diameter: number; velocity: number }>;
  } | null;
  setVideoStats: (s: {
    trackedCount: number | null;
    confAvg: number | null;
    confMin: number | null;
    confMax: number | null;
    voidFractionAvg: number | null;
    meanVelocityY: number | null;
    videoWidth: number | null;
    videoHeight: number | null;
    histogram?: { binEdges: number[]; counts: number[] };
    tracks?: Array<{ id: number; diameter: number; velocity: number }>;
  } | null) => void;
  voidFraction: number;
  setVoidFraction: (n: number) => void;
}

const AppContext = createContext<AppState | undefined>(undefined);

export const AppProvider = ({ children }: { children: ReactNode }) => {
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [uploadedImage, setUploadedImage] = useState<string | null>(null);
  const [uploadedVideoUrl, setUploadedVideoUrl] = useState<string | null>(null);
  const [processedImage, setProcessedImage] = useState<string | null>(null);
  const [processedVideoUrl, setProcessedVideoUrl] = useState<string | null>(null);
  const [detections, setDetections] = useState<Detection[]>([]);
  const [loading, setLoading] = useState(false);
  const [modelType, setModelType] = useState<'yolov5' | 'yolov7'>('yolov5');
  const [modelSize, setModelSize] = useState<string>('small');
  const [detectionType, setDetectionType] = useState<'detect' | 'segment'>('detect');
  const [modelDetails, setModelDetails] = useState<ModelDetails | null>(null);
  const [isVideo, setIsVideo] = useState<boolean>(false);
  const [frameCount, setFrameCount] = useState<number | null>(null);
  const [confidence, setConfidence] = useState<number>(50);
  const [videoStats, setVideoStats] = useState<{
    trackedCount: number | null;
    confAvg: number | null;
    confMin: number | null;
    confMax: number | null;
    voidFractionAvg: number | null;
    meanVelocityY: number | null;
    videoWidth: number | null;
    videoHeight: number | null;
    histogram?: { binEdges: number[]; counts: number[] };
    tracks?: Array<{ id: number; diameter: number; velocity: number }>;
  } | null>(null);
  const [voidFraction, setVoidFraction] = useState<number>(0);

  return (
    <AppContext.Provider value={{
      uploadedFile,
      setUploadedFile,
      uploadedImage,
      setUploadedImage,
      uploadedVideoUrl,
      setUploadedVideoUrl,
      processedImage,
      setProcessedImage,
      processedVideoUrl,
      setProcessedVideoUrl,
      detections,
      setDetections,
      loading,
      setLoading,
      modelType,
      setModelType,
      modelSize,
      setModelSize,
      detectionType,
      setDetectionType,
      modelDetails,
      setModelDetails,
      isVideo,
      setIsVideo,
      frameCount,
      setFrameCount,
      confidence,
      setConfidence,
      videoStats,
      setVideoStats,
      voidFraction,
      setVoidFraction
    }}>
      {children}
    </AppContext.Provider>
  );
};

export const useAppContext = () => {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error('useAppContext must be inside AppProvider');
  return ctx;
};