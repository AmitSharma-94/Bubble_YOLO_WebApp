export async function runInference(
  file: File,
  detectionType: string,
  modelType: string,
  modelSize: string,
  confidence: number,
  opts?: { signal?: AbortSignal; cancelToken?: string }
): Promise<{
  image: string;
  detections: { box: number[]; conf: number; class: number }[];
  voidFraction?: number;
  modelDetails: {
    detectionType: string;
    modelType: string;
    modelSize: string;
  };
}> {
  const form = new FormData();
  form.append('file', file);
  form.append('detectionType', detectionType);
  form.append('modelType', modelType);
  form.append('modelSize', modelSize);
  form.append('conf', String(confidence));
  if (opts?.cancelToken) form.append('cancelToken', opts.cancelToken);

  const res = await fetch(`${import.meta.env.VITE_API_URL}/inference`, {
    method: 'POST',
    body: form,
    signal: opts?.signal,
  });

  if (!res.ok) {
    const err = await res.text();
    throw new Error(`Inference failed: ${err}`);
  }
  return res.json();
}

export async function runVideoInference(
  file: File,
  detectionType: string,
  modelType: string,
  modelSize: string,
  confidence: number,
  opts?: { signal?: AbortSignal; cancelToken?: string; startTime?: number; endTime?: number }
): Promise<{
  url: string;
  frameCount: number;
  stats?: {
    trackedCount: number;
    confAvg: number;
    confMin: number;
    confMax: number;
    voidFractionAvg: number | null;
    meanVelocityY: number | null;
    videoWidth: number | null;
    videoHeight: number | null;
    histogram?: { binEdges: number[]; counts: number[] };
    tracks?: Array<{ id: number; diameter: number; velocity: number }>;
  }
}> {
  const form = new FormData();
  form.append('file', file);
  form.append('detectionType', detectionType);
  form.append('modelType', modelType);
  form.append('modelSize', modelSize);
  form.append('conf', String(confidence));
  if (opts?.cancelToken) form.append('cancelToken', opts.cancelToken);
  if (opts?.startTime !== undefined) form.append('startTime', String(opts.startTime));
  if (opts?.endTime !== undefined) form.append('endTime', String(opts.endTime));

  const res = await fetch(`${import.meta.env.VITE_API_URL}/inference/video`, {
    method: 'POST',
    body: form,
    signal: opts?.signal,
  });
  if (!res.ok) {
    const err = await res.text();
    throw new Error(`Video inference failed: ${err}`);
  }
  const frameCount = Number(res.headers.get('x-total-frames') || 0);
  const trackedCount = Number(res.headers.get('x-tracked-count') || NaN);
  const confAvg = Number(res.headers.get('x-conf-avg') || NaN);
  const confMin = Number(res.headers.get('x-conf-min') || NaN);
  const confMax = Number(res.headers.get('x-conf-max') || NaN);
  const voidFractionAvg = Number(res.headers.get('x-void-fraction-avg') || NaN);
  const meanVelocityY = Number(res.headers.get('x-mean-velocity-y') || NaN);
  const videoWidth = Number(res.headers.get('x-video-width') || NaN);
  const videoHeight = Number(res.headers.get('x-video-height') || NaN);
  const histStr = res.headers.get('x-histogram-data');
  console.log('[inference.ts] x-histogram-data header:', histStr);

  // Handle both raw JSON (legacy) and Base64 (new) for robustness? 
  // Actually, just try/catch or assume Base64 if it looks like it? 
  // Let's assume Base64 since we control backend.
  let histogram;
  if (histStr) {
    try {
      histogram = JSON.parse(atob(histStr));
      console.log('[inference.ts] Histogram parsed (Base64):', histogram);
    } catch (e) {
      // Fallback to raw parse if atob fails (e.g. if backend wasn't updated)
      try {
        histogram = JSON.parse(histStr);
        console.log('[inference.ts] Histogram parsed (raw JSON):', histogram);
      } catch (e2) {
        console.error('[inference.ts] Failed to parse histogram:', e2);
      }
    }
  } else {
    console.log('[inference.ts] No x-histogram-data header found');
  }
  const trackStr = res.headers.get('x-track-data');
  const tracks = trackStr ? JSON.parse(trackStr) : undefined;

  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const hasStats = !Number.isNaN(trackedCount) && !Number.isNaN(confAvg) && !Number.isNaN(confMin) && !Number.isNaN(confMax);

  const statsObject = hasStats ? {
    trackedCount,
    confAvg,
    confMin,
    confMax,
    voidFractionAvg: !Number.isNaN(voidFractionAvg) ? voidFractionAvg : null,
    meanVelocityY: !Number.isNaN(meanVelocityY) ? meanVelocityY : null,
    videoWidth: !Number.isNaN(videoWidth) ? videoWidth : null,
    videoHeight: !Number.isNaN(videoHeight) ? videoHeight : null,
    histogram,
    tracks
  } : undefined;

  console.log('[inference.ts] Stats object being returned:', statsObject);
  console.log('[inference.ts] Histogram in stats:', statsObject?.histogram);

  return {
    url,
    frameCount,
    stats: statsObject
  };
}

export async function cancelVideoInference(cancelToken: string): Promise<void> {
  const form = new FormData();
  form.append('token', cancelToken);
  await fetch(`${import.meta.env.VITE_API_URL}/inference/video/cancel`, {
    method: 'POST',
    body: form,
  }).catch(() => { });
}

export async function saveResults(data: any): Promise<{ status: string, path: string }> {
  const res = await fetch(`${import.meta.env.VITE_API_URL}/save_results`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(data),
  });
  if (!res.ok) {
    const err = await res.text();
    throw new Error(`Save failed: ${err}`);
  }
  return res.json();
}