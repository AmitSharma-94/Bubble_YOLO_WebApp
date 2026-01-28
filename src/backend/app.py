from fastapi import FastAPI, File, UploadFile, HTTPException, Form, BackgroundTasks  # type: ignore
from fastapi.middleware.cors import CORSMiddleware  # type: ignore
from fastapi.responses import StreamingResponse, FileResponse  # type: ignore
import io
import base64
from PIL import Image
import tempfile
import os
import shutil
import subprocess
import uuid
import sys
from pathlib import Path
import yaml
import torch  # type: ignore
from pydantic import BaseModel
from typing import List, Optional
import csv
from datetime import datetime

# Import both YOLOv7 inference functions
from yolov7.segment.infer_yolov7seg import infer_yolov7seg
from yolov7.segment.infer_yolov7det import infer_yolov7detect
from yolov5.segment.infer_yolov5seg import infer_yolov5seg
from yolov5.segment.infer_yolov5det import infer_yolov5det
from yolov5.segment.infer_yolov5det_video import infer_yolov5det_video
from yolov5.segment.infer_yolov5seg_video import infer_yolov5seg_video
from yolov7.segment.infer_yolov7det_video import infer_yolov7det_video
from yolov7.segment.infer_yolov7seg_video import infer_yolov7seg_video

# Cancellation via filesystem flag (multi-process safe) + in-memory set (fast path)
CANCEL_TOKENS = set()
def _cancel_file_path(token: str) -> str:
    return os.path.join(tempfile.gettempdir(), f"video_cancel_{token}.flag")

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # restrict in production
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["x-total-frames", "x-tracked-count", "x-conf-avg", "x-conf-min", "x-conf-max", "x-void-fraction-avg", "x-mean-velocity-y", "x-video-width", "x-video-height", "content-type", "content-length", "x-histogram-data", "x-track-data"],
)

# Resolve repository root (two levels up from this file: repo/src/backend/app.py)
REPO_ROOT = Path(__file__).resolve().parents[2]

# Load weights root from YAML at repo root, fallback to backend weights folder
try:
    with open(REPO_ROOT / 'weights.yaml', 'r', encoding='utf-8') as _wf:
        _wd = yaml.safe_load(_wf) or {}
        _weights_root_cfg = _wd.get('weights_root', 'src/backend/weights')
except Exception:
    _weights_root_cfg = 'src/backend/weights'

_wr_path = Path(_weights_root_cfg)
if not _wr_path.is_absolute():
    _wr_path = (REPO_ROOT / _wr_path).resolve()
WEIGHTS_ROOT = str(_wr_path)

# Select inference device: prefer CUDA if available
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# log DEVICE
print(f"Device: {DEVICE}")

@app.get("/")
async def root():
    return {"status": "ok", "message": "Inference server is running"}

@app.post("/inference")
async def inference(file: UploadFile = File(...),
    detectionType: str = Form(...),
    modelType: str = Form(...),
    modelSize: str = Form(...),
    conf: float = Form(50.0)):
    try:
        img_bytes = await file.read()
        img_pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = os.path.join(tmpdir, "input.jpg")
        img_pil.save(input_path)

        # Set your weights and data yaml paths here
        weights_path = ""
        data_path = ""
        # normalize confidence from 0-100 input to 0.0-1.0 for YOLO
        ct = max(0.0, min(1.0, float(conf) / 100.0))
        
        void_fraction = 0.0
        detections = []
        pil_img = None

        if modelType == "yolov7":
            print("Running YOLOv7 inference")
            data_path = "./yolov7/test/data.yaml"
            if modelSize == "standard":
                	weights_path = str(Path(WEIGHTS_ROOT) / 'yolov7' / 'yolov7seg_from_pretrained_L' / 'weights' / 'best.pt')
            else:
                	weights_path = str(Path(WEIGHTS_ROOT) / 'yolov7' / 'yolov7xseg_from_pretrained_L' / 'weights' / 'best.pt')
            # Run YOLOv7 inference
            if detectionType == "detect":
                pil_img, detections, void_fraction = infer_yolov7detect(weights=weights_path, data=data_path, image_path=input_path, imgsz=640, conf_thres=ct, iou_thres=0.45, device=DEVICE)
            else:
                pil_img, detections, void_fraction = infer_yolov7seg(weights=weights_path, data=data_path, image_path=input_path, imgsz=640, conf_thres=ct, iou_thres=0.45, device=DEVICE)
        elif modelType == "yolov5":
            print("Running YOLOv5 inference")
            data_path = "./yolov5/datasets/data.yaml"
            if modelSize == "small":
                weights_path = str(Path(WEIGHTS_ROOT) / 'yolov5' / 'Yolov5s_pre' / 'best.pt')
            elif modelSize == "medium":
                weights_path = str(Path(WEIGHTS_ROOT) / 'yolov5' / 'Yolov5m_pre' / 'best.pt')
            else:
                weights_path = str(Path(WEIGHTS_ROOT) / 'yolov5' / 'Yolov5x_pre' / 'best.pt')
            # Run YOLOv5 inference
            if detectionType == "detect":
                pil_img, detections, void_fraction = infer_yolov5det(weights=weights_path, data=data_path, image_path=input_path, imgsz=640, conf_thres=ct, iou_thres=0.45, device=DEVICE)
            else:
                # Workaround: offload seg to a fresh process to avoid proto state issues between runs
                out_json = os.path.join(tmpdir, f"out_{uuid.uuid4().hex}.json")
                worker_path = Path(__file__).parent / 'yolov5' / 'segment' / 'seg_worker.py'
                cmd = [
                    sys.executable,
                    str(worker_path),
                    '--weights', weights_path,
                    '--data', data_path,
                    '--image', input_path,
                    '--imgsz', '640',
                    '--conf', str(ct),
                    '--iou', '0.45',
                    '--device', DEVICE,
                    '--out', out_json,
                ]
                try:
                    subprocess.run(cmd, check=True)
                except subprocess.CalledProcessError as e:
                    raise HTTPException(status_code=500, detail=f"Seg worker failed: {e}")
                if not os.path.exists(out_json):
                    raise HTTPException(status_code=500, detail="Seg worker output missing")
                import json as _json
                with open(out_json, 'r', encoding='utf-8') as f:
                    out = _json.load(f)
                # Decode base64 image
                img_b64 = out['image']
                if not img_b64.startswith('data:image'):
                    raise HTTPException(status_code=500, detail="Invalid seg output")
                pil_img = Image.open(io.BytesIO(base64.b64decode(img_b64.split(',')[1]))).convert('RGB')
                detections = out.get('detections', [])
                void_fraction = out.get('void_fraction', 0.0)
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported modelType: {modelType}")

        if pil_img is None:
            raise HTTPException(status_code=500, detail="Inference failed or no detections.")

        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        encoded = base64.b64encode(buf.getvalue()).decode()

    return {
        "image": f"data:image/png;base64,{encoded}",
        "detections": detections,
        "voidFraction": void_fraction,
        "modelDetails": {
            "detectionType": detectionType,
            "modelType": modelType,
            "modelSize": modelSize
        }
    }

@app.post("/inference/video")
def inference_video(file: UploadFile = File(...),
    detectionType: str = Form(...),
    modelType: str = Form(...),
    modelSize: str = Form(...),
    conf: float = Form(50.0),
    cancelToken: str | None = Form(None),
    startTime: float | None = Form(None),
    endTime: float | None = Form(None)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = os.path.join(tmpdir, file.filename)
            with open(input_path, 'wb') as f:
                shutil.copyfileobj(file.file, f)
            
            # Trim video if start/end times are provided
            video_to_process = input_path
            if startTime is not None or endTime is not None:
                try:
                    trimmed_path = os.path.join(tmpdir, f"trimmed_{file.filename}")
                    cmd = ['ffmpeg', '-i', input_path]
                    if startTime is not None:
                        cmd.extend(['-ss', str(startTime)])
                    if endTime is not None and startTime is not None:
                        cmd.extend(['-t', str(endTime - startTime)])
                    elif endTime is not None:
                        cmd.extend(['-t', str(endTime)])
                    # Re-encode with H.264 for better OpenCV compatibility
                    cmd.extend(['-c:v', 'libx264', '-preset', 'fast', '-crf', '23', '-y', trimmed_path])
                    print(f"[APP] Trimming video from {startTime}s to {endTime}s")
                    print(f"[APP] Command: {' '.join(cmd)}")
                    result = subprocess.run(cmd, capture_output=True, text=True)
                    if result.returncode == 0:
                        video_to_process = trimmed_path
                        print(f"[APP] Video trimmed successfully")
                    else:
                        print(f"[APP] ffmpeg error: {result.stderr}")
                        print(f"[APP] Continuing with full video")
                except FileNotFoundError:
                    print("[APP] ERROR: ffmpeg not found in PATH. Please install ffmpeg to use video trimming.")
                    print("[APP] Continuing with full video")
                except Exception as e:
                    print(f"[APP] Error during video trimming: {e}")
                    print(f"[APP] Continuing with full video")
            else:
                print("[APP] Processing full video (no trimming)")

            weights_path = ""
            data_path = ""
            if modelType == "yolov7":
                data_path = "./yolov7/test/data.yaml"
                if modelSize == "standard":
                    weights_path = str(Path(WEIGHTS_ROOT) / 'yolov7' / 'yolov7seg_from_pretrained_L' / 'weights' / 'best.pt')
                else:
                    weights_path = str(Path(WEIGHTS_ROOT) / 'yolov7' / 'yolov7xseg_from_pretrained_L' / 'weights' / 'best.pt')
            elif modelType == "yolov5":
                data_path = "./yolov5/datasets/data.yaml"
                if modelSize == "small":
                    weights_path = str(Path(WEIGHTS_ROOT) / 'yolov5' / 'Yolov5s_pre' / 'best.pt')
                elif modelSize == "medium":
                    weights_path = str(Path(WEIGHTS_ROOT) / 'yolov5' / 'Yolov5m_pre' / 'best.pt')
                else:
                    weights_path = str(Path(WEIGHTS_ROOT) / 'yolov5' / 'Yolov5x_pre' / 'best.pt')
            else:
                raise HTTPException(status_code=400, detail=f"Unsupported modelType: {modelType}")

            output_path = os.path.join(tmpdir, "output.mp4")

            total_frames = 0
            cancel_file = _cancel_file_path(cancelToken) if cancelToken else None
            def cancel_check():
                return (bool(cancel_file) and os.path.exists(cancel_file)) or (bool(cancelToken) and (cancelToken in CANCEL_TOKENS))
            # normalize confidence
            ct = max(0.0, min(1.0, float(conf) / 100.0))

            if modelType == "yolov7":
                if detectionType == "detect":
                    total_frames = infer_yolov7det_video(weights_path, data_path, video_to_process, output_path, imgsz=640, conf_thres=ct, iou_thres=0.45, device=DEVICE, cancel_check=cancel_check)
                else:
                    total_frames = infer_yolov7seg_video(weights_path, data_path, video_to_process, output_path, imgsz=640, conf_thres=ct, iou_thres=0.45, device=DEVICE, cancel_check=cancel_check)
            else:
                if detectionType == "detect":
                    total_frames = infer_yolov5det_video(weights_path, data_path, video_to_process, output_path, imgsz=640, conf_thres=ct, iou_thres=0.45, device=DEVICE, cancel_check=cancel_check)
                else:
                    # Offload YOLOv5 seg video to fresh process
                    worker_path = Path(__file__).parent / 'yolov5' / 'segment' / 'seg_video_worker.py'
                    meta_path = os.path.join(tmpdir, 'meta.json')
                    cmd = [
                        sys.executable,
                        str(worker_path),
                        '--weights', weights_path,
                        '--data', data_path,
                        '--input', video_to_process,
                        '--output', output_path,
                        '--imgsz', '640',
                        '--conf', str(ct),
                        '--iou', '0.45',
                        '--device', DEVICE,
                        '--meta', meta_path,
                    ]
                    if cancelToken:
                        cmd += ['--cancelToken', cancelToken]
                    try:
                        subprocess.run(cmd, check=True)
                    except subprocess.CalledProcessError as e:
                        raise HTTPException(status_code=500, detail=f"Seg video worker failed: {e}")
                    if not os.path.exists(output_path):
                        raise HTTPException(status_code=500, detail="Video inference failed")
                    import json as _json
                    with open(meta_path, 'r', encoding='utf-8') as f:
                        md = _json.load(f)
                    total_frames = int(md.get('frameCount', 0))

            if not os.path.exists(output_path):
                raise HTTPException(status_code=500, detail="Video inference failed")

            # Move result to a persistent temp file so it survives after return
            fd, persistent_path = tempfile.mkstemp(suffix=".mp4")
            os.close(fd)
            shutil.copyfile(output_path, persistent_path)

            # Try read meta.json (from worker) or sidecar for direct wrappers
            headers = {"x-total-frames": str(total_frames)}
            try:
                import json as _json
                meta = None
                sidecar = output_path + '.meta.json'
                if os.path.exists(sidecar):
                    with open(sidecar, 'r', encoding='utf-8') as f:
                        meta = _json.load(f)
                else:
                    # worker path meta saved to meta_path earlier
                    pass
                if meta:
                    if 'uniqueTracks' in meta:
                        headers['x-tracked-count'] = str(int(meta.get('uniqueTracks', 0)))
                    if 'confAvg' in meta:
                        headers['x-conf-avg'] = str(float(meta.get('confAvg', 0.0)))
                    if 'confMin' in meta:
                        headers['x-conf-min'] = str(float(meta.get('confMin', 0.0)))
                    if 'confMax' in meta:
                        headers['x-conf-max'] = str(float(meta.get('confMax', 0.0)))
                    if 'voidFractionAvg' in meta:
                        headers['x-void-fraction-avg'] = str(float(meta.get('voidFractionAvg', 0.0)))
                    if 'meanVelocityY' in meta:
                        headers['x-mean-velocity-y'] = str(float(meta.get('meanVelocityY', 0.0)))
                    if 'videoWidth' in meta:
                        headers['x-video-width'] = str(int(meta.get('videoWidth', 0)))
                    if 'videoHeight' in meta:
                        headers['x-video-height'] = str(int(meta.get('videoHeight', 0)))
                    if 'histogram' in meta and meta['histogram']:
                        hist_json = _json.dumps(meta['histogram'])
                        print(f"[APP] Histogram found: {hist_json}") 
                        # Base64 encode to ensure header safety
                        hist_b64 = base64.b64encode(hist_json.encode('utf-8')).decode('utf-8')
                        headers['x-histogram-data'] = hist_b64
                    else:
                        print("[APP] No histogram in meta! Keys found: " + str(meta.keys()))

                    if 'tracks' in meta and meta['tracks']:
                        # Limit track data if too large to avoid header overflow, though 1000 tracks is ~100KB which might kill it.
                        # Nginx default is 4k-8k. standard servers 8k.
                        # If tracks are large, we might need another strategy. For now, try sending it.
                        # If it fails, user will see network error.
                        # Let's stringify.
                        tracks_json = _json.dumps(meta['tracks'])
                        if len(tracks_json) < 20000: # Arbitrary limit
                            headers['x-track-data'] = tracks_json
                        else:
                            print("[APP] Track data too large for headers, skipping.")
                            
            except Exception as e:
                print(f"[APP] Failed to read video meta: {e}")
            tasks = BackgroundTasks()
            tasks.add_task(lambda p: os.path.exists(p) and os.remove(p), persistent_path)
            return FileResponse(path=persistent_path, media_type="video/mp4", filename="annotated.mp4", headers=headers, background=tasks)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if cancelToken:
            cf = _cancel_file_path(cancelToken)
            if os.path.exists(cf):
                try:
                    os.remove(cf)
                except Exception:
                    pass
            CANCEL_TOKENS.discard(cancelToken)

@app.post("/inference/video/cancel")
async def inference_video_cancel(token: str = Form(...)):
    # Create the cancel flag file
    try:
        with open(_cancel_file_path(token), 'w') as f:
            f.write('1')
    except Exception:
        pass
    CANCEL_TOKENS.add(token)
    return {"status": "ok"}

class SaveResultsRequest(BaseModel):
    type: str # 'image' or 'video'
    detections: Optional[List[dict]] = None
    realWorldUnit: Optional[str] = None
    conversionFactor: Optional[float] = None
    imgDimensions: Optional[dict] = None # {width, height}
    videoStats: Optional[dict] = None
    modelDetails: Optional[dict] = None
    voidFraction: Optional[float] = None
    realWorldVelocity: Optional[float] = None
    histogramData: Optional[dict] = None # {labels, pxCounts, realCounts}
    fileName: Optional[str] = None

@app.post("/save_results")
async def save_results(req: SaveResultsRequest):
    try:
        # Create folder structure
        # runs/YYYY-MM-DD/HH-MM-SS/
        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H-%M-%S")
        
        runs_dir = REPO_ROOT / "runs"
        date_dir = runs_dir / date_str
        time_dir = date_dir / time_str
        
        time_dir.mkdir(parents=True, exist_ok=True)
        
        # (ii) Create .txt file for both
        txt_path = time_dir / "results.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"Results Summary\n")
            f.write(f"Date: {date_str}\n")
            f.write(f"Time: {time_str}\n")
            f.write(f"Type: {req.type}\n")
            if req.fileName:
                f.write(f"File Name: {req.fileName}\n")
            if req.modelDetails:
                f.write(f"Model: {req.modelDetails.get('modelType')} ({req.modelDetails.get('modelSize')}), {req.modelDetails.get('detectionType')}\n")
            
            if req.type == 'image':
                f.write(f"Number of bubbles: {len(req.detections) if req.detections else 0}\n")
                if req.imgDimensions:
                    f.write(f"Image Dimensions: {req.imgDimensions.get('width')} x {req.imgDimensions.get('height')} px\n")
                if req.voidFraction is not None:
                    f.write(f"Void Fraction: {req.voidFraction * 100:.2f}%\n")
                
                if req.detections:
                    confs = [d.get('conf', 0) for d in req.detections]
                    if confs:
                        f.write(f"Avg Confidence: {sum(confs)/len(confs)*100:.1f}%\n")
                        f.write(f"Max Confidence: {max(confs)*100:.1f}%\n")
                        f.write(f"Min Confidence: {min(confs)*100:.1f}%\n")
                
                if req.conversionFactor:
                    f.write(f"Real World Unit: {req.realWorldUnit}\n")
                    f.write(f"Conversion Factor: {req.conversionFactor}\n")

            elif req.type == 'video':
                if req.videoStats:
                    stats = req.videoStats
                    f.write(f"Tracked Bubbles: {stats.get('trackedCount')}\n")
                    f.write(f"Avg Confidence: {stats.get('confAvg', 0)*100:.1f}%\n")
                    f.write(f"Void Fraction (Avg): {stats.get('voidFractionAvg', 0)*100:.2f}%\n")
                    f.write(f"Mean Velocity Y: {stats.get('meanVelocityY', 0):.2f} px/s\n")
                    if req.videoStats.get('videoWidth') and req.videoStats.get('videoHeight'):
                         f.write(f"Video Dimensions: {stats.get('videoWidth')} x {stats.get('videoHeight')} px\n")
                    if req.realWorldVelocity is not None and req.realWorldUnit:
                        f.write(f"Real-World Mean Velocity Y: {req.realWorldVelocity:.2f} {req.realWorldUnit}/s\n")

        # (i) Create CSV for images
        if req.type == 'image' and req.detections:
            csv_path = time_dir / "distribution.csv"
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                header = ["ID", "Box_X1", "Box_Y1", "Box_X2", "Box_Y2", "Conf", "Class", "Area_px", "Diameter_px"]
                if req.conversionFactor:
                    header.extend([f"Area_{req.realWorldUnit}2", f"Diameter_{req.realWorldUnit}"])
                
                writer.writerow(header)
                
                for i, d in enumerate(req.detections):
                    box = d.get('box', [])
                    if len(box) == 4:
                        w = box[2] - box[0]
                        h = box[3] - box[1]
                        area_px = w * h
                        diameter_px = 2 * (area_px / 3.14159)**0.5
                        row = [i+1, box[0], box[1], box[2], box[3], d.get('conf'), d.get('class'), area_px, diameter_px]
                        
                        if req.conversionFactor:
                            area_rw = area_px * req.conversionFactor
                            import math
                            # Equivalent Diameter = 2 * sqrt(Area / pi)
                            diameter_rw = 2 * math.sqrt(area_rw / math.pi)
                            row.extend([area_rw, diameter_rw])
                        
                        writer.writerow(row)

        # (iii) Create CSV for histogram data if available
        if req.type == 'image' and req.histogramData:
            hist_csv_path = time_dir / "histogram_data.csv"
            with open(hist_csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                header = ["Bin_Label", "Count_Pixel"]
                if req.histogramData.get('realCounts'):
                    header.append(f"Count_{req.realWorldUnit}")
                
                writer.writerow(header)
                
                labels = req.histogramData.get('labels', [])
                pxCounts = req.histogramData.get('pxCounts', [])
                realCounts = req.histogramData.get('realCounts', [])
                
                for i in range(len(labels)):
                    row = [labels[i], pxCounts[i] if i < len(pxCounts) else 0]
                    if req.histogramData.get('realCounts'):
                        row.append(realCounts[i] if i < len(realCounts) else 0)
                    writer.writerow(row)

        # Video CSVs
        if req.type == 'video':
            # Distribution (Tracks) CSV
            tracks = req.videoStats.get('tracks') if req.videoStats else None
            if tracks:
                dist_csv_path = time_dir / "distribution.csv"
                with open(dist_csv_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    header = ["TrackID", "Avg_Diameter_px", "Mean_Velocity_px_s"]
                    # For video, we might not assume conversionFactor is passed the same way as image. 
                    # If conversionFactor is None in request (as seen in VideoResult code), we skip RW cols.
                    if req.conversionFactor:
                        header.extend([f"Avg_Diameter_{req.realWorldUnit}", f"Mean_Velocity_{req.realWorldUnit}_s"])
                    
                    writer.writerow(header)
                    
                    for t in tracks:
                        row = [t.get('id'), t.get('diameter'), t.get('velocity')]
                        if req.conversionFactor:
                            # conversionFactor here should be linear (Unit/Px) for Diameter/Velocity
                            cf = req.conversionFactor
                            d_rw = t.get('diameter', 0) * cf
                            v_rw = t.get('velocity', 0) * cf
                            row.extend([d_rw, v_rw])
                        writer.writerow(row)

            # Histogram CSV
            if req.histogramData:
                hist_csv_path = time_dir / "histogram_data.csv"
                with open(hist_csv_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    header = ["Bin_Label", "Count_Pixel"]
                    if req.histogramData.get('realCounts'):
                        header.append(f"Count_{req.realWorldUnit}")
                    
                    writer.writerow(header)
                    
                    labels = req.histogramData.get('labels', [])
                    pxCounts = req.histogramData.get('pxCounts', [])
                    realCounts = req.histogramData.get('realCounts', [])
                    
                    for i in range(len(labels)):
                        row = [labels[i], pxCounts[i] if i < len(pxCounts) else 0]
                        if req.histogramData.get('realCounts'):
                            row.append(realCounts[i] if i < len(realCounts) else 0)
                        writer.writerow(row)

        return {"status": "ok", "path": str(time_dir)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn  # type: ignore
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)