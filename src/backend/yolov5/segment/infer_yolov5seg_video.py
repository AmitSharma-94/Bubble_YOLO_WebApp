import os
import sys
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
import math

FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # prioritize yolov5 utils
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))

from yolov5.models.common import DetectMultiBackend
from yolov5.utils.dataloaders import LoadImages
from yolov5.utils.general import non_max_suppression, scale_boxes, check_img_size
from yolov5.utils.segment.general import process_mask
from yolov5.utils.plots import Annotator, colors
from sort import Sort


def infer_yolov5seg_video(
    weights: str,
    data: str,
    video_path: str,
    output_path: str,
    imgsz: int = 640,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    device: str = 'cpu',
    cancel_check=None
) -> int:
    """
    Run YOLOv5 segmentation on a video and write annotated frames to output_path.
    Mirrors per-frame logic from infer_yolov5seg(). Returns total processed frames.
    """
    device_t = torch.device(device)
    model = DetectMultiBackend(weights, device=device_t, dnn=False, data=data)
    stride, names, pt = model.stride, model.names, model.pt
    try:
        nm_head = int(getattr(model.model.model[-1], 'nm', 32))
    except Exception:
        nm_head = 32
    imgsz = check_img_size((imgsz, imgsz), s=stride)

    # Resolve video properties for writer
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    cap.release()

    writer = None
    for codec in ('avc1', 'mp4v'):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        w = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if w.isOpened():
            writer = w
            print(f"[YOLOv5 SEG] Using codec {codec} at {fps} FPS, size=({width}x{height})")
            break
    if writer is None:
        raise RuntimeError("Failed to open VideoWriter for output")

    frame_count = 0
    tracker = Sort(max_age=30, min_hits=1, iou_threshold=0.2)
    seen_ids = set()
    conf_sum = 0.0
    conf_cnt = 0
    conf_min = 1.0
    conf_max = 0.0
    void_fraction_sum = 0.0
    track_history = {} # {tid: [(frame_idx, y_center), ...]}
    track_areas = {} # {tid: [area, ...]}
    cancelled = False  # Track if we were cancelled
    dataset = LoadImages(video_path, img_size=imgsz, stride=stride, auto=pt)
    for path, im, im0s, _, _ in dataset:
        if cancel_check and cancel_check():
            print("[YOLOv5 SEG] Cancel requested, stopping.")
            cancelled = True
            break
        im_tensor = torch.from_numpy(im).to(device_t)
        im_tensor = im_tensor.float() / 255.0
        if im_tensor.ndim == 3:
            im_tensor = im_tensor.unsqueeze(0)

        res = model(im_tensor, False, False)
        raw_pred, proto = res[:2]
        pred = non_max_suppression(raw_pred, conf_thres, iou_thres, None, False, max_det=1000, nm=nm_head)

        im0 = im0s.copy()
        annotator = Annotator(im0, line_width=3, example=str(names))
        detection_count = 0
        det_xyxy_conf = []
        masks_to_draw = None
        frame_void_area = 0.0
        for i, det in enumerate(pred):
            if len(det) and proto is not None:
                # per-image proto selection
                # Normalize proto to (K, H, W) where K == coeff_dim
                coeff_dim = nm_head
                p = proto[i] if (torch.is_tensor(proto) and proto.dim() == 4) else (proto if torch.is_tensor(proto) else proto[i])
                if not torch.is_tensor(p):
                    p = torch.as_tensor(p, device=device_t)
                def normalize_proto_to_chw(pt):
                    if pt.dim() == 4 and pt.shape[1] == coeff_dim:
                        return pt
                    sizes = list(pt.shape)
                    k_axes = [ax for ax, s in enumerate(sizes) if s == coeff_dim]
                    if k_axes:
                        k_ax = k_axes[0]
                        remaining = [(ax, s) for ax, s in enumerate(sizes) if ax != k_ax]
                        remaining_sorted = sorted(remaining, key=lambda x: x[1], reverse=True)
                        if len(remaining_sorted) >= 2:
                            h_ax = remaining_sorted[0][0]
                            w_ax = remaining_sorted[1][0]
                            perm = [k_ax, h_ax, w_ax] + [ax for ax, _ in remaining if ax not in (h_ax, w_ax)]
                            t = pt.permute(*perm).contiguous()
                            while t.dim() > 3:
                                t = t.select(dim=3, index=0)
                            return t
                    if pt.dim() == 3:
                        return pt
                    return pt.squeeze()
                proto_i = normalize_proto_to_chw(p)
                while proto_i.dim() > 3:
                    proto_i = proto_i.select(dim=proto_i.dim() - 1, index=0)
                while proto_i.dim() < 3:
                    proto_i = proto_i.unsqueeze(-1)
                if proto_i.dim() == 3 and proto_i.shape[0] != coeff_dim:
                    if proto_i.shape[1] == coeff_dim:
                        proto_i = proto_i.permute(1, 0, 2).contiguous()
                    elif proto_i.shape[2] == coeff_dim:
                        proto_i = proto_i.permute(2, 0, 1).contiguous()
                masks = process_mask(proto_i, det[:, 6:], det[:, :4], im_tensor.shape[2:], upsample=True)
                det[:, :4] = scale_boxes(im_tensor.shape[2:], det[:, :4], im0.shape).round()
                # cache masks, and convert dets for tracker
                masks_to_draw = masks
                det_xyxy_conf = [(*xyxy, float(conf)) for *xyxy, conf, cls in det[:, :6].tolist()]
                detection_count += len(det)
                
                # Calculate void fraction from masks
                if masks is not None:
                    combined_mask = torch.any(masks > 0.5, dim=0)
                    frame_void_area = torch.sum(combined_mask).item()

        void_fraction_sum += frame_void_area / (im0.shape[0] * im0.shape[1])

        # Update tracker
        dets_np = np.array(det_xyxy_conf, dtype=float) if det_xyxy_conf else np.empty((0,5), dtype=float)
        tracks = tracker.update(dets_np)

        # draw masks in random colors
        if masks_to_draw is not None:
            mask_colors = [colors(x, True) for x in det[:, 5]]
            annotator.masks(
                masks_to_draw,
                colors=mask_colors,
                im_gpu=im_tensor[0]
            )

        # associate tracks to detections for conf
        def iou(a, b):
            ax1, ay1, ax2, ay2 = a
            bx1, by1, bx2, by2 = b
            inter_x1 = max(ax1, bx1)
            inter_y1 = max(ay1, by1)
            inter_x2 = min(ax2, bx2)
            inter_y2 = min(ay2, by2)
            iw = max(0.0, inter_x2 - inter_x1)
            ih = max(0.0, inter_y2 - inter_y1)
            inter = iw * ih
            if inter <= 0:
                return 0.0
            area_a = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
            area_b = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
            union = area_a + area_b - inter
            return inter / union if union > 0 else 0.0

        for x1, y1, x2, y2, tid in tracks.tolist() if hasattr(tracks, 'tolist') else tracks:
            xyxy = [x1, y1, x2, y2]
            annotator.box_label(xyxy, label=str(int(tid)), color=(0, 0, 255))
            seen_ids.add(int(tid))
            
            # Update track history for velocity
            y_center = (y1 + y2) / 2.0
            if int(tid) not in track_history:
                track_history[int(tid)] = []
                track_areas[int(tid)] = []
            track_history[int(tid)].append((frame_count, y_center))
            
            # Track area
            w_box = max(0.0, x2 - x1)
            h_box = max(0.0, y2 - y1)
            track_areas[int(tid)].append(w_box * h_box)

            best_conf = None
            best_iou = 0.0
            for dx1, dy1, dx2, dy2, dconf in det_xyxy_conf:
                j = iou((x1, y1, x2, y2), (dx1, dy1, dx2, dy2))
                if j > best_iou:
                    best_iou = j
                    best_conf = dconf
            if best_conf is not None:
                conf_sum += best_conf
                conf_cnt += 1
                conf_min = min(conf_min, best_conf)
                conf_max = max(conf_max, best_conf)
        im0_annotated = annotator.result()
        writer.write(im0_annotated)
        frame_count += 1
        print(f"[YOLOv5 SEG] Processed frame {frame_count}, detections: {detection_count}")

    writer.release()
    print(f"[YOLOv5 SEG] Total frames processed: {frame_count}")

    # Calculate mean velocity
    velocities = []
    for tid, history in track_history.items():
        if len(history) < 2:
            continue
        history.sort(key=lambda x: x[0])
        first_frame, first_y = history[0]
        last_frame, last_y = history[-1]
        delta_frames = last_frame - first_frame
        if delta_frames > 0:
            delta_y = last_y - first_y
            v_per_frame = delta_y / delta_frames
            v_per_sec = abs(v_per_frame * fps)
            velocities.append(v_per_sec)
    
    # Calculate per-track stats (Velocity & Diameter)
    tracks_data = [] # List of {id, diameter, velocity}
    
    # Helper to get velocity for a tid
    tid_velocities = {}
    for tid, history in track_history.items():
        if len(history) < 2:
            continue
        history.sort(key=lambda x: x[0])
        first_frame, first_y = history[0]
        last_frame, last_y = history[-1]
        delta_frames = last_frame - first_frame
        if delta_frames > 0:
            delta_y = last_y - first_y
            v_per_frame = delta_y / delta_frames
            v_per_sec = abs(v_per_frame * fps)
            tid_velocities[tid] = v_per_sec
    
    mean_velocity_y = float(np.mean(list(tid_velocities.values()))) if tid_velocities else 0.0
    print(f"[YOLOv5 SEG] Mean Velocity Y: {mean_velocity_y} px/s")

    # Calculate histogram of diameters (pixels) and populate tracks_data
    hist_data = {'binEdges': [], 'counts': []}
    
    # We iterate over track_areas keys to ensure we get all tracked objects that have area
    all_tids = set(track_areas.keys()) | set(tid_velocities.keys())
    
    all_diameters = []
    
    for tid in all_tids:
        # Diameter
        areas = track_areas.get(tid, [])
        d = 0.0
        if areas:
            avg_area = sum(areas) / len(areas)
            d = 2 * math.sqrt(avg_area / math.pi)
            all_diameters.append(d)
        
        # Velocity
        v = tid_velocities.get(tid, 0.0)
        
        # Only add to detailed tracks if we have useful data (either valid diameter or velocity)
        if d > 0 or v > 0:
            tracks_data.append({
                'id': int(tid),
                'diameter': float(d),
                'velocity': float(v)
            })

    if all_diameters:
        counts, bin_edges = np.histogram(all_diameters, bins=10)
        hist_data['binEdges'] = bin_edges.tolist()
        hist_data['counts'] = counts.tolist()
        print(f"[YOLOv5 SEG] Histogram generated with {len(all_diameters)} diameter values (cancelled={cancelled})")
        print(f"[YOLOv5 SEG] Bin edges: {hist_data['binEdges']}")
        print(f"[YOLOv5 SEG] Counts: {hist_data['counts']}")
    else:
        print(f"[YOLOv5 SEG] No diameters found, histogram empty (cancelled={cancelled})")

    try:
        meta = {
            'frameCount': int(frame_count),
            'uniqueTracks': int(len(seen_ids)),
            'confAvg': float(conf_sum / conf_cnt) if conf_cnt else 0.0,
            'confMin': float(conf_min if conf_cnt else 0.0),
            'confMax': float(conf_max if conf_cnt else 0.0),
            'voidFractionAvg': float(void_fraction_sum / frame_count) if frame_count > 0 else 0.0,
            'meanVelocityY': float(mean_velocity_y),
            'videoWidth': int(width),
            'videoHeight': int(height),
            'histogram': hist_data,
            'tracks': tracks_data,
        }
        with open(output_path + '.meta.json', 'w', encoding='utf-8') as f:
            import json as _json
            _json.dump(meta, f)
    except Exception as e:
        print(f"[YOLOv5 SEG] Failed writing meta: {e}")

    return frame_count


