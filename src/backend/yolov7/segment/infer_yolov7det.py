import os
import torch
from pathlib import Path
from PIL import Image
import numpy as np
import sys

FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))

from yolov7.models.common import DetectMultiBackend
from yolov7.utils.dataloaders import LoadImages
from yolov7.utils.general import (non_max_suppression, scale_coords, check_img_size)
from yolov7.utils.plots import Annotator, colors

def infer_yolov7detect(
    weights,
    data,
    image_path,
    imgsz=640,
    conf_thres=0.25,
    iou_thres=0.45,
    device='cpu'
):
    # Load model
    model = DetectMultiBackend(weights, device=device, data=data, fp16=False)
    stride, names, pt = model.stride, model.names, model.pt
    imgsz = check_img_size((imgsz, imgsz), s=stride)

    # Dataloader (single image)
    dataset = LoadImages(image_path, img_size=imgsz, stride=stride, auto=pt)
    for path, im, im0s, _, _ in dataset:
        im = torch.from_numpy(im).to(device)
        im = im.float() / 255.0
        if len(im.shape) == 3:
            im = im[None]

        pred, _ = model(im)
        pred = non_max_suppression(pred, conf_thres, iou_thres, None, False, max_det=1000, nm=32)

        for i, det in enumerate(pred):
            im0 = im0s.copy()
            annotator = Annotator(im0, line_width=3, example=str(names))
            detections = []
            if len(det):
                det[:, :4] = scale_coords(im.shape[2:], det[:, :4], im0.shape).round()
                for idx, (*xyxy, conf, cls) in enumerate(det[:, :6].tolist()):
                    # Draw bounding box in red only
                    c = int(cls)
                    annotator.box_label(xyxy, color=(0, 0, 255))
                    detections.append({
                        "box": xyxy,
                        "conf": float(conf),
                        "class": int(cls)
                    })
            im0 = annotator.result()
            
            # Calculate void fraction (sum of box areas / image area)
            img_area = im0.shape[0] * im0.shape[1]
            void_fraction = 0.0
            if img_area > 0 and len(detections) > 0:
                total_box_area = sum([(d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) for d in detections])
                void_fraction = total_box_area / img_area
                
            pil_img = Image.fromarray(im0[..., ::-1])  # BGR to RGB
            return pil_img, detections, void_fraction
    return None, [], 0.0