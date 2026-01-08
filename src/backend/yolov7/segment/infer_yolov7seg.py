import os
import random
import torch
from pathlib import Path
from PIL import Image
import numpy as np
import sys

FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]  # YOLOv7 root directory
if str(ROOT) not in sys.path:
    # insert at front so `models.common` points here during unpickle
    sys.path.insert(0, str(ROOT))  # prioritize yolov7 utils
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from yolov7.models.common import DetectMultiBackend
from yolov7.utils.dataloaders import LoadImages
from yolov7.utils.general import non_max_suppression, scale_coords, check_img_size
from yolov7.utils.segment.general import process_mask, scale_masks
from yolov7.utils.segment.plots import plot_masks
from yolov7.utils.plots import Annotator, colors

def infer_yolov7seg(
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

        pred, out = model(im)
        proto = out[1]
        pred = non_max_suppression(pred, conf_thres, iou_thres, None, False, max_det=1000, nm=32)

        for i, det in enumerate(pred):
            im0 = im0s.copy()
            annotator = Annotator(im0, line_width=3, example=str(names))
            detections = []
            if len(det):
                masks = process_mask(proto[i], det[:, 6:], det[:, :4], im.shape[2:], upsample=True)
                det[:, :4] = scale_coords(im.shape[2:], det[:, :4], im0.shape).round()
                
                # Use random colors for each mask
                mask_colors = [(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)) for _ in range(len(det))]
                
                # Build detection records
                detections = [
                    {"box": xyxy, "conf": float(conf), "class": int(cls)}
                    for *xyxy, conf, cls in det[:, :6].tolist()
                ]
                
                masks = masks[:len(mask_colors)]  # Ensure same length
                im_masks = plot_masks(im[i], masks, mask_colors)
                annotator.im = scale_masks(im.shape[2:], im_masks, im0.shape)
            im0 = annotator.result()
            
            # Calculate void fraction (sum of mask areas / image area)
            void_fraction = 0.0
            if len(det) > 0 and len(masks) > 0:
                 # masks shape: [N, H, W]
                 combined_mask = torch.any(masks > 0.5, dim=0)
                 void_fraction = combined_mask.sum().item() / (combined_mask.shape[0] * combined_mask.shape[1])

            # Convert to PIL Image
            pil_img = Image.fromarray(im0[..., ::-1])  # BGR to RGB
            return pil_img, detections, void_fraction
    return None, [], 0.0