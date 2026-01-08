import os
import torch
from pathlib import Path
from PIL import Image
import sys

FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # prioritize yolov5 utils
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))

from yolov5.models.common import DetectMultiBackend
from yolov5.utils.dataloaders import LoadImages
from yolov5.utils.general import non_max_suppression, scale_boxes, check_img_size
from yolov5.utils.plots import Annotator, colors

def infer_yolov5det(weights, data, image_path, imgsz=640, conf_thres=0.25, iou_thres=0.45, device='cpu'):
    """
    Run YOLOv5 detection on a single image and return an annotated PIL image and detection list.
    """
    device = torch.device(device)
    # Load model
    model = DetectMultiBackend(weights, device=device, dnn=False, data=data)
    stride, names, pt = model.stride, model.names, model.pt
    imgsz = check_img_size((imgsz, imgsz), s=stride)

    # Dataloader (single image)
    dataset = LoadImages(image_path, img_size=imgsz, stride=stride, auto=pt)
    for path, im, im0s, _, _ in dataset:
        # Convert to tensor
        im_tensor = torch.from_numpy(im).to(device)
        im_tensor = im_tensor.float() / 255.0
        if im_tensor.ndim == 3:
            im_tensor = im_tensor.unsqueeze(0)

        # Inference (handle variable returns)
        res = model(im_tensor)
        pred = res[0] if isinstance(res, tuple) else res
        pred = non_max_suppression(pred, conf_thres, iou_thres, None, False, max_det=1000)

        # Process detections
        for det in pred:
            im0 = im0s.copy()
            annotator = Annotator(im0, line_width=3, example=str(names))
            detections = []
            if len(det):
                # Rescale boxes to original image
                det[:, :4] = scale_boxes(im_tensor.shape[2:], det[:, :4], im0.shape).round()
                for *xyxy, conf, cls in det[:, :6].tolist():
                    # Draw bounding box in red only
                    annotator.box_label(xyxy, color=(0, 0, 255))
                    detections.append({"box": xyxy, "conf": float(conf), "class": int(cls)})
            # Convert to PIL Image
            im0 = annotator.result()
            
            # Calculate void fraction (sum of box areas / image area)
            img_area = im0.shape[0] * im0.shape[1]
            void_fraction = 0.0
            if img_area > 0 and len(detections) > 0:
                total_box_area = sum([(d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) for d in detections])
                void_fraction = total_box_area / img_area

            pil_img = Image.fromarray(im0[..., ::-1])
            return pil_img, detections, void_fraction

    return None, [], 0.0
