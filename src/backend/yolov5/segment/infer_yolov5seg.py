import os
import random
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
from yolov5.utils.general import non_max_suppression, scale_boxes, check_img_size, scale_segments
from yolov5.utils.segment.general import process_mask, masks2segments
from yolov5.utils.plots import Annotator, colors

def infer_yolov5seg(weights, data, image_path, imgsz=640, conf_thres=0.25, iou_thres=0.45, device='cpu'):
    """
    Run YOLOv5 segmentation on a single image and return an annotated PIL image and detection list.
    """
    device = torch.device(device)
    # Load model
    model = DetectMultiBackend(weights, device=device, dnn=False, data=data)
    stride, names, pt = model.stride, model.names, model.pt
    # Get number of mask coefficients from model head (stable across runs)
    nm_head = 32
    try:
        nm_head = int(getattr(model.model.model[-1], 'nm', 32))
    except Exception:
        nm_head = 32
    # Ensure segmentation head is present
    try:
        head_name = type(model.model.model[-1]).__name__
    except Exception:
        head_name = "Unknown"
    if head_name not in ["Segment", "ISegment", "IRSegment"]:
        raise RuntimeError(f"Loaded weights are not a segmentation model (head={head_name}). Use seg weights.")
    imgsz = check_img_size((imgsz, imgsz), s=stride)

    # Dataloader (single image)
    dataset = LoadImages(image_path, img_size=imgsz, stride=stride, auto=pt)
    for path, im, im0s, _, _ in dataset:
        # Convert to tensor
        im_tensor = torch.from_numpy(im).to(device)
        im_tensor = im_tensor.float() / 255.0
        if im_tensor.ndim == 3:
            im_tensor = im_tensor.unsqueeze(0)

        # Inference (match predict.py)
        res = model(im_tensor, False, False)
        raw_pred, proto = res[:2]
        # Use model head's nm to align det mask coeffs
        pred = non_max_suppression(raw_pred, conf_thres, iou_thres, None, False, max_det=1000, nm=nm_head)

        # Process detections and masks
        for i, det in enumerate(pred):
            im0 = im0s.copy()
            annotator = Annotator(im0, line_width=3, example=str(names))
            detections = []
            if len(det) and proto is not None:
                # Select per-image proto and normalize to CHW tensor expected by process_mask
                p = proto
                # Unwrap nested lists/tuples to a single tensor/ndarray
                if isinstance(p, (list, tuple)):
                    # Prefer per-image index if batch-like
                    p = p[i] if len(p) > i else p[0]
                    # Some runtimes may still wrap once more
                    while isinstance(p, (list, tuple)):
                        p = p[i] if len(p) > i else p[0]

                # Normalize proto to CHW with K=nm_head
                if torch.is_tensor(p):
                    t = p
                    # select batch slice if present
                    if t.dim() >= 4:
                        t = t[i] if t.shape[0] > 1 else t.squeeze(0)
                    sizes = list(t.shape)
                    if t.dim() == 3:
                        proto_i = t
                    else:
                        # find axis with size == nm_dynamic
                        k_axes = [ax for ax, s in enumerate(sizes) if s == nm_head]
                        if not k_axes:
                            # fallback: try known defaults
                            k_axes = [ax for ax, s in enumerate(sizes) if s in (nm_head, 32, 38)]
                        if not k_axes:
                            raise ValueError(f"Unsupported proto tensor shape: {tuple(p.shape)}")
                        k_ax = k_axes[0]
                        remaining = [ax for ax in range(len(sizes)) if ax != k_ax]
                        # choose H/W as two largest remaining dims
                        rem_sorted = sorted(remaining, key=lambda ax: sizes[ax], reverse=True)
                        if len(rem_sorted) < 2:
                            raise ValueError(f"Cannot resolve H/W axes from proto shape: {tuple(p.shape)}")
                        h_ax, w_ax = rem_sorted[:2]
                        perm = [k_ax, h_ax, w_ax] + [ax for ax in remaining if ax != k_ax]
                        t = t.permute(*perm).contiguous()
                        while t.dim() > 3:
                            t = t.select(dim=3, index=0)
                        proto_i = t
                elif isinstance(p, (list, tuple)):
                    proto_i = p[i]
                    if torch.is_tensor(proto_i) and proto_i.dim() == 4:
                        proto_i = proto_i[i]
                else:
                    raise TypeError("Unsupported proto type")
                # Ensure proto_i is CHW with K = number of mask coefficients
                if proto_i.dim() != 3:
                    raise ValueError(f"Unsupported proto_i shape: {tuple(proto_i.shape)}")
                coeff_dim = nm_head
                if proto_i.shape[0] != coeff_dim:
                    if proto_i.shape[1] == coeff_dim:
                        proto_i = proto_i.permute(1, 0, 2).contiguous()
                    elif proto_i.shape[2] == coeff_dim:
                        proto_i = proto_i.permute(2, 0, 1).contiguous()
                    else:
                        raise ValueError(f"Proto/mask coeff mismatch: proto {tuple(proto_i.shape)}, coeff_dim {coeff_dim}")
                masks = process_mask(proto_i, det[:, 6:], det[:, :4], im_tensor.shape[2:], upsample=True)
                det[:, :4] = scale_boxes(im_tensor.shape[2:], det[:, :4], im0.shape).round()
                
                # Use random colors for each mask
                mask_colors = [(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)) for _ in range(len(det))]
                
                annotator.masks(
                    masks,
                    colors=mask_colors,
                    im_gpu=im_tensor[i]
                )
                # Build detection records
                detections = [
                    {"box": xyxy, "conf": float(conf), "class": int(cls)}
                    for *xyxy, conf, cls in det[:, :6].tolist()
                ]
            # Convert to PIL Image
            im0 = annotator.result()
            
            # Calculate void fraction (sum of mask areas / image area)
            void_fraction = 0.0
            if len(det) > 0 and len(masks) > 0:
                 # masks shape: [N, H, W]
                 combined_mask = torch.any(masks > 0.5, dim=0)
                 void_fraction = combined_mask.sum().item() / (combined_mask.shape[0] * combined_mask.shape[1])

            pil_img = Image.fromarray(im0[..., ::-1])
            return pil_img, detections, void_fraction

    return None, [], 0.0
