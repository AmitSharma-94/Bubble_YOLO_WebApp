import os
import sys
import json
from pathlib import Path
from io import BytesIO

from PIL import Image  # type: ignore

FILE = Path(__file__).resolve()
# Ensure project backend root (parent of 'yolov5') is on sys.path so 'import yolov5' works
BACKEND_ROOT = FILE.parents[2]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from yolov5.segment.infer_yolov5seg import infer_yolov5seg  # noqa: E402


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--image', required=True)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--conf', type=float, default=0.5)
    parser.add_argument('--iou', type=float, default=0.45)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    pil_img, detections, void_fraction = infer_yolov5seg(
        weights=args.weights,
        data=args.data,
        image_path=args.image,
        imgsz=args.imgsz,
        conf_thres=args.conf,
        iou_thres=args.iou,
        device=args.device,
    )
    if pil_img is None:
        raise RuntimeError('Segmentation failed')

    buf = BytesIO()
    pil_img.save(buf, format='PNG')
    img_b64 = buf.getvalue()
    import base64
    out = {
        'image': 'data:image/png;base64,' + base64.b64encode(img_b64).decode('utf-8'),
        'detections': detections,
        'void_fraction': void_fraction,
    }
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(out, f)


if __name__ == '__main__':
    main()


