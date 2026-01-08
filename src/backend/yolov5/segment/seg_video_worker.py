import os
import sys
import json
import tempfile
from pathlib import Path

FILE = Path(__file__).resolve()
# Ensure backend root on sys.path so 'import yolov5' works
BACKEND_ROOT = FILE.parents[2]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from yolov5.segment.infer_yolov5seg_video import infer_yolov5seg_video  # noqa: E402


def cancel_file_path(token: str) -> str:
    return os.path.join(tempfile.gettempdir(), f"video_cancel_{token}.flag")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--conf', type=float, default=0.5)
    parser.add_argument('--iou', type=float, default=0.45)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--cancelToken', default=None)
    parser.add_argument('--meta', required=True)
    args = parser.parse_args()

    def cancel_check():
        return bool(args.cancelToken) and os.path.exists(cancel_file_path(args.cancelToken))

    frames = infer_yolov5seg_video(
        weights=args.weights,
        data=args.data,
        video_path=args.input,
        output_path=args.output,
        imgsz=args.imgsz,
        conf_thres=args.conf,
        iou_thres=args.iou,
        device=args.device,
        cancel_check=cancel_check,
    )
    # Merge tracking meta if available
    meta_out = {'frameCount': int(frames)}
    try:
        with open(args.output + '.meta.json', 'r', encoding='utf-8') as f:
            more = json.load(f)
            meta_out.update({
                'uniqueTracks': int(more.get('uniqueTracks', 0)),
                'confAvg': float(more.get('confAvg', 0.0)),
                'confMin': float(more.get('confMin', 0.0)),
                'confMax': float(more.get('confMax', 0.0)),
                'voidFractionAvg': float(more.get('voidFractionAvg', 0.0)),
                'meanVelocityY': float(more.get('meanVelocityY', 0.0)),
                'videoWidth': int(more.get('videoWidth', 0)),
                'videoHeight': int(more.get('videoHeight', 0)),
                'histogram': more.get('histogram', None),
                'tracks': more.get('tracks', []),
            })
    except Exception:
        pass
    with open(args.meta, 'w', encoding='utf-8') as f:
        json.dump(meta_out, f)


if __name__ == '__main__':
    main()


