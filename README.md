# Bubble Detection Using YOLO Web App

A web app to detect/segment and track bubbles in images/videos using YOLOv5/YOLOv7. The frontend (React + Vite) uploads media and displays annotated results; the backend (FastAPI + Python) runs inference and returns annotated outputs.

## Quickstart (Frontend)
1) Install Node.js (includes npm): download from `https://nodejs.org` (LTS recommended) and enable local scripts.
```
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```
2) Install deps and run dev server:
```
npm install
npm run dev
```
The dev server prints the local URL (typically `http://localhost:5173`).

## Quickstart (Backend)
1) Python 3.10+ is recommended.
2) Create and activate a virtual environment named `yolo_env`:
```
python -m venv yolo_env
# Windows
yolo_env\Scripts\activate
# macOS/Linux
source yolo_env/bin/activate
```
3) Install backend requirements:
```
pip install -U pip setuptools wheel
pip install -r src/backend/requirements.txt
```
4) Run the FastAPI server:
```
cd src/backend
python app.py
```
The backend starts at `http://127.0.0.1:8000`.

## Weights
- Download the weights archive from [Sciebo](https://rwth-aachen.sciebo.de/s/EcFKAzCkxNfamWa).
- Extract it into `src/backend` so the final structure is `src/backend/weights/...`.

## Notes
- Configure the frontend to point to your backend via `VITE_API_URL` in an `.env` file if needed (default is often `http://127.0.0.1:8000`).
- Large models may take time on first run; ensure CPU/GPU drivers are set up if using CUDA-enabled PyTorch.

## (Optional) Enable NVIDIA GPU on Windows
If you have an NVIDIA GPU and want to accelerate inference:

1) Verify GPU and driver
```powershell
nvidia-smi
```
You should see your GPU and a CUDA version (e.g., 12.x).

2) Activate the Python venv
```powershell
cd path\to\bubble_yolo_webapp
yolo_env\Scripts\Activate.ps1
```

3) Install CUDA-enabled PyTorch (CUDA 12.x)
```powershell
py -m pip install --upgrade pip
py -m pip uninstall -y torch torchvision torchaudio
py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

4) Verify CUDA
```powershell
python -c "import torch;print('CUDA?', torch.cuda.is_available());print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
```
Expect `CUDA? True` and your GPU name.

5) Install remaining backend deps
```powershell
py -m pip install -r src/backend/requirements.txt
```
If this reinstalled CPU-only torch, repeat Step 3 to reinstall the CUDA wheel.

6) Run the backend (should print `Device: cuda:0`)
```powershell
cd src/backend
python app.py
```

## Once installed
# Activate Front End

npm run dev

# Activate the backend

yolo_env\Scripts\activate
cd src/backend
python app.py