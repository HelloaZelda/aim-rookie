# aim-rookie

Minimal YOLO detection loop extracted from RookieAI, with:
- Center-screen capture
- Closest-target selection (to frame center)
- Optional HTTP API exporting `dx/dy`
- OpenCV control panel (trackbars) for runtime tuning

This project exports vision results only. It does not perform any actuation/injection.

## 1. Setup

```powershell
cd c:\Project-AI\aim-rookie
python -m venv .venv
.\.venv\Scripts\python -m pip install -U pip
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## 2. Run (Window + Control Panel)

```powershell
.\.venv\Scripts\python core_yolo_minimal.py --model yolov8n.pt --device auto
```

Notes:
- `--device auto` will use `cuda:0` if available, otherwise `cpu`.
- Control panel window name: `Control Panel`
- Video window name: `RookieAI Core YOLO`

## 3. Run With HTTP API

Start server:

```powershell
.\.venv\Scripts\python core_yolo_minimal.py --device auto --serve --listen 0.0.0.0 --port 8790
```

Fetch closest `dx/dy`:

```powershell
curl http://127.0.0.1:8790/api/dxdy
```

API details are in `aim-rookie/API.md`.

## 4. Performance Tips

- If "stutters when detections appear", reduce drawing workload:
  - `DrawText=0`
  - `DrawLines=0`
  - `DrawMax=5..10`
- Reduce inference cost:
  - smaller `Imgsz` (e.g. 224/192)
  - increase `InferInt` (e.g. 2 => infer every 2 frames)
  - raise `Conf x100` to reduce candidate boxes
- Use NVIDIA CUDA torch build if you have an RTX GPU (check `torch.cuda.is_available()`).

## 5. Key Controls

- Quit: `q` or `Esc`

