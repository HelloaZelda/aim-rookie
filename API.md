# aim-rookie HTTP API

This API exports vision results only. It does not expose any movement/actuation endpoints.

Default listen: `http://127.0.0.1:8790` (when `--serve` is enabled)

## 1. Start

```powershell
cd c:\Project-AI\aim-rookie
.\.venv\Scripts\python core_yolo_minimal.py --device auto --serve --listen 0.0.0.0 --port 8790
```

## 2. Endpoints

### `GET /api/status`

Returns runtime status + current config + last error.

Response shape:
- `ok`: boolean
- `status`:
  - `fps`: float
  - `device`: string (e.g. `cuda:0` or `cpu`)
  - `half`: boolean
- `config`: object (values last posted to `/api/config`)
- `closest`: same as `/api/dxdy`
- `target_hint`: last value posted to `/api/target_hint`
- `error`: string or null

Example:
```bash
curl http://127.0.0.1:8790/api/status
```

### `GET /api/dxdy`

Minimal endpoint for controller integration: closest target `dx/dy` relative to the current frame center.

Response:
- `ok`: boolean
- `found`: boolean
- `dx`: float, pixels. Right is positive.
- `dy`: float, pixels. Down is positive.
- `distance`: float, pixels (Euclidean distance from center)
- `ts`: float, unix timestamp (seconds)

Example:
```bash
curl http://127.0.0.1:8790/api/dxdy
```

### `GET /api/detections`

Returns latest (possibly truncated) detection items.

Response:
- `ok`: boolean
- `ts`: float, unix timestamp
- `items`: array of:
  - `xyxy`: `[x1, y1, x2, y2]` (pixels)
  - `center`: `[cx, cy]` (pixels)
  - `conf`: float (if available)
  - `cls`: int (if available)

Example:
```bash
curl http://127.0.0.1:8790/api/detections
```

### `POST /api/config`

Updates vision/runtime parameters (hot-reloaded by the main loop).

Accepted fields (all optional):
- `capture_size`: int (center-square capture size, rounded to 32)
- `detect_range`: int (px, filters which boxes count for closest selection)
- `aim_range`: int (px, highlight threshold)
- `conf`: float (0..1)
- `imgsz`: int (rounded to 32)
- `max_det`: int
- `infer_interval`: int (>=1)

Example:
```bash
curl -X POST http://127.0.0.1:8790/api/config \
  -H "Content-Type: application/json" \
  -d "{\"infer_interval\":2,\"conf\":0.45,\"imgsz\":256}"
```

### `POST /api/target_hint`

Optional debug-only hint marker. Draws a cross at `center + (dx, dy)`.

Request JSON:
- `dx`: float (pixels)
- `dy`: float (pixels)

Example:
```bash
curl -X POST http://127.0.0.1:8790/api/target_hint \
  -H "Content-Type: application/json" \
  -d "{\"dx\":30,\"dy\":-15}"
```

## 3. Notes

- The closest target is computed from YOLO boxes whose center is within `detect_range` of the frame center.
- `dx/dy` are relative to the frame center, not screen coordinates.

