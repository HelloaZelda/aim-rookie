import argparse
import json
import platform
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import sqrt
from urllib.parse import urlparse

import cv2
import mss
import numpy as np
import torch
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Minimal YOLO core extracted from RookieAI."
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Path to YOLO model file (.pt/.engine/.onnx).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="Confidence threshold.",
    )
    parser.add_argument(
        "--target-class",
        default="ALL",
        help='Target class id, or "ALL". Example: 0',
    )
    parser.add_argument(
        "--capture-size",
        type=int,
        default=320,
        help="Centered square capture size.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=224,
        help="YOLO inference size. Smaller is faster on CPU.",
    )
    parser.add_argument(
        "--max-det",
        type=int,
        default=20,
        help="Maximum detections per frame.",
    )
    parser.add_argument(
        "--infer-interval",
        type=int,
        default=1,
        help="Run inference every N frames (1 means every frame).",
    )
    parser.add_argument(
        "--aim-range",
        type=int,
        default=100,
        help="Highlight closest target only when within this range.",
    )
    parser.add_argument(
        "--detect-range",
        type=int,
        default=160,
        help="Only consider detections whose center is within this range from screen center.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help='Inference device. Examples: "auto", "cpu", "0", "cuda:0".',
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Serve latest detections over HTTP API (no actuation commands).",
    )
    parser.add_argument(
        "--listen",
        default="127.0.0.1",
        help="HTTP listen host (when --serve).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8790,
        help="HTTP listen port (when --serve).",
    )
    parser.add_argument(
        "--topmost",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Make OpenCV windows always-on-top (Windows best-effort). Default: enabled.",
    )
    parser.add_argument(
        "--topmost-interval-ms",
        type=int,
        default=1000,
        help="Re-apply topmost every N ms (avoid per-frame stutter).",
    )
    return parser.parse_args()


def parse_target_class(target_class):
    if str(target_class).upper() == "ALL":
        return None
    try:
        return [int(target_class)]
    except ValueError:
        return None


def build_capture_region(sct, capture_size):
    monitor = sct.monitors[1]
    width = monitor["width"]
    height = monitor["height"]
    left = monitor["left"] + (width - capture_size) // 2
    top = monitor["top"] + (height - capture_size) // 2
    return {
        "top": top,
        "left": left,
        "width": capture_size,
        "height": capture_size,
    }


def filter_and_pick_closest(boxes_xyxy, frame_center, detect_range):
    if len(boxes_xyxy) == 0:
        return np.empty((0, 4), dtype=np.float32), [], None, None

    filtered_boxes = []
    filtered_distances = []
    for box in boxes_xyxy:
        x1, y1, x2, y2 = box
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        distance = sqrt((center_x - frame_center[0]) ** 2 + (center_y - frame_center[1]) ** 2)
        if distance <= detect_range:
            filtered_boxes.append([x1, y1, x2, y2])
            filtered_distances.append(distance)

    if not filtered_boxes:
        return np.empty((0, 4), dtype=np.float32), [], None, None

    filtered_boxes_np = np.array(filtered_boxes, dtype=np.float32)
    min_idx = int(np.argmin(filtered_distances))
    return (
        filtered_boxes_np,
        filtered_distances,
        filtered_boxes_np[min_idx],
        filtered_distances[min_idx],
    )


def draw_overlay(
    frame,
    boxes_xyxy,
    frame_center,
    distances,
    closest_box,
    closest_distance,
    aim_range,
    detect_range,
    draw_max,
    draw_text,
    draw_lines,
    target_hint,
):
    # Detection range circle (boxes outside this circle are ignored in logic).
    cv2.circle(
        frame,
        (int(frame_center[0]), int(frame_center[1])),
        detect_range,
        (50, 180, 255),
        1,
    )

    # Aim range circle (closest target highlight threshold).
    cv2.circle(
        frame,
        (int(frame_center[0]), int(frame_center[1])),
        aim_range,
        (173, 216, 230),
        1,
    )

    n = min(len(boxes_xyxy), int(draw_max))
    for i in range(n):
        box = boxes_xyxy[i]
        x1, y1, x2, y2 = box
        box_center = (int((x1 + x2) / 2), int((y1 + y2) / 2))

        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 0), 2)
        cv2.circle(frame, box_center, 4, (0, 0, 255), -1)
        if draw_lines:
            cv2.line(
                frame,
                box_center,
                (int(frame_center[0]), int(frame_center[1])),
                (255, 255, 0),
                1,
            )
        if draw_text:
            cv2.putText(
                frame,
                f"{distances[i]:.1f}px",
                (int(x1), int(y1) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 0, 0),
                1,
            )

    if closest_box is not None and closest_distance is not None and closest_distance < aim_range:
        x1, y1, x2, y2 = closest_box
        box_center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
        cv2.circle(frame, box_center, 5, (0, 255, 0), -1)
        cv2.line(
            frame,
            box_center,
            (int(frame_center[0]), int(frame_center[1])),
            (255, 0, 0),
            2,
        )

    # External target hint marker (relative dx/dy from center).
    if isinstance(target_hint, dict) and target_hint.get("ts", 0) > 0:
        try:
            dx = float(target_hint.get("dx", 0.0))
            dy = float(target_hint.get("dy", 0.0))
            px = int(frame_center[0] + dx)
            py = int(frame_center[1] + dy)
            px = max(0, min(frame.shape[1] - 1, px))
            py = max(0, min(frame.shape[0] - 1, py))
            cv2.drawMarker(frame, (px, py), (255, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=18, thickness=2)
        except Exception:
            pass


def _noop(_value):
    return None


def create_control_panel(
    capture_size,
    detect_range,
    aim_range,
    conf,
    imgsz,
    max_det,
    infer_interval,
):
    cv2.namedWindow("Control Panel", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Control Panel", 520, 300)
    cv2.createTrackbar("CaptureSize", "Control Panel", capture_size, 800, _noop)
    cv2.createTrackbar("DetectRange", "Control Panel", detect_range, 500, _noop)
    cv2.createTrackbar("AimRange", "Control Panel", aim_range, 500, _noop)
    cv2.createTrackbar("Conf x100", "Control Panel", int(conf * 100), 100, _noop)
    cv2.createTrackbar("Imgsz", "Control Panel", imgsz, 1280, _noop)
    cv2.createTrackbar("MaxDet", "Control Panel", max_det, 200, _noop)
    cv2.createTrackbar("InferInt", "Control Panel", infer_interval, 10, _noop)
    cv2.createTrackbar("DrawMax", "Control Panel", 20, 200, _noop)
    cv2.createTrackbar("DrawText", "Control Panel", 0, 1, _noop)
    cv2.createTrackbar("DrawLines", "Control Panel", 1, 1, _noop)
    cv2.createTrackbar("ApiMax", "Control Panel", 30, 200, _noop)
    cv2.createTrackbar("Profile", "Control Panel", 0, 1, _noop)


def set_window_topmost(window_name: str, topmost: bool) -> None:
    # Best-effort: only supported on Windows, no extra deps.
    if platform.system().lower() != "windows":
        return
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)

        FindWindowW = user32.FindWindowW
        FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
        FindWindowW.restype = wintypes.HWND

        SetWindowPos = user32.SetWindowPos
        SetWindowPos.argtypes = [
            wintypes.HWND,
            wintypes.HWND,
            wintypes.INT,
            wintypes.INT,
            wintypes.INT,
            wintypes.INT,
            wintypes.UINT,
        ]
        SetWindowPos.restype = wintypes.BOOL

        HWND_TOPMOST = wintypes.HWND(-1)
        HWND_NOTOPMOST = wintypes.HWND(-2)
        SWP_NOMOVE = 0x0002
        SWP_NOSIZE = 0x0001
        SWP_NOACTIVATE = 0x0010
        flags = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE

        hwnd = FindWindowW(None, window_name)
        if not hwnd:
            return
        SetWindowPos(hwnd, HWND_TOPMOST if topmost else HWND_NOTOPMOST, 0, 0, 0, 0, flags)
    except Exception:
        return


def read_control_panel():
    capture_size = cv2.getTrackbarPos("CaptureSize", "Control Panel")
    detect_range = cv2.getTrackbarPos("DetectRange", "Control Panel")
    aim_range = cv2.getTrackbarPos("AimRange", "Control Panel")
    conf = cv2.getTrackbarPos("Conf x100", "Control Panel") / 100.0
    imgsz = cv2.getTrackbarPos("Imgsz", "Control Panel")
    max_det = cv2.getTrackbarPos("MaxDet", "Control Panel")
    infer_interval = cv2.getTrackbarPos("InferInt", "Control Panel")
    draw_max = cv2.getTrackbarPos("DrawMax", "Control Panel")
    draw_text = cv2.getTrackbarPos("DrawText", "Control Panel")
    draw_lines = cv2.getTrackbarPos("DrawLines", "Control Panel")
    api_max = cv2.getTrackbarPos("ApiMax", "Control Panel")
    profile = cv2.getTrackbarPos("Profile", "Control Panel")

    # Clamp and normalize runtime values.
    capture_size = max(160, (capture_size // 32) * 32)
    detect_range = max(1, detect_range)
    aim_range = max(1, aim_range)
    conf = min(max(conf, 0.01), 0.99)
    imgsz = max(160, (imgsz // 32) * 32)
    max_det = max(1, max_det)
    infer_interval = max(1, infer_interval)
    draw_max = max(0, draw_max)
    draw_text = bool(draw_text)
    draw_lines = bool(draw_lines)
    api_max = max(0, api_max)
    profile = bool(profile)

    return (
        capture_size,
        detect_range,
        aim_range,
        conf,
        imgsz,
        max_det,
        infer_interval,
        draw_max,
        draw_text,
        draw_lines,
        api_max,
        profile,
    )


class SharedState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.status: dict = {}
        self.detections: dict = {"ok": True, "items": [], "ts": time.time()}
        # Closest target summary (relative dx/dy from frame center in pixels).
        self.closest: dict = {"ok": True, "found": False, "dx": 0.0, "dy": 0.0, "distance": 0.0, "ts": 0.0}
        self.config: dict = {}
        # Optional hint coming from external controller: relative (dx, dy) in pixels from frame center.
        self.target_hint: dict = {"ok": True, "dx": 0.0, "dy": 0.0, "ts": 0.0}
        self.last_error: str | None = None


def start_http_api(host: str, port: int, shared: SharedState) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        server_version = "aim-rookie/1.0"

        def log_message(self, _fmt: str, *_args: object) -> None:
            return

        def _json(self, code: int, obj: dict) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            with shared.lock:
                if path == "/api/status":
                    payload = {
                        "ok": True,
                        "status": shared.status,
                        "config": shared.config,
                        "target_hint": shared.target_hint,
                        "closest": shared.closest,
                        "error": shared.last_error,
                    }
                    self._json(200, payload)
                    return
                if path == "/api/detections":
                    self._json(200, shared.detections)
                    return
                if path == "/api/dxdy":
                    # Minimal endpoint: dx/dy of closest target (pixels relative to frame center).
                    self._json(200, shared.closest)
                    return
            self._json(404, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path not in {"/api/config", "/api/target_hint"}:
                self._json(404, {"ok": False, "error": "not found"})
                return

            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._json(400, {"ok": False, "error": "invalid content-length"})
                return

            raw = self.rfile.read(n) if n > 0 else b"{}"
            try:
                obj = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._json(400, {"ok": False, "error": "invalid json"})
                return
            if not isinstance(obj, dict):
                self._json(400, {"ok": False, "error": "json must be object"})
                return

            if path == "/api/config":
                # This endpoint adjusts vision/runtime parameters only.
                with shared.lock:
                    shared.config.update(obj)
                self._json(200, {"ok": True})
                return

            # /api/target_hint: accept relative dx/dy (pixels) for visualization/debug only.
            try:
                dx = float(obj.get("dx", 0.0))
                dy = float(obj.get("dy", 0.0))
            except Exception:
                self._json(400, {"ok": False, "error": "dx/dy must be numbers"})
                return
            with shared.lock:
                shared.target_hint = {"ok": True, "dx": dx, "dy": dy, "ts": time.time()}
            self._json(200, {"ok": True})

    httpd = ThreadingHTTPServer((host, port), Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd


def run():
    args = parse_args()
    classes = parse_target_class(args.target_class)
    if args.device == "auto":
        resolved_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        resolved_device = args.device

    model = YOLO(args.model)
    if str(resolved_device).lower().startswith("cuda"):
        torch.backends.cudnn.benchmark = True

    # Warmup once to reduce first-frame latency.
    warmup = np.zeros((args.capture_size, args.capture_size, 3), dtype=np.uint8)
    warmup_kwargs = {
        "conf": args.conf,
        "imgsz": args.imgsz,
        "max_det": args.max_det,
        "device": resolved_device,
    }
    model.predict(warmup, **warmup_kwargs)

    last_time = time.time()
    fps = 0.0

    use_half = False
    device_str = str(resolved_device).lower()
    if device_str.startswith("cuda") or device_str.isdigit():
        use_half = True
    print(f"[INFO] device={resolved_device}, half={use_half}, imgsz={args.imgsz}")

    frame_index = 0
    cached_boxes_xyxy = np.empty((0, 4), dtype=np.float32)
    cached_closest_box = None
    cached_closest_distance = None
    cached_distances = []

    capture_size = max(160, (args.capture_size // 32) * 32)
    detect_range = max(1, args.detect_range)
    aim_range = max(1, args.aim_range)
    conf = min(max(args.conf, 0.01), 0.99)
    imgsz = max(160, (args.imgsz // 32) * 32)
    max_det = max(1, args.max_det)
    infer_interval = max(1, args.infer_interval)

    create_control_panel(
        capture_size,
        detect_range,
        aim_range,
        conf,
        imgsz,
        max_det,
        infer_interval,
    )

    shared = SharedState()
    httpd: ThreadingHTTPServer | None = None
    if args.serve:
        httpd = start_http_api(args.listen, args.port, shared)
        print(f"[INFO] HTTP API listening on http://{args.listen}:{args.port}")

    with mss.mss() as sct:
        region = build_capture_region(sct, capture_size)
        last_topmost_ts = 0.0
        last_profile = {"cap_ms": 0.0, "infer_ms": 0.0, "post_ms": 0.0, "draw_ms": 0.0}
        while True:
            (
                new_capture_size,
                detect_range,
                aim_range,
                conf,
                imgsz,
                max_det,
                infer_interval,
                draw_max,
                draw_text,
                draw_lines,
                api_max,
                profile,
            ) = read_control_panel()

            # Apply API-driven config overrides (vision/runtime only).
            with shared.lock:
                cfg = dict(shared.config)
            if "capture_size" in cfg:
                try:
                    new_capture_size = int(cfg["capture_size"])
                except Exception:
                    pass
            if "detect_range" in cfg:
                try:
                    detect_range = int(cfg["detect_range"])
                except Exception:
                    pass
            if "aim_range" in cfg:
                try:
                    aim_range = int(cfg["aim_range"])
                except Exception:
                    pass
            if "conf" in cfg:
                try:
                    conf = float(cfg["conf"])
                except Exception:
                    pass
            if "imgsz" in cfg:
                try:
                    imgsz = int(cfg["imgsz"])
                except Exception:
                    pass
            if "max_det" in cfg:
                try:
                    max_det = int(cfg["max_det"])
                except Exception:
                    pass
            if "infer_interval" in cfg:
                try:
                    infer_interval = int(cfg["infer_interval"])
                except Exception:
                    pass

            # Re-clamp after overrides.
            new_capture_size = max(160, (int(new_capture_size) // 32) * 32)
            detect_range = max(1, int(detect_range))
            aim_range = max(1, int(aim_range))
            conf = min(max(float(conf), 0.01), 0.99)
            imgsz = max(160, (int(imgsz) // 32) * 32)
            max_det = max(1, int(max_det))
            infer_interval = max(1, int(infer_interval))

            if new_capture_size != capture_size:
                capture_size = new_capture_size
                region = build_capture_region(sct, capture_size)
                cached_boxes_xyxy = np.empty((0, 4), dtype=np.float32)
                cached_closest_box = None
                cached_closest_distance = None
                cached_distances = []

            shot = np.array(sct.grab(region))
            frame = shot[:, :, :3].copy()

            frame_h, frame_w = frame.shape[:2]
            frame_center = (frame_w / 2, frame_h / 2)
            frame_index += 1

            should_infer = (frame_index % infer_interval) == 0
            if should_infer:
                predict_kwargs = {
                    "save": False,
                    "verbose": False,
                    "save_txt": False,
                    "conf": conf,
                    "classes": classes,
                    "half": use_half,
                    "imgsz": imgsz,
                    "max_det": max_det,
                    "device": resolved_device,
                }

                raw_boxes_xyxy = np.empty((0, 4), dtype=np.float32)
                raw_items: list[dict] = []
                try:
                    t0 = time.perf_counter()
                    results = model.predict(frame, **predict_kwargs)
                    t1 = time.perf_counter()
                    boxes = results[0].boxes
                    if boxes is not None and boxes.xyxy is not None and len(boxes) > 0:
                        # Avoid copying all boxes to CPU when many detections exist.
                        xyxy_t = boxes.xyxy  # torch.Tensor on model device
                        conf_t = boxes.conf if boxes.conf is not None else None
                        cls_t = boxes.cls if boxes.cls is not None else None

                        # Distance-to-center on device for closest selection.
                        fc = torch.tensor([frame_center[0], frame_center[1]], device=xyxy_t.device, dtype=xyxy_t.dtype)
                        centers = (xyxy_t[:, 0:2] + xyxy_t[:, 2:4]) * 0.5
                        d2 = ((centers - fc) ** 2).sum(dim=1)

                        # Filter by detect_range for "closest" decision.
                        dr = float(detect_range)
                        keep = d2 <= (dr * dr)
                        if bool(keep.any()):
                            d2_keep = d2.masked_fill(~keep, float("inf"))
                            closest_idx = int(torch.argmin(d2_keep).item())
                            closest_box = xyxy_t[closest_idx].detach().float().cpu().numpy()
                            closest_distance = float(torch.sqrt(d2[closest_idx]).item())
                            # dx/dy relative to frame center (pixels).
                            cc = centers[closest_idx]
                            closest_dx = float((cc[0] - fc[0]).item())
                            closest_dy = float((cc[1] - fc[1]).item())
                        else:
                            closest_box = None
                            closest_distance = None
                            closest_dx = 0.0
                            closest_dy = 0.0

                        # For overlay + API: only take first K boxes to reduce sync cost.
                        k_draw = int(min(max(draw_max, 0), xyxy_t.shape[0]))
                        if k_draw > 0:
                            xyxy_draw = xyxy_t[:k_draw].detach().float().cpu().numpy()
                            # Distances for drawn boxes (CPU) for optional text.
                            dx = (xyxy_draw[:, 0] + xyxy_draw[:, 2]) * 0.5 - frame_center[0]
                            dy = (xyxy_draw[:, 1] + xyxy_draw[:, 3]) * 0.5 - frame_center[1]
                            dist_draw = np.sqrt(dx * dx + dy * dy).tolist()
                        else:
                            xyxy_draw = np.empty((0, 4), dtype=np.float32)
                            dist_draw = []

                        raw_boxes_xyxy = xyxy_draw.astype(np.float32, copy=False)
                        cached_boxes_xyxy = raw_boxes_xyxy
                        cached_distances = dist_draw
                        cached_closest_box = closest_box
                        cached_closest_distance = closest_distance

                        k_api = int(min(max(api_max, 0), xyxy_t.shape[0]))
                        if k_api > 0:
                            xyxy_api = xyxy_t[:k_api].detach().float().cpu().numpy()
                            conf_api = conf_t[:k_api].detach().float().cpu().numpy() if conf_t is not None else None
                            cls_api = cls_t[:k_api].detach().cpu().numpy() if cls_t is not None else None
                            for i in range(len(xyxy_api)):
                                x1, y1, x2, y2 = (float(v) for v in xyxy_api[i])
                                cx = (x1 + x2) / 2.0
                                cy = (y1 + y2) / 2.0
                                item = {"xyxy": [x1, y1, x2, y2], "center": [cx, cy]}
                                if conf_api is not None:
                                    item["conf"] = float(conf_api[i])
                                if cls_api is not None:
                                    item["cls"] = int(cls_api[i])
                                raw_items.append(item)
                        with shared.lock:
                            shared.closest = {
                                "ok": True,
                                "found": closest_box is not None,
                                "dx": float(closest_dx),
                                "dy": float(closest_dy),
                                "distance": float(closest_distance or 0.0),
                                "ts": time.time(),
                            }
                    else:
                        with shared.lock:
                            shared.closest = {
                                "ok": True,
                                "found": False,
                                "dx": 0.0,
                                "dy": 0.0,
                                "distance": 0.0,
                                "ts": time.time(),
                            }
                    with shared.lock:
                        shared.last_error = None
                    t2 = time.perf_counter()
                    if profile:
                        last_profile["infer_ms"] = (t1 - t0) * 1000.0
                        last_profile["post_ms"] = (t2 - t1) * 1000.0
                except Exception as exc:
                    with shared.lock:
                        shared.last_error = str(exc)
                        shared.closest = {
                            "ok": False,
                            "found": False,
                            "dx": 0.0,
                            "dy": 0.0,
                            "distance": 0.0,
                            "ts": time.time(),
                        }

                with shared.lock:
                    shared.detections = {"ok": True, "ts": time.time(), "items": raw_items}

            t_draw0 = time.perf_counter() if profile else 0.0
            draw_overlay(
                frame,
                cached_boxes_xyxy,
                frame_center,
                cached_distances,
                cached_closest_box,
                cached_closest_distance,
                aim_range,
                detect_range,
                draw_max,
                draw_text,
                draw_lines,
                shared.target_hint,
            )
            if profile:
                last_profile["draw_ms"] = (time.perf_counter() - t_draw0) * 1000.0

            now = time.time()
            dt = now - last_time
            last_time = now
            if dt > 0:
                fps = 0.85 * fps + 0.15 * (1.0 / dt)

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (50, 255, 50),
                2,
            )
            cv2.putText(
                frame,
                f"cap={capture_size} detect={detect_range} aim={aim_range} conf={conf:.2f} imgsz={imgsz} max_det={max_det} int={infer_interval}",
                (10, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (230, 230, 230),
                1,
            )
            if profile:
                cv2.putText(
                    frame,
                    f"infer={last_profile['infer_ms']:.1f}ms post={last_profile['post_ms']:.1f}ms draw={last_profile['draw_ms']:.1f}ms",
                    (10, 62),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (230, 230, 230),
                    1,
                )

            with shared.lock:
                shared.status = {
                    "fps": float(fps),
                    "device": resolved_device,
                    "half": bool(use_half),
                }

            cv2.imshow("RookieAI Core YOLO", frame)
            if args.topmost:
                now_ts = time.time()
                if (now_ts - last_topmost_ts) * 1000.0 >= max(100, args.topmost_interval_ms):
                    set_window_topmost("RookieAI Core YOLO", True)
                    set_window_topmost("Control Panel", True)
                    last_topmost_ts = now_ts

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break

    if httpd:
        httpd.shutdown()
        httpd.server_close()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
