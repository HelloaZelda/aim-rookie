from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Test connectivity from aim-rookie to km-mitm HTTP API.")
    p.add_argument("--url", default="http://127.0.0.1:8787", help="Base URL of km-mitm, e.g. http://<ip>:8787")
    p.add_argument("--api-key", default="", help="km-mitm control.api_key (optional)")
    p.add_argument("--timeout", type=float, default=2.0, help="HTTP timeout seconds")
    p.add_argument("--set-mode", choices=["", "auto", "passthrough"], default="", help="Optional: set mode")
    p.add_argument("--stop", action="store_true", help="Optional: send stop command")
    return p.parse_args()


def _http_json(url: str, method: str, timeout: float, api_key: str = "", body_obj: dict | None = None):
    headers = {"Accept": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key

    data = None
    if body_obj is not None:
        data = json.dumps(body_obj).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, method=method, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return resp.status, json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            payload = {"_raw": raw.decode("utf-8", errors="replace")}
        return e.code, payload


def main() -> int:
    args = parse_args()
    base = args.url.rstrip("/")

    code, payload = _http_json(f"{base}/api/status", "GET", timeout=args.timeout, api_key=args.api_key)
    if code != 200 or not payload.get("ok"):
        print(f"[FAIL] GET /api/status -> {code} {payload}")
        return 2
    print(f"[OK] GET /api/status -> mode={payload.get('status', {}).get('mode')}")

    if args.set_mode:
        body = {"cmd": "set_mode", "mode": args.set_mode}
        code, payload = _http_json(f"{base}/api/command", "POST", timeout=args.timeout, api_key=args.api_key, body_obj=body)
        if code != 200 or not payload.get("ok"):
            print(f"[FAIL] POST /api/command set_mode -> {code} {payload}")
            return 3
        print(f"[OK] POST /api/command set_mode -> {payload}")

    if args.stop:
        body = {"cmd": "stop"}
        code, payload = _http_json(f"{base}/api/command", "POST", timeout=args.timeout, api_key=args.api_key, body_obj=body)
        if code != 200 or not payload.get("ok"):
            print(f"[FAIL] POST /api/command stop -> {code} {payload}")
            return 4
        print("[OK] POST /api/command stop")

    print("[OK] aim-rookie <-> km-mitm HTTP connectivity looks good.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

