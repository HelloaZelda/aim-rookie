import time
import math
import requests
from collections import deque

# ================== 配置区 ==================

CONFIG = {

    # 吸附范围
    "aim_range": 120,

    # 基础速度
    "aim_speed_x": 4.8,
    "aim_speed_y": 5.6,

    # 近距离减速
    "near_speed_multiplier": 1.6,

    # 慢速缓冲区
    "slow_zone_radius": 22,

    # 死区（防抖）
    "dead_zone": 3.0,

    # Y轴微调（爆头修正）
    "offset_y": 6.0,

    # 防跳变
    "jump_range": 25,

    # 最大单次移动
    "max_step": 35,

    # 平滑滤波长度
    "smooth_window": 5,

    # 循环间隔
    "loop_delay": 0.012,
}

# ================== 网络 ==================

AIM_URL = "http://127.0.0.1:8790/api/dxdy"
CM5_URL = "http://192.168.1.189:8787/api/mouse/rel"

aim = requests.Session()
aim.trust_env = False

cm5 = requests.Session()
cm5.trust_env = False

# ================== 状态缓存 ==================

dx_buf = deque(maxlen=CONFIG["smooth_window"])
dy_buf = deque(maxlen=CONFIG["smooth_window"])

last_dx = 0
last_dy = 0


# ================== 工具函数 ==================

def clamp(v, vmin, vmax):
    return max(vmin, min(vmax, v))


def smooth(buf, v):
    buf.append(v)
    return sum(buf) / len(buf)


# ================== 主循环 ==================

print("[INFO] Stable Aimbot Controller Started")

while True:
    try:
        t0 = time.time()

        r = aim.get(AIM_URL, timeout=0.4).json()

        if not (r.get("ok") and r.get("found")):
            time.sleep(0.02)
            continue

        dx = float(r["dx"])
        dy = float(r["dy"]) - CONFIG["offset_y"]

        dist = math.hypot(dx, dy)

        # 超出范围不管
        if dist > CONFIG["aim_range"]:
            continue

        # 防跳变
        if abs(dx - last_dx) > CONFIG["jump_range"] or abs(dy - last_dy) > CONFIG["jump_range"]:
            continue

        last_dx, last_dy = dx, dy

        # 死区
        if dist < CONFIG["dead_zone"]:
            continue

        # 基础比例
        kx = CONFIG["aim_speed_x"] / 10
        ky = CONFIG["aim_speed_y"] / 10

        mx = dx * kx
        my = dy * ky

        # 近距离减速
        if dist < 40:
            mx /= CONFIG["near_speed_multiplier"]
            my /= CONFIG["near_speed_multiplier"]

        # 缓冲区减速
        if dist < CONFIG["slow_zone_radius"]:
            mx *= 0.35
            my *= 0.35

        # 平滑滤波
        mx = smooth(dx_buf, mx)
        my = smooth(dy_buf, my)

        # 限幅
        mx = clamp(mx, -CONFIG["max_step"], CONFIG["max_step"])
        my = clamp(my, -CONFIG["max_step"], CONFIG["max_step"])

        mx = int(round(mx))
        my = int(round(my))

        # 防止0抖动
        if mx == 0 and my == 0:
            time.sleep(0.01)
            continue

        # 发送
        cm5.post(
            CM5_URL,
            json={
                "dx": mx,
                "dy": my,
                "mode": "human",
                "duration_s": 0.10,
                "interval_ms": 6,
                "jitter": 0.06
            },
            timeout=0.4
        )

        cost = (time.time() - t0) * 1000

        print(
            f"dx={dx:6.1f} dy={dy:6.1f} "
            f"dist={dist:6.1f} -> "
            f"mx={mx:4d} my={my:4d} "
            f"lag={cost:5.1f}ms"
        )

        time.sleep(CONFIG["loop_delay"])

    except Exception as e:
        print("[ERR]", e)
        time.sleep(0.05)
