"""示例任务：穿过门洞，找到红箱子，停在它 1 m 以内。

只用宇树 SDK 的接口，不读仿真内部状态。换到真机只需改 DDS 域和网卡：
    仿真：python find_red_box.py            （域 1，网卡 lo）
    真机：python find_red_box.py 0 eth0     （先确认场地、限速和急停）
"""
import math
import sys
import time

import cv2
import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.go2.sport.sport_client import SportClient
from unitree_sdk2py.go2.video.video_client import VideoClient
from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

domain, interface = (int(sys.argv[1]), sys.argv[2]) if len(sys.argv) > 2 else (1, "lo")
ChannelFactoryInitialize(domain, interface)

latest = {}
state_sub = ChannelSubscriber("rt/sportmodestate", SportModeState_)
state_sub.Init(lambda m: latest.update(state=m), 1)
cloud_sub = ChannelSubscriber("rt/utlidar/cloud_deskewed", PointCloud2_)
cloud_sub.Init(lambda m: latest.update(cloud=m), 1)
sport = SportClient()
sport.SetTimeout(5.0)
sport.Init()
video = VideoClient()
video.SetTimeout(5.0)
video.Init()


def pose():
    s = latest["state"]
    return s.position[0], s.position[1], s.imu_state.rpy[2]


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def clip(v, limit):
    return max(-limit, min(limit, v))


def goto(x, y, tol=0.15, timeout=30):
    """按里程计走到 (x, y)。"""
    end = time.time() + timeout
    while time.time() < end:
        px, py, yaw = pose()
        dist, err = math.hypot(x - px, y - py), wrap(math.atan2(y - py, x - px) - yaw)
        if dist < tol:
            sport.StopMove()
            return True
        sport.Move(clip(dist, 0.6) if abs(err) < 0.5 else 0.0, 0.0, clip(1.5 * err, 0.8))
        time.sleep(0.05)
    sport.StopMove()
    return False


def see_red():
    """返回红色区域中心的水平偏移 [-1, 1]，看不到则返回 None。"""
    code, data = video.GetImageSample()
    if code != 0:
        raise RuntimeError(f"GetImageSample 返回 {code}")
    img = cv2.imdecode(np.frombuffer(bytes(data), np.uint8), cv2.IMREAD_COLOR)
    b, g, r = [img[:, :, i].astype(int) for i in range(3)]
    mask = (r > 90) & (r > 2 * g) & (r > 2 * b)
    if mask.mean() < 0.002:
        return None
    return (np.nonzero(mask)[1].mean() / img.shape[1] - 0.5) * 2


def distance_ahead():
    """雷达测得的正前方最近障碍距离（从机身中心算起）。"""
    c = latest["cloud"]
    pts = np.frombuffer(bytes(c.data), np.float32).reshape(-1, 4)[:, :3]
    px, py, yaw = pose()
    dx, dy = pts[:, 0] - px, pts[:, 1] - py
    fwd, side = dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw)
    near = fwd[(fwd > 0.3) & (abs(side) < 0.15) & (pts[:, 2] > 0.1)]
    return float(near.min()) if len(near) else math.inf


while not {"state", "cloud"} <= latest.keys():
    time.sleep(0.1)
print("BalanceStand ->", sport.BalanceStand())
time.sleep(1)
print("穿过门洞：", goto(2.2, 0.0) and goto(3.9, 0.0))

offset, end = None, time.time() + 40
while time.time() < end:
    offset = see_red()
    if offset is None:
        sport.Move(0.0, 0.0, 0.5)  # 原地转着找
    elif distance_ahead() < 0.65 and abs(offset) < 0.3:
        break
    else:
        sport.Move(0.35 if abs(offset) < 0.3 else 0.0, 0.0, clip(-1.0 * offset, 0.6))
    time.sleep(0.05)
sport.StopMove()
print("看到红箱子：", offset is not None, " 前方距离 %.2f m" % distance_ahead())
