"""Go2 高层接口仿真服务端。

真机上由机身主控提供的服务，这里由仿真提供；上层代码使用原版 unitree_sdk2_python（或 C++ SDK2）：
    SportClient   StandUp / StandDown / BalanceStand / RecoveryStand / StopMove / Damp / Move
    VideoClient   GetImageSample（前置相机，JPEG）
    话题          rt/sportmodestate、rt/lf/sportmodestate、rt/lowstate、rt/utlidar/cloud_deskewed
没有实现的动作（Hello、FrontFlip 等）返回错误码 3203，不会假装成功。

用法：
    python sim_server.py --repo ../unitree_mujoco
    python sim_server.py --repo ../unitree_mujoco --web          # 浏览器看画面，端口 8080
评测用的管理接口在 http://127.0.0.1:8090 ，见 README.md。不要告诉智能体。
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import pathlib
import signal
import sys
import threading
import time
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("MUJOCO_GL", "egl")  # 必须在 import mujoco 之前

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
DT = 0.002            # 物理步长
POLICY_EVERY = 10     # 策略 50 Hz
LEGS = ("FL", "FR", "RL", "RR")  # 策略的关节顺序
SDK_ORDER = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]  # SDK 电机顺序 FR FL RR RL
DEFAULT_Q = np.array([.1, .8, -1.5, -.1, .8, -1.5, .1, 1., -1.5, -.1, 1., -1.5])
STAND_Q = np.tile([0., .67, -1.3], 4)
LIE_Q = np.array([.047, 1.22, -2.44, -.047, 1.22, -2.44] * 2)
# 官方接口允许更大的速度，这里限制在已测试过的范围内
MAX_CMD = np.array([1.5, 0.5, 1.5])
# SportModeState.mode
BALANCE, LOCOMOTION, LIE_DOWN, JOINT_LOCK, DAMPING = 1, 3, 5, 6, 7


def load_model(repo, scene):
    go2 = pathlib.Path(repo).expanduser().resolve() / "unitree_robots/go2/go2.xml"
    if not go2.is_file():
        sys.exit(f"找不到 {go2}，请用 --repo 指定 unitree_mujoco 仓库目录")
    spec = mujoco.MjSpec.from_file(str(scene))
    robot = mujoco.MjSpec.from_file(str(go2))
    robot.body("base_link").add_camera(
        name="front_camera", pos=[0.34, 0, 0.04], fovy=60, xyaxes=[0, -1, 0, 0, 0, 1])
    robot.body("base_link").add_site(name="lidar", pos=[0.289, 0, -0.047])
    spec.option.cone, spec.option.impratio = robot.option.cone, robot.option.impratio  # 沿用官方接触参数
    warnings.filterwarnings("ignore", message="Attaching a spec")  # 空前缀的提示，可以忽略
    spec.attach(robot, prefix="", frame=spec.worldbody.add_frame())
    spec.option.timestep = DT
    return spec.compile()


class Robot:
    """物理仿真 + 高层运动状态机。只在主线程里推进物理。"""

    def __init__(self, model, move_timeout):
        import onnxruntime as ort
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        self.policy = ort.InferenceSession(str(HERE / "policy/policy.onnx"), opt,
                                           providers=["CPUExecutionProvider"])
        self.m, self.d = model, mujoco.MjData(model)
        self.move_timeout = move_timeout
        self.lock = threading.RLock()
        joints = [model.joint(f"{leg}_{j}_joint").id for leg in LEGS for j in ("hip", "thigh", "calf")]
        self.q, self.v = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self.act = np.array([np.where(model.actuator_trnid[:, 0] == j)[0][0] for j in joints])
        self.lim = model.actuator_ctrlrange[self.act]
        self.base = model.body("base_link").id
        root = model.body_jntadr[self.base]
        self.bq, self.bv = model.jnt_qposadr[root], model.jnt_dofadr[root]
        self.robot_geoms = {g for g in range(model.ngeom)
                            if model.body_rootid[model.geom_bodyid[g]] == self.base}
        self.floor = model.geom("floor").id
        self.objects = [model.body(b).name for b in range(1, model.nbody)
                        if model.body_parentid[b] == 0 and b != self.base and model.body(b).name]
        self.reset()

    def reset(self, x=0., y=0., yaw=0.):
        with self.lock:
            mujoco.mj_resetData(self.m, self.d)
            self.d.qpos[self.bq:self.bq + 7] = [x, y, .36, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            self.d.qpos[self.q] = DEFAULT_Q
            mujoco.mj_forward(self.m, self.d)
            self.k, self.queue = 0, []
            self.cmd, self.cmd_until, self.integral = np.zeros(3), 0., np.zeros(3)
            self.collisions, self.touching, self.falls, self.was_fallen = [], set(), 0, False
            self._enter(BALANCE)

    # ---- 状态机 ----
    def _enter(self, mode, target=None, duration=1.2):
        self.mode = mode
        self.cmd = np.zeros(3)
        self.integral[:] = 0
        self.t0, self.duration = self.d.time, duration
        self.start_q = self.d.qpos[self.q].copy()
        self.target_q = target
        self.hist, self.action = np.zeros((5, 45), np.float32), np.zeros(12)
        self.settle = self.d.time + .5  # 刚切到策略时先站稳再走

    @property
    def rot(self):
        return self.d.xmat[self.base].reshape(3, 3)

    @property
    def fallen(self):
        return bool(self.rot[2, 2] < .5)

    def body_velocity(self):
        v = self.rot.T @ self.d.qvel[self.bv:self.bv + 3]
        return np.array([v[0], v[1], self.d.qvel[self.bv + 5]])

    def _rise(self, target, then_balance):
        """站起来。腿不在趴姿附近时先收腿，否则从瘫倒的姿势硬撑会翻倒。"""
        tucked = np.abs(self.d.qpos[self.q] - LIE_Q).max() < .35
        standing = self.mode in (BALANCE, LOCOMOTION, JOINT_LOCK) and self.d.xpos[self.base][2] > .25
        self.queue = [(JOINT_LOCK, target)] if tucked or standing else [(JOINT_LOCK, LIE_Q), (JOINT_LOCK, target)]
        if then_balance:
            self.queue.append((BALANCE, None))
        self._enter(*self.queue.pop(0))

    def stand_up(self):
        self._rise(STAND_Q, False)

    def stand_down(self):
        self.queue = []
        self._enter(LIE_DOWN, LIE_Q)

    def damp(self):
        self.queue = []
        self._enter(DAMPING)

    def balance_stand(self):
        """解除关节锁定，进入可以行走的平衡站立。趴着时会先站起来。"""
        if self.mode in (BALANCE, LOCOMOTION):
            self.cmd = np.zeros(3)
        elif not (self.queue and self.queue[-1][0] == BALANCE):  # 已经在起身途中就不重来
            self._rise(DEFAULT_Q, True)

    def move(self, v):
        if self.mode not in (BALANCE, LOCOMOTION):
            print(f"[sport] 忽略 Move：当前 mode={self.mode}，需要先 BalanceStand()", flush=True)
            return
        self.cmd = np.clip(v, -MAX_CMD, MAX_CMD)
        self.cmd_until = self.d.time + self.move_timeout

    def stop(self):
        self.cmd = np.zeros(3)

    # ---- 控制 ----
    def _policy_targets(self):
        cmd, measured = self.cmd, self.body_velocity()
        if cmd.any():  # 策略本身会偏慢，用积分补偿让实际速度跟上指令
            self.integral = np.clip(self.integral + 1.5 * (cmd - measured) * .02, -.6, .6) * (cmd != 0)
            cmd = cmd + self.integral
        else:
            self.integral[:] = 0
        frame = np.r_[self.d.qvel[self.bv + 3:self.bv + 6] * .25, -self.rot[2], cmd * [2, 2, .25],
                      self.d.qpos[self.q] - DEFAULT_Q, self.d.qvel[self.v] * .05, self.action]
        self.hist[:-1] = self.hist[1:]
        self.hist[-1] = frame
        action = self.policy.run(["actions"], {"history": self.hist.reshape(1, 225)})[0][0]
        self.action = np.clip(action, -8, 8)  # 防止异常姿态下输出发散

    def step(self):
        with self.lock:
            t = self.d.time
            if self.queue and t - self.t0 >= self.duration + .2:
                self._enter(*self.queue.pop(0))
            if self.mode in (BALANCE, LOCOMOTION) and self.fallen:
                print("[sport] 检测到摔倒，进入阻尼状态", flush=True)
                self.damp()
            if self.mode in (BALANCE, LOCOMOTION):
                if t >= self.cmd_until:
                    self.cmd = np.zeros(3)
                self.mode = LOCOMOTION if self.cmd.any() else BALANCE
                if self.k % POLICY_EVERY == 0:
                    held = self.cmd
                    if t < self.settle:
                        self.cmd = np.zeros(3)
                    self._policy_targets()
                    self.cmd = held
                kp, kd, target = 20., .5, DEFAULT_Q + .25 * self.action
            elif self.mode == DAMPING:
                kp, kd, target = 0., 3., self.start_q
            else:
                s = min(1., (t - self.t0) / self.duration)
                s = s * s * (3 - 2 * s)
                kp, kd, target = 60., 3.5, self.start_q * (1 - s) + self.target_q * s
            tau = kp * (target - self.d.qpos[self.q]) - kd * self.d.qvel[self.v]
            self.d.ctrl[self.act] = np.clip(tau, self.lim[:, 0], self.lim[:, 1])
            mujoco.mj_step(self.m, self.d)
            self.k += 1
            if self.k % 10 == 0:
                self._watch()

    def _watch(self):
        """记录碰撞和摔倒，只给评测用。"""
        now = set()
        for g1, g2 in self.d.contact.geom:
            if (g1 in self.robot_geoms) != (g2 in self.robot_geoms):
                other = g2 if g1 in self.robot_geoms else g1
                if other != self.floor:
                    now.add(self.m.body(self.m.geom_bodyid[other]).name
                            if self.m.geom_bodyid[other] else self.m.geom(other).name)
        for name in now - self.touching:
            self.collisions.append({"t": round(self.d.time, 2), "object": name})
        self.touching = now
        if self.fallen and not self.was_fallen:
            self.falls += 1
        self.was_fallen = self.fallen

    def truth(self):
        with self.lock:
            r, p = self.rot, self.d.xpos[self.base]
            return {
                "time": round(self.d.time, 3),
                "robot": {"x": round(p[0], 3), "y": round(p[1], 3), "z": round(p[2], 3),
                          "yaw": round(math.atan2(r[1, 0], r[0, 0]), 3), "mode": int(self.mode)},
                "fallen": self.fallen, "falls": self.falls, "collisions": list(self.collisions),
                "objects": {n: [round(float(v), 3) for v in self.d.body(n).xpos] for n in self.objects},
            }


def start_sport_service(robot):
    from unitree_sdk2py.go2.sport import sport_api as api
    from unitree_sdk2py.rpc.internal import RPC_ERR_SERVER_API_PARAMETER
    from unitree_sdk2py.rpc.server import Server

    class SportServer(Server):
        def Init(self):
            self._SetApiVersion(api.SPORT_API_VERSION)
            simple = {
                api.SPORT_API_ID_DAMP: robot.damp, api.SPORT_API_ID_BALANCESTAND: robot.balance_stand,
                api.SPORT_API_ID_STOPMOVE: robot.stop, api.SPORT_API_ID_STANDUP: robot.stand_up,
                api.SPORT_API_ID_STANDDOWN: robot.stand_down,
                api.SPORT_API_ID_RECOVERYSTAND: robot.balance_stand,
                api.SPORT_API_ID_SWITCHJOYSTICK: lambda: None,
            }
            for api_id, fn in simple.items():
                self._RegistHandler(api_id, self.wrap(fn), False)
            self._RegistHandler(api.SPORT_API_ID_MOVE, self.move, False)

        @staticmethod
        def wrap(fn):
            def handler(_):
                with robot.lock:
                    fn()
                return 0, ""
            return handler

        @staticmethod
        def move(parameter):
            try:
                p = json.loads(parameter)
                v = np.array([p["x"], p["y"], p["z"]], float)
            except (ValueError, KeyError, TypeError):
                return RPC_ERR_SERVER_API_PARAMETER, ""
            if not np.isfinite(v).all():
                return RPC_ERR_SERVER_API_PARAMETER, ""
            with robot.lock:
                robot.move(v)
            return 0, ""

    server = SportServer("sport")
    server.Init()
    server.Start(False)
    return server


def publish_states(robot, stop):
    from unitree_sdk2py.core.channel import ChannelPublisher
    from unitree_sdk2py.idl.default import (unitree_go_msg_dds__LowState_,
                                            unitree_go_msg_dds__SportModeState_)
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_, SportModeState_
    pubs = [ChannelPublisher("rt/sportmodestate", SportModeState_),
            ChannelPublisher("rt/lf/sportmodestate", SportModeState_),
            ChannelPublisher("rt/lowstate", LowState_)]
    for p in pubs:
        p.Init()
    high, low = unitree_go_msg_dds__SportModeState_(), unitree_go_msg_dds__LowState_()
    sens = {n: robot.m.sensor(n).adr[0] for n in ("imu_quat", "imu_gyro", "imu_acc")}
    wall0, n, next_t = time.time(), 0, time.perf_counter()
    while not stop.is_set():
        with robot.lock:
            d = robot.d
            t = wall0 + d.time
            high.stamp.sec, high.stamp.nanosec = int(t), int(t % 1 * 1e9)
            w, x, y, z = quat = d.sensordata[sens["imu_quat"]:][:4].tolist()
            for imu in (high.imu_state, low.imu_state):
                imu.quaternion = quat
                imu.gyroscope = d.sensordata[sens["imu_gyro"]:][:3].tolist()
                imu.accelerometer = d.sensordata[sens["imu_acc"]:][:3].tolist()
                imu.rpy = [math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
                           math.asin(max(-1., min(1., 2 * (w * y - z * x)))),
                           math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))]
            high.mode = int(robot.mode)
            high.gait_type = 1 if robot.mode == LOCOMOTION else 0
            high.position = d.xpos[robot.base].tolist()
            high.body_height = float(d.xpos[robot.base][2])
            high.velocity = d.qvel[robot.bv:robot.bv + 3].tolist()
            high.yaw_speed = float(d.qvel[robot.bv + 5])
            if n % 4 == 0:
                q, dq, tau = d.qpos[robot.q], d.qvel[robot.v], d.ctrl[robot.act]
                for i, j in enumerate(SDK_ORDER):
                    ms = low.motor_state[i]
                    ms.q, ms.dq, ms.tau_est = float(q[j]), float(dq[j]), float(tau[j])
        pubs[0].Write(high)
        if n % 10 == 0:
            pubs[1].Write(high)
        if n % 4 == 0:
            pubs[2].Write(low)
        n += 1
        next_t = max(next_t + .005, time.perf_counter() - .05)
        time.sleep(max(0, next_t - time.perf_counter()))


def start_admin(robot, paused, port):
    class Admin(BaseHTTPRequestHandler):
        def reply(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(robot.truth()) if self.path == "/truth" else self.reply({"error": "not found"}, 404)

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.path == "/reset":
                try:
                    p = json.loads(raw or b"{}")
                    robot.reset(float(p.get("x", 0)), float(p.get("y", 0)), float(p.get("yaw", 0)))
                except (ValueError, AttributeError, TypeError) as e:
                    return self.reply({"error": str(e)}, 400)
            elif self.path == "/pause":
                paused.set()
            elif self.path == "/resume":
                paused.clear()
            else:
                return self.reply({"error": "not found"}, 404)
            self.reply({"ok": True, "paused": paused.is_set()})

        def log_message(self, *_):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", port), Admin)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default=str(HERE / "unitree_mujoco"), help="unitree_mujoco 仓库目录")
    p.add_argument("--scene", default=str(HERE / "scenes/room.xml"), help="场景 MJCF 文件")
    p.add_argument("--domain", type=int, default=1, help="DDS 域，真机是 0")
    p.add_argument("--interface", default="lo", help="网卡")
    p.add_argument("--move-timeout", type=float, default=1.0, help="一次 Move 最多保持多少秒")
    p.add_argument("--web", action="store_true", help="启动网页 3D 查看器")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--admin-port", type=int, default=8090)
    p.add_argument("--camera", default="1280x720", help="相机分辨率；没有 GPU 时建议 640x360")
    p.add_argument("--no-sensors", action="store_true", help="关闭相机和雷达")
    args = p.parse_args()
    if args.domain == 0 and args.interface == "lo":
        print("提示：域 0 是真机使用的域，这里只在本机回环上发布", flush=True)
    if args.domain == 0 and args.interface != "lo":
        sys.exit("拒绝在物理网卡的域 0 上启动：这会和真狗的服务冲突。")

    import sensors
    model = load_model(args.repo, args.scene)
    robot = Robot(model, args.move_timeout)
    shared = mp.Array("d", model.nq, lock=False)
    shared[:] = robot.d.qpos
    # 画面和传感器都放到独立进程，避免拖慢物理仿真。必须先于 DDS 启动
    jobs = []
    if not args.no_sensors:
        size = tuple(int(v) for v in args.camera.lower().split("x"))
        jobs.append((sensors.camera, (model, shared, args.domain, args.interface, size)))
        jobs.append((sensors.lidar, (model, shared, args.domain, args.interface)))
    if args.web:
        jobs.append((sensors.web, (model, shared, args.port)))
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=f, args=a, daemon=True) for f, a in jobs]
    for proc in procs:
        proc.start()

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    ChannelFactoryInitialize(args.domain, args.interface)
    start_sport_service(robot)
    stop, paused = threading.Event(), threading.Event()
    threading.Thread(target=publish_states, args=(robot, stop), daemon=True).start()
    start_admin(robot, paused, args.admin_port)
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    print(f"就绪：DDS 域 {args.domain}，网卡 {args.interface}，"
          f"管理接口 http://127.0.0.1:{args.admin_port}", flush=True)

    next_t, behind = time.perf_counter(), 0
    try:
        while not stop.is_set():
            if paused.is_set():
                time.sleep(.005)
                next_t = time.perf_counter()
                continue
            for _ in range(5):
                robot.step()
            shared[:] = robot.d.qpos
            next_t += 5 * DT
            slack = next_t - time.perf_counter()
            if slack > 0:
                time.sleep(slack)
            elif slack < -.5:
                behind += 1
                if behind in (1, 10, 100):
                    print("警告：机器太忙，仿真慢于实时", flush=True)
                next_t = time.perf_counter()
    except KeyboardInterrupt:
        pass
    for proc in procs:
        proc.terminate()
    sys.stdout.flush()
    os._exit(0)  # SDK 的 DDS 线程没有停止接口


if __name__ == "__main__":
    main()
