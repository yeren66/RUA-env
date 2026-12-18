"""相机、雷达和网页查看器。各自运行在独立进程里，只读取共享的 qpos。"""
import signal
import time

import mujoco
import numpy as np


def _sync(model, data, shared):
    data.qpos[:] = shared[:]
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_camlight(model, data)


def camera(model, shared, domain, interface, size):
    """VideoClient.GetImageSample：收到请求才渲染，返回 JPEG 字节。"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    import queue

    import cv2
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.go2.video import video_api as api
    from unitree_sdk2py.rpc.internal import RPC_ERR_SERVER_INTERNAL
    from unitree_sdk2py.rpc.server import Server
    data, requests = mujoco.MjData(model), queue.Queue()

    class VideoServer(Server):
        def Init(self):
            self._Server__apiBinarySet = set()  # SDK 把它误写成 dict，注册二进制接口会报错
            self._SetApiVersion(api.VIDEO_API_VERSION)
            self._RegistBinaryHandler(api.VIDEO_API_ID_GETIMAGESAMPLE, self.sample, False)

        @staticmethod
        def sample(_):
            reply = queue.Queue()
            requests.put(reply)
            jpeg = reply.get(timeout=10)
            return (0, jpeg) if jpeg else (RPC_ERR_SERVER_INTERNAL, [])

    try:
        renderer = mujoco.Renderer(model, size[1], size[0])
    except Exception as e:
        print(f"[camera] 无法离屏渲染，相机不可用：{e!r}\n"
              "         没有 GPU 时可安装 libosmesa6 并设置 MUJOCO_GL=osmesa", flush=True)
        return
    ChannelFactoryInitialize(domain, interface)
    server = VideoServer("videohub")
    server.Init()
    server.Start(False)
    while True:  # OpenGL 上下文只能在创建它的线程里使用
        reply = requests.get()
        try:
            _sync(model, data, shared)
            renderer.update_scene(data, "front_camera")
            ok, buf = cv2.imencode(".jpg", renderer.render()[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
            reply.put(buf.tobytes() if ok else None)
        except Exception as e:
            print(f"[camera] {e!r}", flush=True)
            reply.put(None)


def lidar(model, shared, domain, interface, hz=10, rows=16, cols=180, max_range=15.):
    """rt/utlidar/cloud_deskewed：odom 坐标系下的点云，字段 x y z intensity。"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher
    from unitree_sdk2py.idl.builtin_interfaces.msg.dds_ import Time_
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_, PointField_
    from unitree_sdk2py.idl.std_msgs.msg.dds_ import Header_
    ChannelFactoryInitialize(domain, interface)
    pub = ChannelPublisher("rt/utlidar/cloud_deskewed", PointCloud2_)
    pub.Init()
    fields = [PointField_(n, 4 * i, 7, 1) for i, n in enumerate(("x", "y", "z", "intensity"))]
    el, az = np.meshgrid(np.radians(np.linspace(-20, 50, rows)),
                         np.linspace(-np.pi, np.pi, cols, endpoint=False), indexing="ij")
    rays = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1).reshape(-1, 3)
    n, site = len(rays), model.site("lidar").id
    data = mujoco.MjData(model)
    geomid, dist = np.zeros(n, np.int32), np.zeros(n)
    group = np.array([1, 1, 0, 0, 0, 0], np.uint8)  # 机器人的几何体在 2、3 组，不打到自己
    base = model.body("base_link").id
    while True:
        t0 = time.perf_counter()
        _sync(model, data, shared)
        origin = data.site_xpos[site].copy()
        world = rays @ data.site_xmat[site].reshape(3, 3).T
        mujoco.mj_multiRay(model, data, origin, world.ravel(), group, 1, base, geomid, dist, None, n, max_range)
        hit = (dist > .05) & (dist < max_range)
        pts = np.c_[origin + world[hit] * dist[hit, None], np.full(hit.sum(), 100.)].astype(np.float32)
        now = time.time()
        pub.Write(PointCloud2_(Header_(Time_(int(now), int(now % 1 * 1e9)), "odom"), 1, len(pts), fields,
                               False, 16, 16 * len(pts), list(pts.tobytes()), True))
        time.sleep(max(0, 1 / hz - (time.perf_counter() - t0)))


def web(model, shared, port):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    import viser
    from mjviser import ViserMujocoScene
    data = mujoco.MjData(model)
    server = viser.ViserServer(host="127.0.0.1", port=port)
    scene = ViserMujocoScene(server, model, num_envs=1)
    scene.create_visualization_gui()
    while True:
        data.qpos[:] = shared[:]
        mujoco.mj_forward(model, data)
        scene.update_from_mjdata(data)
        time.sleep(1 / 30)
