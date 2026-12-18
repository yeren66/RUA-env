# RUA-env：Go2 高层接口仿真环境

在 MuJoCo 里运行一台 Go2，并像真机主控一样提供宇树 SDK2 的高层服务。上层代码直接用原版 `unitree_sdk2_python`，不需要改接口，也不需要图形界面。

## 安装（Linux x86，Python 3.10）

```bash
conda create -n go2 python=3.10 -y && conda activate go2
git clone https://github.com/yeren66/RUA-env.git && cd RUA-env
git clone https://github.com/unitreerobotics/unitree_mujoco.git       # 只用它的 Go2 模型
git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
pip install -e unitree_sdk2_python
pip install -r requirements.txt
```

## 运行

```bash
# 终端 1：仿真
python sim_server.py --web
# 终端 2：示例任务
python examples/find_red_box.py
```

看画面：在自己电脑上 `ssh -L 8080:localhost:8080 用户名@服务器`，再打开 http://localhost:8080 。
没有 GPU 时加 `--camera 640x360`。相机报错时安装 `libosmesa6`，并设置 `MUJOCO_GL=osmesa`。
如果导入 cv2 时提示缺少 `libGL.so.1`：`sudo apt install libgl1 libglib2.0-0`。

官方示例也能原样运行：仿真加 `--domain 0`，再执行 `python unitree_sdk2_python/example/go2/high_level/go2_sport_client.py lo`。
这时 DDS 域与真机相同，只靠 `lo` 网卡隔开，命令里千万不要写成真机网卡。

## 已实现的接口

| 接口 | 说明 |
|---|---|
| `SportClient` | `StandUp` `StandDown` `BalanceStand` `RecoveryStand` `StopMove` `Damp` `Move` `SwitchJoystick`（空操作） |
| `VideoClient.GetImageSample` | 前置相机 JPEG |
| `rt/sportmodestate`、`rt/lf/sportmodestate` | 200 Hz、20 Hz |
| `rt/lowstate` | 50 Hz，关节和 IMU |
| `rt/utlidar/cloud_deskewed` | 10 Hz 点云，odom 坐标系 |

其他动作返回 3203（服务端未实现）。

## 评测管理接口（不要告诉智能体）

```bash
curl 127.0.0.1:8090/truth                                   # 真值位姿、摔倒次数、碰撞记录、物体位置
curl -X POST 127.0.0.1:8090/reset -d '{"x":0,"y":0,"yaw":0}'
curl -X POST 127.0.0.1:8090/pause                           # 智能体思考时暂停仿真
curl -X POST 127.0.0.1:8090/resume
```

这个接口没有鉴权。智能体若能在同一台机器上执行任意命令，就能访问它，正式评测时应把智能体放进隔离的容器或用户里。

## 和真机的差别

- `position` 是没有漂移的真值，真机里程计会漂移。相机、雷达没有噪声。
- 步态来自开源策略，不是宇树的原厂控制器。速度限制为 vx ±1.5、vy ±0.5 m/s，yaw ±1.5 rad/s。
- 一次 `Move` 默认保持 1 秒（`--move-timeout`）。这是假设值，需要在真机上实测后校准。
- 关节锁定、趴下、阻尼状态下 `Move` 会被忽略，但客户端仍收到 0。真机的切换规则随固件而变，需要核对。
- 相机视角、安装位置和雷达扫描方式是近似值。
- 摔倒会自动进入阻尼状态（`mode=7`）。翻倒后 `RecoveryStand` 不保证能翻身，请用 `/reset`。行走中直接 `Damp()` 有小概率翻倒。

## 目录

```
sim_server.py       仿真主程序：物理、运动状态机、SDK 服务、状态话题、评测接口
sensors.py          相机、雷达、网页查看器（各自独立进程）
scenes/room.xml     示例场景：带门洞隔墙的房间和几个彩色物体
policy/             Go2 步态策略（ONNX）及其许可证
examples/           只用 SDK 接口的示例任务
ROBOT.md            给智能体看的机器描述
```

## 许可

`policy/` 来自 [go2_rl_gym](https://github.com/wty-yy/go2_rl_gym)，其新增部分为 MIT，沿用的上游组件另有 BSD-3、Apache-2.0 等许可，全文见 `policy/LICENSE`，ONNX 转换来自 [robot-unitree-go2-mujoco](https://github.com/syswonder/robot-unitree-go2-mujoco)，来源见 `policy/UPSTREAM.md`。
