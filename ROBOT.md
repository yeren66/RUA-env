# 机器描述（给智能体看）

你控制一台宇树 Go2 四足机器人。用 Python 和 `unitree_sdk2py` 控制它。

## 连接

```python
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
ChannelFactoryInitialize(1, "lo")   # 每个进程只调用一次，且在创建任何客户端之前
```

## 动作：`unitree_sdk2py.go2.sport.sport_client.SportClient`

创建后依次调用 `SetTimeout(5.0)`、`Init()`。返回 0 表示请求已被接受，**不表示动作已完成**。

- `BalanceStand()`：进入可行走的平衡站立。**`Move` 之前必须处于这个状态。**
- `StandUp()`：站起并锁定关节，约 1.2 秒。之后要先 `BalanceStand()` 才能走。
- `StandDown()`：趴下。`RecoveryStand()`：恢复站立。`Damp()`：关节变软，会瘫倒。
- `Move(vx, vy, vyaw)`：机身坐标系速度，vx 向前、vy 向左（m/s），vyaw 逆时针（rad/s）。
  一次只保持约 1 秒，要持续走就以 10–20 Hz 重复发送。范围 ±1.5、±0.5、±1.5。
- `StopMove()`：停下。
- 返回 3203 表示该动作不可用；3102、3104 表示服务没有响应。

## 感知

- `unitree_sdk2py.go2.video.video_client.VideoClient`：`code, data = GetImageSample()`，data 是前置相机的 JPEG 字节。
- 话题 `rt/sportmodestate`（`unitree_go` 的 `SportModeState_`）：`position` 是 odom 坐标（m），`imu_state.rpy[2]` 是偏航角，`velocity` 是 odom 坐标系速度。
- 话题 `rt/utlidar/cloud_deskewed`（`sensor_msgs` 的 `PointCloud2_`）：odom 坐标系点云，每点 4 个 float32：x、y、z、intensity。

用 `ChannelSubscriber(话题, 类型)` 加 `Init(回调, 队列长度)` 订阅。

## 注意

- 机身约 0.7 m 长、0.35 m 宽，没有机械臂。
- 每次动作后读取状态确认结果，不要只看返回码。
- 程序退出前调用 `StopMove()`。
