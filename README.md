# CV Pipeline服务 README

## 概述

本框架是一套pipeline可配置化的面向目标检测、图像分割等机器视觉的推理服务，采用 **M 流解析进程 + M Pipeline Worker 进程 + N 推理进程** 解耦架构，用于多路视频流的目标检测、实例分割及其混合应用的业务场景。

框架旨在解决多进程多线程之间数据通信复杂的问题，并将业务逻辑抽象为可配置化的pipeline；需求开发只需要理解框架的pipeline机制，编排或添加新的业务组件即可。

## 架构说明

```
┌─────────────────────┐
│     M 流解析进程     │
└───────────┬─────────┘
            │ 帧图像
            ▼
┌─────────────────────┐                  ┌────────────────────┐
│  M Pipe Worker 进程 │ <-- 推理调度 -->  │  N 推理进程（GPU）  │
└───────────┬─────────┘                  └────────────────────┘
            │              
            ▼
┌─────────────────────┐
│   Pipeline 流程任务  │
└─────────────────────┘
```

## 框架数据流

### 推理的请求流程

```mermaid
graph TD;
    SWA[StreamWorker A] --> FCA[FrameContext A<br/>单帧上下文];
    SWB[StreamWorker B] --> FCB[FrameContext B<br/>单帧上下文];
    FCA --> ST[ModelPools<br/>按model路由];
    FCB --> ST
    ST --> T1[TaskQ-1<br/>模型1输入队列];
    ST --> T2[TaskQ-2<br/>模型2输入队列];
    T1 --> MP1[ModelPool-1<br/>模型1副本];
    T2 --> MP2[ModelPool-2<br/>模型2副本];
```

### 推理的返回流程

```mermaid
graph TD;
    M1[ModelPool-1] --> R1[ResultQ-1<br/>模型1输出队列];
    M2[ModelPool-2] --> R2[ResultQ-2<br/>模型2输出队列];

    R1 --> D[GlobalResultDispatcher<br/>按 work_id 路由];
    R2 --> D;

    D --> QA[ReplyQ A];
    D --> QB[ReplyQ B];

    QA --> WA[StreamWorker A];
    QB --> WB[StreamWorker B];
```

### 角色分工

1. **M 流解析进程（M 个）**

   - 多路源（RTSP、本地视频）拉取、解码，输出 BGR 帧；
   - 隔离：一路流一个解析进程，单流异常不会拖垮其他流。
2. **M Pipeline Worker 进程（M 个）**

   - 承接对应流的帧，构造推理请求；
   - 下发到推理进程，同步等待推理结果；
   - 业务逻辑、结果输出、回调、消息推送都放在这里。
3. **N 推理进程（常驻 GPU，N 个）**

   - 模型加载（YOLO 分割/检测）、TensorRT / ONNX Runtime / PyTorch 推理；
   - 接收多个 Pipeline 发来的推理任务，做任务调度；
   - 集中管理 GPU 资源，避免多进程争抢 CUDA 上下文；
   - 模型存在多个副本线程，轮询分发、批量处理。[config.py]

### 业务开发

   简单逻辑，一般只需要编排components目录下的组件和config.yaml配置文件；

   如果需要添加新的业务逻辑，则需要在components目录下创建新的组件，再在配置文件中编排使用。

   判断已经支持了哪些能力，请以配置代码为准[config.py](./config.py)

### 服务配置

配置文件示例：[config.yaml](./config.yaml)

```YAML
# 整体架构：配置化串行Pipeline, N路Stream进程 + M路常驻GPU推理进程，N:M模式
# ==============================
# 应用主配置文件
runtime:
  log_level: DEBUG # 日志级别：DEBUG / INFO / WARN / ERROR
  decode_policy: software # 视频解码方式：software / hardware

# ==============================
# 推流服务配置
stream:
  url: rtmp://127.0.0.1/live # 推流服务srs地址
  width: 1280
  height: 720
  fps: 25
  bitrate: "2M"

# ==============================
# 模型定义区
# key：模型名称，供pipeline节点引用；一个模型可配置多个推理副本实现横向扩展
# replicas：推理副本列表，每个副本独立一个批推理线程，最好分配不同GPU
models:
  person_detect:
    model_type: yolo_detect
    weights: weights/yolo26n.pt
    conf: 0.25
    iou: 0.45
    imgsz: 640
    replicas:
    - { device: "cuda:0", batch_size: 16, batch_wait_ms: 15 }
    - { device: "cuda:1", batch_size: 16, batch_wait_ms: 15 }
  person_segment:
    model_type: yolo_segment
    weights: weights/yolo26n-seg.pt
    conf: 0.25
    iou: 0.45
    imgsz: 640
    replicas:
    - { device: "cuda:0", batch_size: 16, batch_wait_ms: 15 }
    - { device: "cuda:1", batch_size: 16, batch_wait_ms: 15 }

# ==============================
# 预定义可复用的串行处理流水线模板, pipeline_ref 引用
# 链路如：preprocess -> person_infer -> bbox_crop -> helmet_infer -> analyze -> save_snapshot -> push_alarm
pipelines:
  # detect -> analyzer
  detect_pipeline:
  - op: model_infer
    model: person_detect
  - op: ana_det_intrusion
    params:
      min_conf: 0.35
  # detect -> crop -> segment -> analyzer
  det_seg_pipeline:
  - op: model_infer
    model: person_detect
  - op: crop_bbox
    params:
      expand: 1.15
  - op: model_infer
    model: person_segment
  - op: ana_seg_intrusion
    params:
      min_conf: 0.35

# ==============================
# 相机实例列表
# pipeline_ref：引用上方流水线模板
# 差异化：rtsp地址、ROI区域、独立告警地址、采样帧率
cameras:
- camera_id: gate-01
  source: data/person.mp4
  sample_fps: 25
  pipeline_ref: detect_pipeline
- camera_id: gate-02
  source: data/person.mp4
  sample_fps: 25
  roi: [ 0.0, 0.0, 0.9, 0.9 ]
  pipeline_ref: det_seg_pipeline
```
