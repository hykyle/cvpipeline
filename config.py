from __future__ import annotations
import yaml
from typing import Any
from enum import Enum
from pydantic import BaseModel, Field


class ModelType(str, Enum):
    """配置文件限定支持的模型类型"""

    yolo_detect = "yolo_detect"
    yolo_segment = "yolo_segment"


class DecodePolicy(str, Enum):
    """视频解码策略,如硬解失败自动降级软解"""

    software = "software"  # 强制软件解码
    hardware = "hardware"  # 强制硬件解码


class RuntimeConfig(BaseModel):
    log_level: str = "INFO"  # 日志级别：DEBUG / INFO / WARN / ERROR
    decode_policy: str = DecodePolicy.hardware  # 设置视频流的软解/硬解的策略


class StreamConfig(BaseModel):
    """推流输出配置，用于构造 FFmpegSink"""

    url: str | None = None  # 推流目标地址，如 rtmp://srs:1935/live/livestream
    width: int  # 输出帧宽
    height: int  # 输出帧高
    fps: float  # 输出帧率
    bitrate: str = "2M"  # 输出视频码率，支持 500k / 1M / 2M 等格式
    # 关键帧间隔：每隔多少帧放一个完整关键帧；默认fps*2; 关键帧越多，播放器起播越快，流量略高
    gop: int | None = None


class ModelReplica(BaseModel):
    device: str  # GPU设备标识，例如 cuda:0
    batch_size: int  # 该副本攒批上限
    batch_wait_ms: int  # 攒批最大等待超时(毫秒)，到点即使不足batch_size也推理


class ModelConfig(BaseModel):
    model_type: ModelType  # 模型类型(框架_任务)
    weights: str  # 模型权重文件路径
    conf: float  # 检测置信度阈值
    iou: float  # NMS IOU阈值
    imgsz: int  # 推理输入尺寸
    replicas: list[ModelReplica]  # 推理副本列表，多副本可跨GPU横向扩展


class PipeStep(BaseModel):
    op: str  # 算子名称，和注册器内op名称对应
    model: str | None = None  # 绑定模型名称，仅yolo_detect这类推理算子使用
    input_key: str | None = None  # 从缓存读取该key作为算子输入，为空则使用上一步输出
    output_key: str | None = None  # 算子结果写入缓存的key，为空不写入缓存
    params: dict[str, Any] = Field(default_factory=dict)  # 算子自定义参数


class CameraConfig(BaseModel):
    camera_id: str  # 摄像头唯一标识
    source: str  # 视频流地址，rtsp/rtmp等
    sample_fps: float  # 采样帧率，控制读取帧间隔
    pipeline_ref: str  # 引用预定义流水线名称
    # 归一化ROI[x1,y1,x2,y2]，值域0~1
    roi: tuple[float, float, float, float] | None = None
    # 归一化ZONES[[[x,y]]]，值域0~1
    zones: list[list[list[float]]] | None = None
    # roi与zones二选一配置

    # 运行时：根据pipeline_ref回填流水线节点列表
    pipeline: list[PipeStep] = Field(default_factory=list)


class AppConfig(BaseModel):
    """应用总根配置"""

    runtime: RuntimeConfig  # 全局运行时配置
    stream: StreamConfig  # 推流服务配置
    models: dict[str, ModelConfig]  # 模型定义字典，key为模型名，供流水线节点引用
    pipelines: dict[str, list[PipeStep]]  # 预定义流水线模板字典，key为流水线名称
    cameras: list[CameraConfig]  # 摄像头实例列表

    @classmethod
    def load_yaml(cls, path: str) -> "AppConfig":
        """
        从yaml配置文件加载并解析为AppConfig实例
        :param path: yaml文件路径
        :return: 类型校验后的AppConfig对象
        """
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        cfg = cls(**raw)
        # pipeline_ref绑定校验+回填
        for cam in cfg.cameras:
            if cam.pipeline_ref not in cfg.pipelines:
                raise KeyError(
                    f"pipeline_ref `{cam.pipeline_ref}` not found in pipelines, camera: {cam.camera_id}"
                )
            cam.pipeline = cfg.pipelines[cam.pipeline_ref]
        return cfg
