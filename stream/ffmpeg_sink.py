import atexit
import cv2
import subprocess
import numpy as np
from .base_sink import BaseSink
import logger.log as log


class FFmpegSink(BaseSink):
    """
    FFmpeg 子进程推流 sink
    默认输入：BGR raw 帧，输出 RTMP（适配 SRS）
    encode_type: software 软编码 / hardware N卡硬编码
    """

    def __init__(
        self,
        dst_url: str,
        width: int,
        height: int,
        fps: float,
        bitrate: str = "2M",
        encode_type: str = "software",
        preset: str = "veryfast",
        gop: int | None = None,
    ):
        super().__init__(dst_url, width, height, fps)
        self.bitrate = bitrate
        self.encode_type = encode_type
        self.preset = preset
        self.gop = gop if gop is not None else int(fps * 2)
        self._proc: subprocess.Popen | None = None
        self._atexit_registered = False

        codec_map = {
            "software": "libx264",
            "hardware": "h264_nvenc",
        }
        self.vcodec = codec_map[self.encode_type]

    def open(self) -> bool:
        if self._opened:
            return True

        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "bgr24",
            "-video_size",
            f"{self.width}x{self.height}",
            "-framerate",
            f"{self.fps}",
            "-i",
            "-",
            "-c:v",
            self.vcodec,
            "-b:v",
            self.bitrate,
            "-g",
            str(self.gop),
        ]
        # libx264 才追加 preset，放在编码参数区域
        if self.vcodec == "libx264":
            cmd.extend(["-preset", self.preset])

        # 封装格式 + 推流地址放最后
        cmd.extend(["-f", "flv", self.dst_url])

        log.info("ffmpeg sink cmd: %s", " ".join(cmd))
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
            self._opened = True

            # 注册自动执行清理
            if not self._atexit_registered:
                atexit.register(self.close)
                self._atexit_registered = True
            return True
        except Exception as e:
            log.error("start ffmpeg failed: %s", e)
            return False

    def write(self, frame: np.ndarray) -> bool:
        if self._proc is None or self._proc.stdin is None or not self.alive():
            log.error("write ffmpeg stdin False", url=self.dst_url)
            return False
        h, w = frame.shape[:2]
        if w == self.width and h == self.height:
            pass  # 原图尺寸完全一致，直接发送

        elif w * self.height == h * self.width:
            # 宽高比一致，等比例缩放
            frame = cv2.resize(
                frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR
            )

        else:  # 需要 letterbox 补边
            scale = min(self.width / w, self.height / h)
            new_w = int(round(w * scale))
            new_h = int(round(h * scale))

            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            pad_left = (self.width - new_w) // 2
            pad_top = (self.height - new_h) // 2

            # 复用预分配背景，发布的图像尺寸要一致
            self.stream_bg[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = (
                frame
            )
            frame = self.stream_bg

        try:
            self._proc.stdin.write(frame.tobytes())
            return True
        except (BrokenPipeError, OSError) as e:
            log.error("ffmpeg stdin broken: %s", e, url=self.dst_url)
            self.close()
            return False

    def alive(self) -> bool:
        if self._proc is None:
            return False
        return self._proc.poll() is None

    def close(self):
        if not self._opened:
            return
        self._opened = False
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.info("ffmpeg sink closed")
