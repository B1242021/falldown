"""go2rtc 集成: 智能检测 + REST API 客户端。

设计:
  - 启动时 Go2rtcManager.ensure_running() 探测 go2rtc 的 HTTP API (:1984):
      * API 有响应 (GET /api/streams 返回 JSON) → 共用模式 (mode="shared", 不启动子进程)
      * API 无响应 + 端口空 + 二进制可用 → 自启 (mode="spawned"; 脱离 console 启动,
        正常退出经 atexit 清理, 被强杀时存活以便复用)
      * API 无响应 + 端口被别的占 / 二进制缺失 → 抛 RuntimeError, UI 上提示用户
    判据是 API 探测 (ping) 而不是看端口占没占 —— 端口被占不代表对端就是 go2rtc。
  - 添加摄像头: client.add_stream(name, rtsp) → PUT /api/streams
  - 流名 = sanitize(摄像头名), 字母数字下划线
  - 检测从 rtsp://localhost:8554/<name> 拉 (go2rtc 转发, 原摄像头只被开 1 次)
  - 预览嵌 http://localhost:1984/stream.html?src=<name> iframe

依赖: 仅 stdlib (urllib + socket + subprocess), 不引入 requests。
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)


DEFAULT_API_PORT = 1984
DEFAULT_RTSP_PORT = 8554
DEFAULT_HOST = "127.0.0.1"

_SAFE_NAME_RE = re.compile(r"[^\w\-]+", re.UNICODE)


def sanitize_stream_name(name: str) -> str:
    """go2rtc stream 名: 只允许字母数字下划线连字符。multistream 录制目录名也复用本函数, 保证流名与目录名一致。"""
    s = _SAFE_NAME_RE.sub("_", name.strip()).strip("_")
    return s or "stream"


class Go2rtcClient:
    """go2rtc REST API 客户端 (stdlib urllib)。

    Args:
        base_url: 完整 base URL, 如 "http://127.0.0.1:1984"
        timeout:  单次请求超时 (秒)
    """

    def __init__(self, base_url: str = f"http://{DEFAULT_HOST}:{DEFAULT_API_PORT}", timeout: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def ping(self, timeout: float | None = None) -> bool:
        """探测 API 是否可达且返回 JSON (确认对端真是 go2rtc, 不是别的占端口的服务)。"""
        try:
            with urllib.request.urlopen(
                f"{self.base_url}/api/streams",
                timeout=timeout if timeout is not None else 1.0,
            ) as r:
                json.loads(r.read())
                return True
        except (urllib.error.URLError, ValueError, OSError):
            return False

    def list_streams(self) -> dict:
        """GET /api/streams -> {name: {producers, consumers, ...}}."""
        with urllib.request.urlopen(f"{self.base_url}/api/streams", timeout=self.timeout) as r:
            return json.loads(r.read())

    def add_stream(self, name: str, source: str) -> None:
        """PUT /api/streams?name=<n>&src=<s> — 添加或覆盖。

        go2rtc 怪行为补丁: 如果它运行时禁用了 config 写回 (比如 -config '' 启动),
        PUT 会返回 HTTP 400 'config file disabled', **但内存里的流已经注册**。
        所以失败时再 GET /api/streams 验证一次, 流名在里面就当成功。

        如果 PUT 失败且 verify 也没找到, 才真抛错。
        """
        params = urllib.parse.urlencode({"name": name, "src": source})
        req = urllib.request.Request(f"{self.base_url}/api/streams?{params}", method="PUT")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                r.read()
            return
        except urllib.error.HTTPError as e:
            # 即使 HTTP 失败也可能流已经注册 (config file disabled 场景)
            try:
                streams = self.list_streams()
            except Exception:
                raise e
            if name in streams:
                logger.debug(
                    "go2rtc PUT 返回 %d 但流 %r 已注册 (config file disabled?)",
                    e.code, name,
                )
                return
            raise

    def remove_stream(self, name: str) -> None:
        """DELETE /api/streams?src=<n>. 不存在不抛。

        和 add_stream 一样有 "config file disabled" 怪行为: 运行时禁用 config 写回时
        DELETE 返回 HTTP 400, 但内存里的流其实已删掉。所以失败时再核对一次, 流名
        已不在 list 里就当成功; 404 (本就不存在) 同样当成功。
        """
        params = urllib.parse.urlencode({"src": name})
        req = urllib.request.Request(f"{self.base_url}/api/streams?{params}", method="DELETE")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return
            # 即使 HTTP 失败, 流也可能已经删掉 (config file disabled 场景)
            try:
                streams = self.list_streams()
            except Exception:
                raise e
            if name not in streams:
                logger.debug(
                    "go2rtc DELETE 返回 %d 但流 %r 已不在 (config file disabled?)",
                    e.code, name,
                )
                return
            raise

    def stream_webrtc_url(self, name: str) -> str:
        """浏览器预览页 (iframe src)。"""
        return f"{self.base_url}/stream.html?src={urllib.parse.quote(name)}"

    def stream_rtsp_url(self, name: str, rtsp_port: int = DEFAULT_RTSP_PORT) -> str:
        """检测线程拉流地址 (go2rtc 中转, 不直连原摄像头)。"""
        # 从 base_url 抠出 host (掉端口)
        parsed = urllib.parse.urlparse(self.base_url)
        host = parsed.hostname or DEFAULT_HOST
        return f"rtsp://{host}:{rtsp_port}/{name}"


class Go2rtcManager:
    """启动时确保 go2rtc 可用; 优先共用 existing 实例。

    生命周期:
      ensure_running() → 决策 + (按需) spawn
      shutdown() → 杀子进程 (仅在 self 起的场景)
      atexit 自动调 shutdown.
    """

    def __init__(
        self,
        binary: str = "go2rtc",
        host: str = DEFAULT_HOST,
        api_port: int = DEFAULT_API_PORT,
        rtsp_port: int = DEFAULT_RTSP_PORT,
        config_path: Path | None = None,
    ):
        self.binary = binary
        self.host = host
        self.api_port = api_port
        self.rtsp_port = rtsp_port
        self.client = Go2rtcClient(base_url=f"http://{host}:{api_port}")
        self.subprocess: subprocess.Popen | None = None
        self.mode: str = "unknown"  # "shared" | "spawned"
        self.config_path = config_path or (
            Path.home() / ".falldown_cascade" / "go2rtc.yaml"
        )

    def _port_open(self) -> bool:
        """TCP 端口探测; 0.5s 超时。"""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            try:
                s.connect((self.host, self.api_port))
                return True
            except (ConnectionRefusedError, OSError):
                return False

    def ensure_running(self) -> str:
        """主决策入口。返回 mode ("shared"/"spawned")。

        失败抛 RuntimeError, 错误信息直接给用户看。
        """
        # 1. 直接探测 go2rtc HTTP API: 已有实例在跑就复用, 不再起子进程。
        #    探测 :1984 的端口未必是 go2rtc, 所以用 API ping (GET /api/streams +
        #    JSON 校验) 作权威判据。urlopen 打不通的端口会立刻 ConnectionRefused,
        #    所以端口空时这步也很快, 不必先做 socket 预探测。
        if self.client.ping():
            logger.info(
                "go2rtc already running on %s:%d, sharing", self.host, self.api_port
            )
            self.mode = "shared"
            return self.mode

        # 2. API 没响应。若端口仍被别的程序占着, 给明确报错 (而不是盲目 spawn,
        #    让 go2rtc 自己绑端口失败后抛一句晦涩的 stderr)。
        if self._port_open():
            raise RuntimeError(
                f"端口 {self.host}:{self.api_port} 被占用但不像 go2rtc (API 不响应)。"
                "请检查是不是其他程序占了端口, 或手动启动你的 go2rtc 再启动 UI。"
            )

        # 3. 端口空, 自己起
        binary_path = shutil.which(self.binary)
        if not binary_path:
            raise RuntimeError(
                f"找不到 go2rtc 二进制 ({self.binary!r})。请任一方式:\n"
                "  - 下载 go2rtc 并加到 PATH (https://github.com/AlexxIT/go2rtc/releases)\n"
                "  - 或在 yaml config 里指定完整路径 (go2rtc.binary)\n"
                "  - 或先手动跑 go2rtc, falldown 会自动共用"
            )

        self._write_minimal_config()
        # 脱离 console / 会话启动: 关掉 UI 启动窗口时 go2rtc 不会收到 console-close
        # 信号被带走, 留给下次启动复用。(配套地, run.bat 杀旧 UI 用 taskkill 不带 /T,
        # 否则按父子 PID 树仍会连 go2rtc 一起杀 —— DETACHED_PROCESS 只断 console 不断亲缘。)
        # 正常退出仍由 atexit→shutdown() 经 Popen 句柄 terminate() 清理自己起的这个。
        popen_kwargs = {"stdout": subprocess.DEVNULL, "stderr": subprocess.PIPE}
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.DETACHED_PROCESS
        else:
            popen_kwargs["start_new_session"] = True
        try:
            self.subprocess = subprocess.Popen(
                [binary_path, "-config", str(self.config_path)],
                **popen_kwargs,
            )
        except OSError as e:
            raise RuntimeError(f"go2rtc 子进程 spawn 失败: {e}") from e

        atexit.register(self.shutdown)

        # 等 API ready (最多 5s, 100ms 间隔)
        for _ in range(50):
            if self.subprocess.poll() is not None:
                stderr = self.subprocess.stderr.read().decode("utf-8", "replace") if self.subprocess.stderr else ""
                raise RuntimeError(
                    f"go2rtc 启动后立即退出 (exit code {self.subprocess.returncode})。\n"
                    f"stderr 摘要: {stderr[:500]}"
                )
            if self.client.ping():
                logger.info(
                    "go2rtc spawned (PID %d), API ready on %s:%d",
                    self.subprocess.pid, self.host, self.api_port,
                )
                self.mode = "spawned"
                return self.mode
            time.sleep(0.1)

        # 5s 没起来
        self.shutdown()
        raise RuntimeError(
            "go2rtc 子进程起来了但 5s 内 API 没响应。"
            f"检查 {self.config_path} 配置是否有问题。"
        )

    def _write_minimal_config(self) -> None:
        """写最小 yaml. streams 段空, falldown 后续走 API 加。

        若文件已存在 (上次的) 也覆盖, 保证端口绑定我们想要的值.
        """
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        content = (
            "# Auto-generated by falldown-cascade.\n"
            "# Streams are managed via REST API at runtime; do not edit by hand.\n"
            "api:\n"
            f'  listen: ":{self.api_port}"\n'
            "rtsp:\n"
            f'  listen: ":{self.rtsp_port}"\n'
            "streams:\n"
        )
        self.config_path.write_text(content, encoding="utf-8")

    def shutdown(self) -> None:
        """杀掉自启的子进程 (shared 模式不动)。"""
        if self.subprocess is None:
            return
        if self.subprocess.poll() is None:
            try:
                self.subprocess.terminate()
                self.subprocess.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    self.subprocess.kill()
                except OSError:
                    pass
            except OSError:
                pass
        self.subprocess = None
