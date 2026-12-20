"""通过独立 CPS Box 会话监听示教器脚本的数字输出。"""

from threading import Event, Thread
from time import perf_counter

from cps_client import CPSClient


class BoxDOMonitor:
    """后台轮询 DO，向采样循环提供带主机时间戳的最新有效电平。

    Args:
        host: CPS 控制器地址。
        port: CPS 控制端口。
        box_id: 数字输出专用 Box，和主控制会话使用不同编号。
        bit: 表示沿缝阶段的数字输出位。
        poll_hz: 轮询频率（Hz）。
        client: 可注入的独立 CPS 客户端。
    """

    def __init__(
        self,
        host: str,
        port: int,
        box_id: int = 1,
        bit: int = 0,
        *,
        poll_hz: float = 100.0,
        client=None,
    ) -> None:
        self.host, self.port = host, port
        self.box_id, self.bit, self.poll_hz = box_id, bit, poll_hz
        self.client = CPSClient() if client is None else client
        self.connected = False
        self.ending = Event()
        self.ready = Event()
        self.sample: tuple[float, bool] | None = None
        self.error: Exception | None = None
        self.thread = Thread(target=self.run, name="elfin-box-do", daemon=True)

    def __enter__(self):
        try:
            # SDK 连接失败也可能已经创建套接字，退出时照常清理对应 Box。
            self.connected = True
            self.check(self.client.HRIF_Connect(self.box_id, self.host, self.port), "Connect")
            self.thread.start()
            if not self.ready.wait(timeout=5):
                raise RuntimeError("Timed out waiting for the first Box DO sample")
            self.read()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    @staticmethod
    def check(code: int, operation: str) -> None:
        """保留 SDK 错误码，方便定位专用 Box 会话故障。"""
        if code:
            raise RuntimeError(f"HRIF_{operation} failed: CPS error {code}")

    def run(self) -> None:
        """每次读取传入新列表，任何读取故障都会使已有电平失效。"""
        try:
            while not self.ending.is_set():
                started = perf_counter()
                result: list[str] = []
                self.check(self.client.HRIF_ReadBoxDO(self.box_id, self.bit, result), "ReadBoxDO")
                if len(result) != 1 or result[0] not in ("0", "1"):
                    raise ValueError(f"Unexpected Box DO response: {result}")
                self.sample = (perf_counter(), result[0] == "1")
                self.ready.set()
                self.ending.wait(max(0.0, started + 1 / self.poll_hz - perf_counter()))
        except (OSError, RuntimeError, ValueError) as error:
            self.error = error
            self.ready.set()

    def read(self) -> bool:
        """读取最近的电平。通信中断或采样过期时拒绝沿用旧标志。"""
        if self.error is not None:
            raise self.error
        sample = self.sample
        if sample is None or perf_counter() - sample[0] > max(0.25, 3 / self.poll_hz):
            raise RuntimeError("Box DO sample unavailable or stale")
        return sample[1]

    def close(self) -> None:
        """结束轮询后断开独立连接。"""
        self.ending.set()
        if self.thread.ident is not None:
            self.thread.join()
        if self.connected:
            self.connected = False
            self.check(self.client.HRIF_DisConnect(self.box_id), "DisConnect")
