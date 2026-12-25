"""CPU·RAM·GPU 사용량. GPU는 nvidia-smi가 있을 때만 잰다."""
import shutil
import subprocess
import threading
import time

import psutil


def parse_nvidia_smi(text):
    util, used, total = (float(v) for v in text.strip().splitlines()[0].split(","))
    return f"{util:.0f}%", f"{used / 1024:.1f}/{total / 1024:.0f}GB"


class Monitor:
    def __init__(self):
        self.cpu = self.ram = "-"
        self.gpu = self.vram = "없음"
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        smi = shutil.which("nvidia-smi")
        while True:
            self.cpu = f"{psutil.cpu_percent(interval=1):.0f}%"
            mem = psutil.virtual_memory()
            self.ram = f"{mem.used / 2**30:.1f}/{mem.total / 2**30:.0f}GB"
            if smi:
                try:
                    out = subprocess.run(
                        [smi, "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=5, check=True,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
                    self.gpu, self.vram = parse_nvidia_smi(out)
                except (subprocess.SubprocessError, OSError, ValueError):
                    self.gpu = self.vram = "측정 불가"
            time.sleep(1)
