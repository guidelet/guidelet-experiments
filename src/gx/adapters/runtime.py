import platform
import socket
import subprocess
from pathlib import Path

from gx.adapters.commands import SubprocessRunner
from gx.adapters.storage import LocalStorage
from gx.data import sha256_file
from gx.ports import CommandRunner, Json


class LocalRuntime:
    def __init__(self, commands: CommandRunner | None = None) -> None:
        self.commands = commands or SubprocessRunner()

    def git_state(self, root: Path) -> Json:
        marker = root / ".gx-source.json"
        if not (root / ".git").exists() and marker.exists():
            return LocalStorage().read_json(marker)
        return {
            "commit": self.commands.output(["git", "rev-parse", "HEAD"], root).strip(),
            "dirty": bool(self.commands.output(["git", "status", "--porcelain"], root)),
        }

    def machine_info(self, root: Path) -> Json:
        try:
            gpu = self.commands.output(
                ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
            ).strip()
            cuda = self.commands.output(["nvidia-smi"]).split("CUDA Version:")[-1].split()[0]
        except (FileNotFoundError, subprocess.CalledProcessError):
            gpu = cuda = "unavailable (CPU)"
        return {
            "hostname": socket.gethostname(),
            "gpu_and_driver": gpu,
            "cuda": cuda,
            "python": platform.python_version(),
            "uv_lock_sha256": sha256_file(root / "uv.lock"),
        }
