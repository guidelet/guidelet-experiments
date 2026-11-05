import subprocess
from pathlib import Path


class SubprocessRunner:
    def output(self, args: list[str], cwd: Path | None = None) -> str:
        return subprocess.check_output(args, cwd=cwd, text=True)
