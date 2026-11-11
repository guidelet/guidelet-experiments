import subprocess
from pathlib import Path


class SubprocessRunner:
    def output(self, args: list[str], cwd: Path | None = None) -> str:
        return subprocess.check_output(args, cwd=cwd, text=True)

    def run_unchecked(self, args: list[str], cwd: Path | None = None) -> tuple[int, str]:
        result = subprocess.run(
            args, cwd=cwd, text=True, stdout=subprocess.PIPE, check=False
        )
        return result.returncode, result.stdout or ""
