"""Read systemd's cgroup v2 CPU quota and record it for standalone XAI jobs."""

import argparse
import subprocess
from pathlib import Path

from .xai_files import write_json


def cpu_quota_percent(
    membership: Path = Path("/proc/self/cgroup"), root: Path = Path("/sys/fs/cgroup")
) -> float | None:
    """Return the current unit's finite quota as percent of one logical CPU."""
    if not membership.is_file():
        return None
    for entry in membership.read_text(encoding="utf-8").splitlines():
        if entry.startswith("0::/"):
            limit = root / entry.removeprefix("0::/") / "cpu.max"
            if not limit.is_file():
                return None
            maximum, period = limit.read_text(encoding="utf-8").split()
            return None if maximum == "max" else 100 * int(maximum) / int(period)
    return None


def main() -> None:
    """Require a cgroup quota, run a standalone CPU command and record its outcome."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command: list[str] = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("provide a CPU command after --")
    quota = cpu_quota_percent()
    if quota is None:
        parser.error("start this command in a systemd user unit with a finite CPUQuota")
    write_json(args.manifest, {"cpu_quota_percent": quota, "exit_code": None})
    result = subprocess.run(command, check=False)
    write_json(args.manifest, {"cpu_quota_percent": quota, "exit_code": result.returncode})
    raise SystemExit(result.returncode if result.returncode >= 0 else 128 - result.returncode)


if __name__ == "__main__":
    main()
