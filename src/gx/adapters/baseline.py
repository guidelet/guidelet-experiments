"""HTTP serving, language identification and Docker judge adapters."""

import json
import math
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path

from gx.baseline.types import (
    Completion,
    Generation,
    JudgeConfig,
    Judgment,
    Language,
    Problem,
)
from gx.ports import Json


class VllmInference:
    def __init__(self, model: str, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.model = model
        self.host = host
        self.port = port

    def generate(self, prompt: str, settings: Generation) -> Completion:
        dumped = settings.model_dump(exclude={"messages"}, exclude_none=True)
        messages = (
            settings.messages
            if settings.messages is not None
            else [{"role": "user", "content": prompt}]
        )
        payload = {
            "model": self.model,
            "messages": messages,
            **dumped,
        }
        request = urllib.request.Request(
            f"http://{self.host}:{self.port}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        start = time.monotonic()
        with urllib.request.urlopen(request, timeout=7200) as response:
            value = json.load(response)
        choice = value["choices"][0]
        message = choice["message"]
        usage = value.get("usage") or {}
        return Completion(
            message.get("content") or "",
            int(usage["completion_tokens"]),
            time.monotonic() - start,
            message.get("reasoning_content") or message.get("reasoning") or "",
            finish_reason=str(choice.get("finish_reason") or ""),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
        )


class LinguaDetector:
    def __init__(self) -> None:
        from lingua import LanguageDetectorBuilder

        self.detector = (
            LanguageDetectorBuilder.from_all_languages().with_low_accuracy_mode().build()
        )

    def vietnamese(self, text: str) -> bool:
        from lingua import Language as DetectedLanguage

        return bool(self.detector.detect_language_of(text) == DetectedLanguage.VIETNAMESE)


class DockerJudge:
    def __init__(self, config: JudgeConfig) -> None:
        self.config = config
        # Record the immutable local image ID, not only a mutable Docker tag.
        self.image_id = subprocess.check_output(
            ["docker", "image", "inspect", "--format={{.Id}}", config.image], text=True
        ).strip()

    def command(self, folder: Path, memory: int, readonly: bool, scratch_mb: int = 64) -> list[str]:
        if sys.platform == "win32":
            raise RuntimeError("Docker judge runs only on A6000 Linux")
        return [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=64",
            f"--cpus={self.config.cpus}",
            f"--memory={memory}m",
            f"--memory-swap={memory}m",
            f"--user={os.getuid()}:{os.getgid()}",
            f"--tmpfs=/tmp:rw,nosuid,nodev,size={scratch_mb}m",
            "-v",
            f"{folder}:/work:{'ro' if readonly else 'rw'}",
            "-w",
            "/work",
            "-i",
            self.image_id,
        ]

    def _compile_cpp(self, folder: Path) -> Judgment | None:
        try:
            result = self.invoke(
                folder,
                self.config.compile_memory_mb,
                False,
                [
                    "g++",
                    "-std=c++17",
                    "-DONLINE_JUDGE",
                    "-O2",
                    "-pipe",
                    "main.cpp",
                    "-o",
                    "main",
                ],
                timeout=self.config.compile_seconds,
            )
        except subprocess.TimeoutExpired:
            return Judgment("CE")
        if result.returncode == 125:
            raise RuntimeError("Docker compile infrastructure failure")
        if result.returncode:
            return Judgment("CE")
        return None

    def _execute_judge(
        self, folder: Path, problem: Problem, language: Language
    ) -> Judgment:
        limit = output_limit(problem, self.config)
        payload = {
            "language": language,
            "tests": [t.model_dump() for t in problem.tests],
            "seconds": problem.time_limit,
            "memory_mb": problem.memory_limit,
            "output_bytes": limit,
        }
        serialized = json.dumps(payload)
        scratch_mb = max(
            64,
            math.ceil(
                (limit + max(len(test.input.encode("utf-8")) for test in problem.tests))
                / 1048576
            )
            + 8,
        )
        controller_mb = max(64, math.ceil(len(serialized.encode()) * 4 / 1048576) + scratch_mb)
        execution = self.invoke(
            folder,
            problem.memory_limit + controller_mb,
            True,
            ["python3", "/opt/judge.py"],
            input=serialized,
            scratch_mb=scratch_mb,
            timeout=(problem.time_limit + 2) * len(problem.tests) + 60,
        )
        if execution.returncode:
            raise RuntimeError(f"Docker judge infrastructure failure ({execution.returncode})")
        value: Json = json.loads(execution.stdout)
        index = value.get("failing_index")
        return Judgment(
            value["verdict"],
            problem.tests[index] if index is not None else None,
            str(value.get("actual", "")),
        )

    def evaluate(self, problem: Problem, code: str, language: Language) -> Judgment:
        with tempfile.TemporaryDirectory(prefix="gx-judge-") as temp:
            folder = Path(temp)
            source = folder / ("main.cpp" if language == "cpp" else "main.py")
            source.write_text(code, encoding="utf-8")
            if language == "cpp":
                compile_result = self._compile_cpp(folder)
                if compile_result is not None:
                    return compile_result
            return self._execute_judge(folder, problem, language)

    def invoke(
        self,
        folder: Path,
        memory: int,
        readonly: bool,
        args: list[str],
        timeout: float,
        input: str = "",
        scratch_mb: int = 64,
    ) -> subprocess.CompletedProcess[str]:
        name = f"gx-judge-{uuid.uuid4().hex}"
        command = self.command(folder, memory, readonly, scratch_mb)
        command[2:2] = ["--name", name]
        try:
            return subprocess.run(
                command + args,
                input=input,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            # Killing the CLI alone leaves its container running. Remove only ours.
            subprocess.run(
                ["docker", "rm", "--force", name],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
            raise


def output_limit(problem: Problem, config: JudgeConfig) -> int:
    """A safety floor must never truncate the official answer itself."""
    expected = max(len(test.output.encode("utf-8")) for test in problem.tests)
    return max(config.output_bytes, expected * 2 + 4096)
