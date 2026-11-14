"""Sequential single-active serving provider guaranteeing no two models are loaded concurrently."""

from collections.abc import Callable, Mapping

from gx.ports import GpuSnapshot, ServingInference

__all__ = ["SequentialServingPool"]


class SequentialServingPool:
    """Manages multiple `ServingInference` factories while keeping at most one server active."""

    def __init__(self, factories: Mapping[str, Callable[[], ServingInference]]) -> None:
        self._factories = dict(factories)
        self._active_model_id: str | None = None
        self._active_server: ServingInference | None = None
        self._active_paused = False
        self._start_snapshots: dict[str, GpuSnapshot] = {}

    @property
    def active_model_id(self) -> str | None:
        return self._active_model_id

    @property
    def start_gpu_snapshots(self) -> dict[str, GpuSnapshot]:
        return dict(self._start_snapshots)

    def _record_snapshot(self, model_id: str, server: ServingInference) -> None:
        snap = server.start_gpu_snapshot
        if snap is not None and model_id not in self._start_snapshots:
            self._start_snapshots[model_id] = snap

    def acquire(self, model_id: str) -> ServingInference:
        if model_id not in self._factories:
            raise ValueError(f"Unknown model in serving pool: {model_id!r}")
        if self._active_model_id == model_id and self._active_server is not None:
            if self._active_paused:
                self.resume_active()
            return self._active_server
        self.close()
        server = self._factories[model_id]()
        self._active_model_id = model_id
        self._active_server = server
        self._active_paused = False
        try:
            server.start()
        except BaseException:
            try:
                server.close()
            finally:
                self._active_model_id = None
                self._active_server = None
            raise
        self._record_snapshot(model_id, server)
        return server

    def stop_active(self) -> None:
        if self._active_server is not None and not self._active_paused:
            self._active_server.stop()
            self._active_paused = True

    def resume_active(self) -> None:
        if self._active_server is not None and self._active_paused:
            self._active_server.start()
            self._active_paused = False
            if self._active_model_id is not None:
                self._record_snapshot(self._active_model_id, self._active_server)

    def close(self) -> None:
        if self._active_server is not None:
            server = self._active_server
            self._active_server = None
            self._active_model_id = None
            self._active_paused = False
            server.close()

