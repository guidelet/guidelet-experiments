"""Static conformance checks: production and fake adapters satisfy the same ports."""

from pathlib import Path

from gx.adapters.baseline_hf import BaselineHF
from gx.adapters.baseline_serving import ManagedVllm
from gx.adapters.commands import SubprocessRunner
from gx.adapters.hf_tracking import HuggingFaceTrackingSink
from gx.adapters.tensorboard import TensorBoardSink
from gx.modules.judge.adapters import (
    FileJudgeResultSink,
    FilePauseSignal,
    HumanLabelCsv,
    JsonlItemSource,
    ManagedVllmJudgeClient,
    NvidiaVramVerifier,
)
from gx.modules.judge.ports import (
    HumanLabelSource,
    JudgeItemSource,
    JudgeModelClient,
    JudgeResultSink,
    PauseSignal,
    Rubric,
    VramVerifier,
)
from gx.modules.judge.rubrics import BaremV14Rubric
from gx.ports import Hub, ModelSource, Runtime, Storage, TrackingSink, TrackingStore
from gx.rl1.policies import HeuristicPolicy, NonePolicy, Policy, RandomPolicy, WhatPolicy
from gx.serving_env import StorageCachePaths
from gx.tracking_composite import CompositeTrackingStore
from tests.fakes import FakeClock, FakeHub, FakeModelSource, FakeRuntime, FakeStorage, FakeStore

hub: Hub = FakeHub()
runtime: Runtime = FakeRuntime()
storage: Storage = FakeStorage()
tracking: TrackingStore = FakeStore()
composite_tracking: TrackingStore = CompositeTrackingStore(FakeStore(), FakeClock())
tensorboard_sink: TrackingSink = TensorBoardSink(Path("runs"))
hf_tracking_sink: TrackingSink = HuggingFaceTrackingSink(FakeHub(), FakeStore(), Path("runs"))
model_source: ModelSource = FakeModelSource()
baseline_hf_source: ModelSource = BaselineHF(
    None,
    cache_paths=StorageCachePaths.from_storage_root("build/hf-cache"),
    disk_margin_gb=5.0,
    disk_free_bytes=lambda _p: 1024**3,
)
none_policy: Policy = NonePolicy()
what_policy: Policy = WhatPolicy()
random_policy: Policy = RandomPolicy()
heuristic_policy: Policy = HeuristicPolicy()

_MIN_BAREM = (
    "## Template thi đấu\n## B1.\n## B2.\n## B3.\n## Bảng tra ký hiệu đề\n"
)
judge_rubric: Rubric = BaremV14Rubric(
    _MIN_BAREM, "{{rubric_sections}}", "{{numbered_code}}"
)
judge_item_source: JudgeItemSource = JsonlItemSource(Path("unused.jsonl"))
judge_human_labels: HumanLabelSource = HumanLabelCsv(Path("unused.csv"))
judge_result_sink: JudgeResultSink = FileJudgeResultSink(Path("unused.jsonl"))
judge_pause_signal: PauseSignal = FilePauseSignal(Path("unused.pause"))
judge_vram_verifier: VramVerifier = NvidiaVramVerifier(SubprocessRunner())


def _unused_vllm() -> ManagedVllm:
    raise NotImplementedError


judge_model_client: JudgeModelClient = ManagedVllmJudgeClient(_unused_vllm)
