"""Static conformance checks: production and fake adapters satisfy the same ports."""

from pathlib import Path

from gx.adapters.hf_tracking import HuggingFaceTrackingSink
from gx.adapters.tensorboard import TensorBoardSink
from gx.ports import Hub, Runtime, Storage, TrackingSink, TrackingStore
from gx.rl1.policies import HeuristicPolicy, NonePolicy, Policy, RandomPolicy, WhatPolicy
from gx.tracking_composite import CompositeTrackingStore
from tests.fakes import FakeClock, FakeHub, FakeRuntime, FakeStorage, FakeStore

hub: Hub = FakeHub()
runtime: Runtime = FakeRuntime()
storage: Storage = FakeStorage()
tracking: TrackingStore = FakeStore()
composite_tracking: TrackingStore = CompositeTrackingStore(FakeStore(), FakeClock())
tensorboard_sink: TrackingSink = TensorBoardSink(Path("runs"))
hf_tracking_sink: TrackingSink = HuggingFaceTrackingSink(FakeHub(), FakeStore(), Path("runs"))
none_policy: Policy = NonePolicy()
what_policy: Policy = WhatPolicy()
random_policy: Policy = RandomPolicy()
heuristic_policy: Policy = HeuristicPolicy()
