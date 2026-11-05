"""Static conformance checks: production and fake adapters satisfy the same ports."""

from gx.ports import Hub, Runtime, Storage, TrackingStore
from gx.rl1.policies import HeuristicPolicy, NonePolicy, Policy, RandomPolicy, WhatPolicy
from tests.fakes import FakeHub, FakeRuntime, FakeStorage, FakeStore

hub: Hub = FakeHub()
runtime: Runtime = FakeRuntime()
storage: Storage = FakeStorage()
tracking: TrackingStore = FakeStore()
none_policy: Policy = NonePolicy()
what_policy: Policy = WhatPolicy()
random_policy: Policy = RandomPolicy()
heuristic_policy: Policy = HeuristicPolicy()
