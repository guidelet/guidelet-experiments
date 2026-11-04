"""Static conformance checks: production and fake adapters satisfy the same ports."""

from gx.ports import Hub, Runtime, Storage, TrackingStore
from tests.fakes import FakeHub, FakeRuntime, FakeStorage, FakeStore

hub: Hub = FakeHub()
runtime: Runtime = FakeRuntime()
storage: Storage = FakeStorage()
tracking: TrackingStore = FakeStore()
