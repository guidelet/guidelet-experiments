import pytest

from gx.gpu import GpuBudget
from gx.ops import checked_config, gpu_check, validate_run_id


class FakeCommands:
    def __init__(self, *outputs):
        self.outputs = iter(outputs)

    def output(self, args, cwd=None):
        return next(self.outputs)


@pytest.mark.parametrize("value", ["../secret.yaml", "/tmp/x.yaml", "configs/x.sh"])
def test_config_rejects_unsafe_paths(tmp_path, value):
    with pytest.raises(ValueError):
        checked_config(tmp_path, value)


def test_config_accepts_existing_yaml(tmp_path):
    target = tmp_path / "configs/codegen/smoke.yaml"
    target.parent.mkdir(parents=True)
    target.write_text("kind: smoke")
    assert checked_config(tmp_path, "configs/codegen/smoke.yaml") == target.relative_to(tmp_path)


@pytest.mark.parametrize("value", ["abc; touch /tmp/x", "../run", "A" * 32])
def test_run_id_rejects_injection(value):
    with pytest.raises(ValueError):
        validate_run_id(value)


def test_gpu_free():
    result = gpu_check(FakeCommands("RTX A6000, 49140, 49120", ""))
    assert result.free_mib == 49120


def test_gpu_unknown_process_is_not_a_rejection():
    result = gpu_check(
        FakeCommands("RTX A6000, 49140, 20289", "534953"), GpuBudget(vram_budget_gb=17)
    )
    assert result.compute_pids == (534953,)


def test_gpu_wrong_device():
    with pytest.raises(RuntimeError):
        gpu_check(FakeCommands("RTX 4090, 24000, 23000"))
