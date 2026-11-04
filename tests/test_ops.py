from unittest.mock import patch

import pytest

from gx.ops import checked_config, gpu_check, validate_run_id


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
    with patch("gx.ops.subprocess.check_output", side_effect=["RTX A6000, 49140, 20", ""]):
        gpu_check()


@pytest.mark.parametrize(
    "query,processes",
    [
        ("RTX A6000, 49140, 20000", ""),
        ("RTX A6000, 49140, 20", "1234"),
        ("RTX 4090, 24000, 20", ""),
    ],
)
def test_gpu_busy_or_wrong_device(query, processes):
    with (
        patch("gx.ops.subprocess.check_output", side_effect=[query, processes]),
        pytest.raises(RuntimeError),
    ):
        gpu_check()
