import zipfile

import pytest

from gx.adapters.spreadsheet import export_xlsx
from gx.catalog import RunCatalog, make_record, parse_csv, records_csv
from gx.report import export, rebuild
from tests.fakes import FakeHub, FakeStore


def meta(run_id, parent=None, seed=1):
    return {
        "mlflow_run_id": run_id,
        "config": {"module": "codegen", "name": "smoke", "parent_run": parent, "seed": seed},
        "created_at": "2026-11-05T00:00:00Z",
        "commit": "a" * 40,
    }


def test_parent_diff_delta_and_unique_row():
    hub, store = FakeHub(), FakeStore()
    catalog = RunCatalog(hub, store)
    first, second = "a" * 32, "b" * 32
    catalog.record(meta(first), {"accuracy": 0.5}, "FINISHED")
    catalog.record(meta(second, first, 2), {"accuracy": 0.7, "loss": 0.3}, "FINISHED")
    row = hub.records[second]
    assert row["parent_run"] == first
    assert row["diff_vs_parent"]["seed"] == {"before": 1, "after": 2}
    assert row["metric_delta"]["accuracy"] == pytest.approx(0.2)
    assert "loss" not in row["metric_delta"]
    catalog.record(meta(second, first, 2), {"accuracy": 0.7, "loss": 0.3}, "FINISHED")
    assert len(parse_csv(records_csv(hub.records))) == 2
    with pytest.raises(ValueError, match="replace"):
        catalog.record(meta(second, first, 3), {"accuracy": 0.7}, "FINISHED")


def test_catalog_retries_cas_conflict():
    hub, store = FakeHub(), FakeStore()
    hub.conflicts = 1
    RunCatalog(hub, store).record(meta("a" * 32), {}, "FAILED")
    assert list(hub.records) == ["a" * 32]
    assert hub.records["a" * 32]["status"] == "FAILED"


def test_report_unions_hf_mlflow_and_rebuilds_parent(tmp_path):
    hub, store = FakeHub(), FakeStore()
    archived = "f" * 32
    hub.records[archived] = make_record(meta(archived), {"accuracy": 0.5}, "FINISHED")
    run = store.create("codegen", {})
    store.meta[run.run_id] = meta(run.run_id, archived, 2)
    store.metrics(run.run_id, {"accuracy": 0.8})
    rows = rebuild(store, hub)
    assert set(rows) == {archived, run.run_id}
    assert rows[run.run_id]["metric_delta"]["accuracy"] == pytest.approx(0.3)
    output = tmp_path / "report.xlsx"
    export(rows, output, export_xlsx)
    assert len(parse_csv(output.with_suffix(".csv").read_text(encoding="utf-8"))) == 2
    with zipfile.ZipFile(output) as book:
        strings = book.read("xl/sharedStrings.xml").decode()
        assert "parent_run" in strings and archived in strings
        assert "<f>" not in book.read("xl/worksheets/sheet1.xml").decode()
    with pytest.raises(FileExistsError):
        export(rows, output, export_xlsx)


def test_report_rejects_missing_parent():
    hub, store = FakeHub(), FakeStore()
    run = store.create("codegen", {})
    store.meta[run.run_id] = meta(run.run_id, "f" * 32)
    with pytest.raises(ValueError, match="Missing parent"):
        rebuild(store, hub)


def test_report_keeps_prepared_run_without_inventing_lineage():
    hub, store = FakeHub(), FakeStore()
    run = store.create("codegen", {})
    store.terminate(run.run_id, failed=True)
    row = rebuild(store, hub)[run.run_id]
    assert row["status"] == "FAILED"
    assert row["config"] == {"metadata_unavailable": True}
    assert row["git_commit"] == "" and row["metric_delta"] == {}


def test_template_failure_records_failed_run_without_completion(tmp_path):
    import yaml

    from gx.run import RunLifecycle
    from tests.fakes import services

    class FailingRun(RunLifecycle):
        def work(self, config, dataset, directory, tracker):
            raise ValueError("executor failed")

    config = tmp_path / "fail.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "module": "codegen",
                "name": "failure",
                "kind": "smoke",
                "dataset": {"source": "synthetic"},
            }
        )
    )
    deps, store, hub = services(tmp_path)
    with pytest.raises(ValueError, match="executor failed"):
        FailingRun(deps).run(config)
    run = store.list_runs()[0]
    directory = next((tmp_path / "runs/codegen").iterdir())
    assert run.status == "FAILED" and hub.records[run.run_id]["status"] == "FAILED"
    assert (directory / "failed.json").exists()
    assert not (directory / "finished.json").exists()


def test_hf_adapter_rejects_existing_public_repo(tmp_path):
    from types import SimpleNamespace

    from gx.adapters.huggingface import HuggingFaceAdapter

    class Client:
        def create_repo(self, **kwargs):
            pass

        def repo_info(self, **kwargs):
            return SimpleNamespace(private=False)

        def upload_folder(self, **kwargs):
            raise AssertionError("must not upload to public repo")

    adapter = HuggingFaceAdapter(None, Client())
    assert adapter.token is False
    with pytest.raises(ValueError, match="public"):
        adapter.publish(tmp_path, "guidelet/test", "dataset", "freeze-test")
