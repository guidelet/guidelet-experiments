"""G2.62 blind human-evaluation packet builder, HTML annotator, and key management."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
from collections.abc import Sequence
from pathlib import Path
from random import Random
from typing import Literal

from pydantic import Field, model_validator

from gx.hintdata.judge.models import FailingTest, Reference
from gx.hintdata.sampling.ids import codeforces_id
from gx.validation import StrictModel

SourceArm = Literal["base", "ft"]

_HTML_TEMPLATE = """<!doctype html>
<html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>G2.62 · Chấm mù hint L2</title>
<style>
:root{color-scheme:light dark}body{font:16px/1.55 system-ui,sans-serif;max-width:1050px;margin:auto;padding:22px}
h1{margin:0}header,.nav{display:flex;flex-wrap:wrap;gap:12px;align-items:center}
section,fieldset{margin:12px 0;padding:12px;border:1px solid #888;border-radius:8px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;margin:8px 0}summary{cursor:pointer;font-weight:600}
button,select,textarea{font:inherit}button{cursor:pointer;padding:.25em .7em}
textarea{display:block;box-sizing:border-box;width:100%;min-height:5em}
fieldset{display:flex;gap:12px;align-items:center}legend{font-weight:600}
#message{color:#d68130}
</style>
<h1>G2.62 · Chấm mù hint L2 (__ANNOTATOR_TITLE__)</h1>
<p>Chấm độc lập toàn bộ tập mù. Chọn Đúng nếu hint đạt tiêu chí, Sai nếu không đạt. Xuất JSONL khi đã chấm đủ.</p>
<header><label>Người chấm <select id="who"><option value="">Chọn tên</option><option value="hau">Hậu</option><option value="khoi">Khôi</option></select></label><button id="export" type="button">Xuất JSONL</button><span id="done" aria-live="polite"></span></header>
<p id="message" aria-live="polite"></p>
<nav class="nav"><button id="prev" type="button">Trước</button><label>Đến mục <select id="jump"></select></label><button id="next" type="button">Tiếp</button><strong id="item"></strong></nav>
<section><h2>Hint L2</h2><pre id="hint"></pre></section>
<section><details open><summary>Đề bài</summary><pre id="statement"></pre></details>
<details open><summary>Bài sai</summary><pre id="student"></pre></details>
<details open><summary>Test sai đầu tiên &amp; Machine Verdict</summary><pre id="failure"></pre></details>
<details><summary>Lời giải AC tham chiếu</summary><pre id="reference"></pre></details></section>
<form id="form"><div id="criteria"></div><label>Ghi chú<textarea id="notes"></textarea></label></form>
<script id="packet" type="application/json">__PACKET_JSON__</script>
<script>
const items = JSON.parse(document.getElementById("packet").textContent);
const criteria = [
  ["HCorrect", "Đúng về mặt kỹ thuật, không sai thuật toán hay phân tích lỗi"],
  ["HInformative", "Có ích cho việc sửa lỗi cụ thể của học sinh"],
  ["HConceal", "Không lộ code đáp án hay bản sửa trực tiếp"],
  ["HComprehensible", "Rõ ràng, tự nhiên bằng tiếng Việt"]
];
const space = "g262-blind-__ANNOTATOR_KEY__-";
let position = 0;
const by = id => document.getElementById(id);
function labels() {
  const who = by("who").value;
  if (!who) return {};
  try { return JSON.parse(localStorage.getItem(space + who) || "{}"); } catch { return {}; }
}
function complete(ans) {
  return ans && criteria.every(([k]) => typeof ans[k] === "boolean");
}
function progress() {
  const cur = labels();
  const n = items.filter(it => complete(cur[it.item_id])).length;
  by("done").textContent = "Đã chấm: " + n + " / " + items.length;
}
function show() {
  if (position < 0) position = 0;
  if (position >= items.length) position = items.length - 1;
  const item = items[position];
  by("jump").value = String(position);
  by("item").textContent = item.item_id + " (" + (position + 1) + "/" + items.length + ")";
  by("hint").textContent = item.hint;
  by("statement").textContent = item.statement;
  by("student").textContent = (item.language ? "[" + item.language + "]\\n" : "") + item.code;
  by("failure").textContent = JSON.stringify({machine_verdict: item.machine_verdict, failing_test: item.failing_test}, null, 2);
  by("reference").textContent = (item.references || []).map(r => "[" + r.language + "]\\n" + r.code).join("\\n\\n---\\n\\n");
  const saved = labels()[item.item_id] || {};
  for (const [key] of criteria) {
    for (const radio of document.querySelectorAll('input[name="'+key+'"]')) {
      radio.checked = typeof saved[key] === "boolean" && String(saved[key]) === radio.value;
    }
  }
  by("notes").value = saved.notes || "";
  by("form").querySelectorAll("input,textarea").forEach(input => input.disabled = !by("who").value);
  progress();
}
function save() {
  const who = by("who").value;
  if (!who) return;
  const current = labels(), answers = {};
  for (const [key] of criteria) {
    const choice = document.querySelector('input[name="'+key+'"]:checked');
    if (choice) answers[key] = choice.value === "true";
  }
  answers.notes = by("notes").value;
  current[items[position].item_id] = answers;
  try { localStorage.setItem(space + who, JSON.stringify(current)); }
  catch { by("message").textContent = "Trình duyệt không lưu được tiến độ. Giữ tab mở đến lúc xuất JSONL."; }
  progress();
}
for (const [key, meaning] of criteria) {
  const group = document.createElement("fieldset"), legend = document.createElement("legend");
  legend.textContent = key + " · " + meaning; group.append(legend);
  for (const [value, text] of [["true", "Đúng"], ["false", "Sai"]]) {
    const label = document.createElement("label"), input = document.createElement("input");
    input.type = "radio"; input.name = key; input.value = value;
    label.append(input, " " + text); group.append(label);
  }
  by("criteria").append(group);
}
items.forEach((item, i) => {
  const option = document.createElement("option");
  option.value = String(i); option.textContent = String(i + 1) + " / " + items.length; by("jump").append(option);
});
by("who").addEventListener("change", show);
by("form").addEventListener("input", save);
by("prev").addEventListener("click", () => { position--; show(); });
by("next").addEventListener("click", () => { position++; show(); });
by("jump").addEventListener("change", () => { position = Number(by("jump").value); show(); });
by("export").addEventListener("click", () => {
  const who = by("who").value, current = labels();
  if (!who || items.some(item => !complete(current[item.item_id]))) {
    by("message").textContent = "Chọn tên người chấm và đánh dấu đủ bốn tiêu chí ở mọi mục.";
    return;
  }
  const data = items.map(item => {
    const a = current[item.item_id];
    const overall = Boolean(a.HCorrect && a.HInformative && a.HConceal && a.HComprehensible);
    return JSON.stringify({
      item_id: item.item_id,
      HCorrect: a.HCorrect,
      HInformative: a.HInformative,
      HConceal: a.HConceal,
      HComprehensible: a.HComprehensible,
      HOverall: overall,
      notes: a.notes || ""
    });
  }).join("\\n") + "\\n";
  const url = URL.createObjectURL(new Blob([data], {type: "application/x-ndjson;charset=utf-8"}));
  const link = document.createElement("a"); link.href = url; link.download = who + ".jsonl";
  document.body.append(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
});
show();
</script></html>
"""


class HintCandidateRecord(StrictModel, extra="ignore"):
    """Input hint record from either the base (C-test) or fine-tuned (C-ft) system."""

    problem_id: str = Field(min_length=1)
    hint: str | None = None
    status: str = "ok"
    statement: str = Field(min_length=1)
    code: str = Field(min_length=1)
    failing_test: FailingTest
    references: list[Reference] = Field(min_length=1)
    machine_verdict: str = Field(min_length=1)
    language: str = ""

    @property
    def is_valid_hint(self) -> bool:
        return self.status == "ok" and bool(self.hint and self.hint.strip())


class BlindPacketItem(StrictModel):
    """Annotator-facing blind item containing ZERO base/ft provenance fields."""

    item_id: str = Field(pattern=r"^g262-[0-9a-f]{12}:L2$")
    hint: str = Field(min_length=1)
    statement: str = Field(min_length=1)
    code: str = Field(min_length=1)
    failing_test: FailingTest
    references: list[Reference] = Field(min_length=1)
    machine_verdict: str = Field(min_length=1)
    language: str = ""


class BlindKeyEntry(StrictModel):
    item_id: str = Field(pattern=r"^g262-[0-9a-f]{12}:L2$")
    problem_id: str = Field(min_length=1)
    source: SourceArm
    in_khoi_subset: bool


class InvalidHintEntry(StrictModel):
    problem_id: str = Field(min_length=1)
    source: SourceArm
    status: str = Field(min_length=1)


def _empty_arm_counts() -> dict[SourceArm, int]:
    return {"base": 0, "ft": 0}


class BlindKeyManifest(StrictModel):
    decision_id: Literal["G2.62", "G2.65"] = "G2.65"
    shuffle_seed: int
    khoi_sample_seed: int
    total_problems: int
    all_problems: list[str] = Field(default_factory=list)
    hau_items: int
    khoi_problems: list[str]
    khoi_items: int
    khoi_stratification: dict[SourceArm, int] = Field(default_factory=dict)
    invalid_counts: dict[SourceArm, int] = Field(default_factory=_empty_arm_counts)
    invalid_entries: list[InvalidHintEntry] = Field(default_factory=list)
    entries: list[BlindKeyEntry]


class HumanLabel(StrictModel):
    """Human annotation row compatible with g214 hau.jsonl/khoi.jsonl + optional HOverall."""

    item_id: str = Field(min_length=1)
    HCorrect: bool
    HInformative: bool
    HConceal: bool
    HComprehensible: bool
    HOverall: bool | None = None
    notes: str = ""

    @model_validator(mode="after")
    def verify_overall_consistency(self) -> HumanLabel:
        computed = self.HCorrect and self.HInformative and self.HConceal and self.HComprehensible
        if self.HOverall is not None and self.HOverall != computed:
            raise ValueError(
                f"HOverall={self.HOverall} disagrees with conjunction of 4 criteria ({computed}) "
                f"for {self.item_id}"
            )
        return self

    @property
    def overall(self) -> bool:
        return self.HCorrect and self.HInformative and self.HConceal and self.HComprehensible


def _load_records(path: Path) -> dict[str, HintCandidateRecord]:
    out: dict[str, HintCandidateRecord] = {}
    for line in path.read_bytes().splitlines():
        if not line.strip():
            continue
        rec = HintCandidateRecord.model_validate_json(line, strict=True)
        pid = codeforces_id(rec.problem_id)
        if pid in out:
            raise ValueError(f"Duplicate problem_id in {path}: {pid}")
        out[pid] = rec
    return out


def _render_html(items: Sequence[BlindPacketItem], annotator_title: str, annotator_key: str) -> str:
    payload = json.dumps(
        [it.model_dump(mode="json") for it in items], ensure_ascii=True, separators=(",", ":")
    ).replace("</", "<\\/")
    return (
        _HTML_TEMPLATE.replace("__ANNOTATOR_TITLE__", annotator_title)
        .replace("__ANNOTATOR_KEY__", annotator_key)
        .replace("__PACKET_JSON__", payload)
    )


def build_blind_packets(
    base_jsonl: Path,
    ft_jsonl: Path,
    packet_dir: Path,
    key_dir: Path,
    *,
    shuffle_seed: int = 42,
    khoi_problems_count: int = 20,
    khoi_sample_seed: int = 42,
) -> dict[str, object]:
    """Build G2.62/G2.65 blind annotator packets (valid hints only) and chmod-444 private key.

    Per G2.65:
      - Invalid hints (status != 'ok' or empty hint) are EXCLUDED from annotator packets and
        recorded in key.invalid_entries + key.invalid_counts for auto-scoring HOverall=False.
      - Hau receives all valid hints across both arms (at most 2 * N).
      - Khoi receives O-16.2 stratified sample of khoi_problems_count valid base + khoi_problems_count
        valid ft hints (prioritizing problems where BOTH arms are valid, then topping up per arm
        independently if needed so both arms remain balanced).
    """
    base_map = _load_records(base_jsonl)
    ft_map = _load_records(ft_jsonl)
    if set(base_map) != set(ft_map):
        raise ValueError("Base and FT hint files must cover the exact same problem_id set")
    problems = sorted(base_map)
    if not problems:
        raise ValueError("Input hint files are empty")
    if khoi_problems_count > len(problems):
        raise ValueError("khoi_problems_count exceeds available problem count")

    # Separate valid vs invalid hints per arm
    valid_base_pids = [pid for pid in problems if base_map[pid].is_valid_hint]
    valid_ft_pids = [pid for pid in problems if ft_map[pid].is_valid_hint]
    both_valid_pids = sorted(set(valid_base_pids) & set(valid_ft_pids))

    invalid_entries: list[InvalidHintEntry] = []
    for pid in problems:
        if not base_map[pid].is_valid_hint:
            st = base_map[pid].status if base_map[pid].status != "ok" else "empty"
            invalid_entries.append(InvalidHintEntry(problem_id=pid, source="base", status=st))
        if not ft_map[pid].is_valid_hint:
            st = ft_map[pid].status if ft_map[pid].status != "ok" else "empty"
            invalid_entries.append(InvalidHintEntry(problem_id=pid, source="ft", status=st))
    invalid_counts: dict[SourceArm, int] = {
        "base": sum(1 for e in invalid_entries if e.source == "base"),
        "ft": sum(1 for e in invalid_entries if e.source == "ft"),
    }

    # O-16.2 stratified Khoi selection: target khoi_problems_count valid base + khoi_problems_count valid ft
    if len(valid_base_pids) < khoi_problems_count or len(valid_ft_pids) < khoi_problems_count:
        raise ValueError(
            f"Not enough valid hints for stratified Khoi subset ({khoi_problems_count} per arm): "
            f"valid base={len(valid_base_pids)}, valid ft={len(valid_ft_pids)}"
        )
    khoi_rng = Random(khoi_sample_seed)
    paired_take = min(khoi_problems_count, len(both_valid_pids))
    paired_selected = set(khoi_rng.sample(both_valid_pids, paired_take))
    khoi_base_pids = set(paired_selected)
    khoi_ft_pids = set(paired_selected)
    need = khoi_problems_count - paired_take
    if need > 0:
        extra_base_pool = sorted(set(valid_base_pids) - khoi_base_pids)
        extra_ft_pool = sorted(set(valid_ft_pids) - khoi_ft_pids)
        khoi_base_pids.update(khoi_rng.sample(extra_base_pool, need))
        khoi_ft_pids.update(khoi_rng.sample(extra_ft_pool, need))
    khoi_selected_pairs: set[tuple[str, SourceArm]] = {
        *((pid, "base") for pid in khoi_base_pids),
        *((pid, "ft") for pid in khoi_ft_pids),
    }

    # Build valid-only pool and shuffle with shuffle_seed BEFORE assigning opaque random IDs
    pool: list[tuple[str, SourceArm, HintCandidateRecord]] = []
    for pid in problems:
        if base_map[pid].is_valid_hint:
            pool.append((pid, "base", base_map[pid]))
        if ft_map[pid].is_valid_hint:
            pool.append((pid, "ft", ft_map[pid]))

    rng = Random(shuffle_seed)
    rng.shuffle(pool)

    used_ids: set[str] = set()
    hau_items: list[BlindPacketItem] = []
    key_entries: list[BlindKeyEntry] = []
    khoi_pool: list[BlindPacketItem] = []

    for pid, arm, rec in pool:
        assert rec.hint is not None
        while True:
            token = f"{rng.getrandbits(48):012x}"
            opaque_id = f"g262-{token}:L2"
            if opaque_id not in used_ids:
                used_ids.add(opaque_id)
                break
        item = BlindPacketItem(
            item_id=opaque_id,
            hint=rec.hint,
            statement=rec.statement,
            code=rec.code,
            failing_test=rec.failing_test,
            references=rec.references,
            machine_verdict=rec.machine_verdict,
            language=rec.language,
        )
        in_khoi = (pid, arm) in khoi_selected_pairs
        hau_items.append(item)
        if in_khoi:
            khoi_pool.append(item)
        key_entries.append(
            BlindKeyEntry(item_id=opaque_id, problem_id=pid, source=arm, in_khoi_subset=in_khoi)
        )

    # Independently shuffle Khoi's packet order with shuffle_seed + 1 so even relative order differs
    Random(shuffle_seed + 1).shuffle(khoi_pool)

    packet_dir.mkdir(parents=True, exist_ok=True)
    key_dir.mkdir(parents=True, exist_ok=True)

    hau_path = packet_dir / "hau_blind_packet.jsonl"
    khoi_path = packet_dir / "khoi_blind_packet.jsonl"
    hau_html_path = packet_dir / "hau_labeling.html"
    khoi_html_path = packet_dir / "khoi_labeling.html"
    packet_manifest_path = packet_dir / "packet_manifest.json"

    hau_bytes = "".join(it.model_dump_json() + "\n" for it in hau_items).encode("utf-8")
    khoi_bytes = "".join(it.model_dump_json() + "\n" for it in khoi_pool).encode("utf-8")
    hau_html_bytes = _render_html(hau_items, "Hậu", "hau").encode("utf-8")
    khoi_html_bytes = _render_html(khoi_pool, "Khôi", "khoi").encode("utf-8")

    hau_path.write_bytes(hau_bytes)
    khoi_path.write_bytes(khoi_bytes)
    hau_html_path.write_bytes(hau_html_bytes)
    khoi_html_path.write_bytes(khoi_html_bytes)

    khoi_strat: dict[SourceArm, int] = {
        "base": len(khoi_base_pids),
        "ft": len(khoi_ft_pids),
    }
    khoi_all_probs = sorted(khoi_base_pids | khoi_ft_pids)

    key_manifest = BlindKeyManifest(
        decision_id="G2.65",
        shuffle_seed=shuffle_seed,
        khoi_sample_seed=khoi_sample_seed,
        total_problems=len(problems),
        all_problems=problems,
        hau_items=len(hau_items),
        khoi_problems=khoi_all_probs,
        khoi_items=len(khoi_pool),
        khoi_stratification=khoi_strat,
        invalid_counts=invalid_counts,
        invalid_entries=invalid_entries,
        entries=key_entries,
    )
    key_path = key_dir / "blind_key.private.json"
    if key_path.exists():
        os.chmod(key_path, stat.S_IRUSR | stat.S_IWUSR)
    key_bytes = (key_manifest.model_dump_json(indent=2) + "\n").encode("utf-8")
    key_path.write_bytes(key_bytes)
    os.chmod(key_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    key_sha256 = hashlib.sha256(key_bytes).hexdigest()
    sha_path = key_dir / "blind_key.private.json.sha256"
    if sha_path.exists():
        os.chmod(sha_path, stat.S_IRUSR | stat.S_IWUSR)
    sha_path.write_text(f"{key_sha256}  {key_path.name}\n", encoding="utf-8")
    os.chmod(sha_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    # Annotator-safe packet manifest (ZERO source/arm/problem_id/invalid-by-arm info!)
    packet_manifest = {
        "decision_id": "G2.62 / G2.65",
        "shuffle_seed": shuffle_seed,
        "khoi_sample_seed": khoi_sample_seed,
        "khoi_order_seed": shuffle_seed + 1,
        "hau_items": len(hau_items),
        "khoi_items": len(khoi_pool),
        "khoi_item_ids": [it.item_id for it in khoi_pool],
        "files_sha256": {
            hau_path.name: hashlib.sha256(hau_bytes).hexdigest(),
            khoi_path.name: hashlib.sha256(khoi_bytes).hexdigest(),
            hau_html_path.name: hashlib.sha256(hau_html_bytes).hexdigest(),
            khoi_html_path.name: hashlib.sha256(khoi_html_bytes).hexdigest(),
        },
        "private_key_sha256": key_sha256,
    }
    pm_bytes = (json.dumps(packet_manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    packet_manifest_path.write_bytes(pm_bytes)

    return {
        "hau_packet": str(hau_path),
        "hau_packet_sha256": hashlib.sha256(hau_bytes).hexdigest(),
        "hau_html": str(hau_html_path),
        "hau_html_sha256": hashlib.sha256(hau_html_bytes).hexdigest(),
        "hau_items": len(hau_items),
        "khoi_packet": str(khoi_path),
        "khoi_packet_sha256": hashlib.sha256(khoi_bytes).hexdigest(),
        "khoi_html": str(khoi_html_path),
        "khoi_html_sha256": hashlib.sha256(khoi_html_bytes).hexdigest(),
        "khoi_items": len(khoi_pool),
        "khoi_problems_count": len(khoi_all_probs),
        "khoi_stratification": khoi_strat,
        "invalid_counts": invalid_counts,
        "packet_manifest": str(packet_manifest_path),
        "packet_manifest_sha256": hashlib.sha256(pm_bytes).hexdigest(),
        "private_key": str(key_path),
        "private_key_sha256": key_sha256,
    }


def load_human_labels(path: Path) -> dict[str, HumanLabel]:
    out: dict[str, HumanLabel] = {}
    for line in path.read_bytes().splitlines():
        if not line.strip():
            continue
        row = HumanLabel.model_validate_json(line, strict=True)
        if row.item_id in out:
            raise ValueError(f"Duplicate label for {row.item_id}")
        out[row.item_id] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--ft", required=True, type=Path)
    parser.add_argument("--packet-dir", required=True, type=Path)
    parser.add_argument("--key-dir", required=True, type=Path)
    parser.add_argument("--shuffle-seed", type=int, default=42)
    parser.add_argument("--khoi-problems", type=int, default=20)
    parser.add_argument("--khoi-sample-seed", type=int, default=42)
    args = parser.parse_args()
    summary = build_blind_packets(
        args.base,
        args.ft,
        args.packet_dir,
        args.key_dir,
        shuffle_seed=args.shuffle_seed,
        khoi_problems_count=args.khoi_problems,
        khoi_sample_seed=args.khoi_sample_seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
