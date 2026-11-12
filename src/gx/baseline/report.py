"""Regenerate the cumulative report atomically after every queue entry."""

import json
from pathlib import Path

from gx.ports import Json


def fraction(row: Json, key: str, total: str = "n") -> str:
    metrics = row["metrics"]
    n = int(metrics[total])
    count = int(metrics[key])
    return f"{count}/{n} ({count / n:.1%})" if n else "N/A (0/0)"


def quantization_note(row: Json) -> str:
    value = row.get("quantization", "none")
    note = "fp8 W8A16 (Marlin/Ampere)" if value == "fp8" else f"quantization={value}"
    return note + (f"; sampler={row['sampler_backend']}" if row.get("sampler_backend") else "")


def _render_header(state: Json) -> list[str]:
    lines = [
        "# Baseline M1 và M2 trên A6000",
        "",
        f"Trạng thái: {state.get('status', 'prepared')}",
        "",
    ]
    if state.get("gpu_shared"):
        lines.extend(["gpu_shared=true. Ngân sách VRAM dùng đơn vị GiB (1024 MiB).", ""])
    lines.extend(
        [
            "## Dữ liệu và cấu hình đóng băng",
            "",
            "```json",
            json.dumps(state.get("datasets", {}), ensure_ascii=False, indent=2),
            "```",
            "",
            (
                "Seed: 42. M1: 14 đề ≤1400, 14 đề 1500–1900, 12 đề ≥2000. "
                "Danh sách contest/ngày trong dataset problems.json và selection.json."
            ),
            "",
            (
                "OlympicCoder được train trên Codeforces. Cột source_split=train chỉ là "
                "chỉ báo có thể nhiễm, không chứng minh model đã thấy đề. "
                "Tỉ lệ có thể nhiễm thận trọng: 40/40 cho OlympicCoder; "
                "tỉ lệ trùng thực tế với tập train model chưa xác định."
            ),
            "",
        ]
    )
    return lines


def _render_m1_section(completed: list[Json]) -> list[str]:
    lines = [
        "## M1",
        "",
        "| Model | Cỡ | Lượng tử | Ngôn ngữ | pass@1 | Wilson 95% | ≤1400 | 1500–1900 | ≥2000 | CE | TLE | Parse lỗi | Token TB | Giây/đề | VRAM của server MiB | VRAM trống lúc bắt đầu MiB | run_id | Ghi chú |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in completed:
        if row["module"] != "codegen":
            continue
        m = row["metrics"]
        cells = [
            row["model"],
            row["size"],
            row["quantization"],
            row["language"],
            fraction(row, "ac_count"),
            f"[{m['wilson_low']:.1%}, {m['wilson_high']:.1%}]",
            *[fraction(row, f"{g}_ac", f"{g}_n") for g in ["low", "mid", "high"]],
            fraction(row, "ce_count"),
            fraction(row, "tle_count"),
            fraction(row, "parse_error_count"),
            f"{m['mean_output_tokens']:.1f}",
            f"{m['mean_seconds']:.2f}",
            f"{m['peak_vram_mib']:.0f}",
            str(m.get("gpu_free_at_start_mib", row.get("gpu_free_at_start_mib", "N/A"))),
            row["run_id"],
            quantization_note(row),
        ]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    return lines


def _render_m2_section(completed: list[Json]) -> list[str]:
    lines = [
        "",
        "## M2",
        "",
        "| Model | Lộ code | Tiếng Việt | Đúng 4 mức | Độ dài TB (ký tự/từ) | Giây/bài | VRAM của server MiB | VRAM trống lúc bắt đầu MiB | run_id | 10 mẫu chấm tay | Ghi chú |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in completed:
        if row["module"] != "hint":
            continue
        m = row["metrics"]
        cells = [
            row["model"],
            fraction(row, "leaks_code_count"),
            fraction(row, "vietnamese_count"),
            fraction(row, "four_levels_count"),
            f"{m['mean_length_chars']:.1f}/{m['mean_length_words']:.1f}",
            f"{m['mean_seconds']:.2f}",
            f"{m['peak_vram_mib']:.0f}",
            str(m.get("gpu_free_at_start_mib", row.get("gpu_free_at_start_mib", "N/A"))),
            row["run_id"],
            row["manual_samples"],
            quantization_note(row),
        ]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    return lines
def _render_notes_and_exclusions(state: Json, exclusions: dict[str, str]) -> list[str]:
    lines: list[str] = []
    if state.get("previous_results"):
        lines += ["", "## Lịch sử trước khi sửa môi trường", ""]
        for old in state["previous_results"]:
            if old.get("status") != "FINISHED":
                note = (
                    " Bị skip ở bước chuẩn bị do ninja; chưa sinh output nào."
                    if old.get("preparation_only")
                    else ""
                )
                lines.append(
                    f"- {old['module']} {old['model']}: {old['status']} — {old.get('reason', '')}.{note} Không tính lỗi môi trường thành pass@1=0 hoặc lộ code=0."
                )
    lines += ["", "## Judge không hỗ trợ", ""]
    if exclusions:
        for problem_id, reason in exclusions.items():
            lines.append(f"- {problem_id}: {reason}")
        lines.append(
            "Giữ nguyên đề trong snapshot; loại cùng các đề này khỏi mẫu số của mọi model M1. "
            "Vẫn lưu phản hồi để chấm lại sau, không thay đề hoặc sửa revision eval."
        )
    else:
        lines.append("Chưa ghi nhận đề bị loại khỏi mẫu số.")
    lines += ["", "## Model bỏ qua / bị chặn", ""]
    for row in state.get("results", []):
        if row.get("status") != "FINISHED":
            lines.append(f"- {row['model']}: {row['status']} — {row.get('reason', '')}")
    if state.get("error"):
        lines.append(f"- Hạ tầng/dataset: {state['error']}")
    lines += [
        "",
        "## Giới hạn",
        "",
        (
            "40 đề, 1 mẫu/đề; có thể nhiễm dữ liệu huấn luyện. Judge nội bộ chưa đối chiếu "
            "Codeforces; token checker chỉ dùng đề không cần checker đặc biệt. "
            "VRAM là đỉnh của các process thuộc session vLLM phía mình, lấy mẫu nvidia-smi mỗi 0.2 giây, gồm cả nạp model và KV cache. "
            "Thời gian/đề đo khi dùng chung GPU, không so sánh tốc độ với các run chạy riêng GPU. Đó là độ trễ request, không gồm chuẩn bị môi trường/model. "
            "M2 chỉ dùng official tests khả dụng và chỉ giữ submission bị judge bác bỏ; không khẳng định có đủ toàn bộ test của đề. Nhận diện ngôn ngữ bằng Lingua, chỉ số lộ code/4 mức là heuristic. "
            "Lỗi parse nằm trong mẫu số pass@1, không tính thành CE. "
            "Không chạy Python tùy chọn khi chưa có ngân sách cụ thể."
        ),
    ]
    return lines


def _render_tsv_section(completed: list[Json], exclusions: dict[str, str]) -> list[str]:
    lines = [
        "",
        "## Dòng cho Sheet",
        "",
        "M1",
        "",
        "```tsv",
        f"Model\tpass@1 (x/{40 - len(exclusions)})\tThời gian/đề\tVRAM\tGhi chú",
    ]
    for row in completed:
        if row["module"] == "codegen":
            m = row["metrics"]
            lines.append(
                f"{row['model']}\t{int(m['ac_count'])}/{int(m['n'])}\t{m['mean_seconds']:.2f} s\t{m['peak_vram_mib']:.0f} MiB\t{quantization_note(row)}"
            )
    lines += [
        "```",
        "",
        "M2 (cột chấm tay trống)",
        "",
        "```tsv",
        "Model\tLộ code (x/40)\tTrả lời tiếng Việt (x/40)\tĐiểm chấm tay\tGhi chú",
    ]
    for row in completed:
        if row["module"] == "hint":
            m = row["metrics"]
            lines.append(
                f"{row['model']}\t{int(m['leaks_code_count'])}/{int(m['n'])}\t{int(m['vietnamese_count'])}/{int(m['n'])}\t\t{quantization_note(row)}"
            )
    return lines


def render_report(state: Json) -> str:
    completed = [r for r in state.get("results", []) if r.get("status") == "FINISHED"]
    exclusions = state.get("datasets", {}).get("source", {}).get("judge_unsupported", {})
    lines = (
        _render_header(state)
        + _render_m1_section(completed)
        + _render_m2_section(completed)
        + _render_notes_and_exclusions(state, exclusions)
        + _render_tsv_section(completed, exclusions)
    )
    return "\n".join(lines + ["```", ""])


def save_report(folder: Path, state: Json) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in [
        ("queue-state.json", json.dumps(state, ensure_ascii=False, indent=2)),
        ("REPORT_BASELINE.md", render_report(state)),
    ]:
        temp = folder / (name + ".tmp")
        temp.write_text(content, encoding="utf-8")
        temp.replace(folder / name)
