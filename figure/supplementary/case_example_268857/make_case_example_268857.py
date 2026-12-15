#!/usr/bin/env python3
"""Render a Nature-style, full-discussion example of one MDTBench case."""

from __future__ import annotations

import csv
import json
import re
import textwrap
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
DATASET_ROOT = PROJECT_ROOT / "publication/data/case_example"
OUT_DIR = PROJECT_ROOT / "publication/figures/supp_fig1"
LOG_DIR = PROJECT_ROOT / "publication/derived/supp_fig1"

CASE_ID = "10.1136/bcr-2025-268857"
CASE_STEM = "10.1136_bcr-2025-268857"
YEAR = "2025"
JOURNAL = "bmj"
ARTICLE_TITLE = (
    "Rare clinical convergence: pulmonary sarcoidosis with dilated "
    "cardiomyopathy and central myopathy"
)
CITATION = "Kan et al., BMJ Case Reports (2025), doi:10.1136/bcr-2025-268857"

TRANSCRIPT_PATH = DATASET_ROOT / "transcript.json"
EVIDENCE_PATH = DATASET_ROOT / "evidence_packet.json"
IMAGE_INDEX_PATH = DATASET_ROOT / "images.csv"

FIG_W = 7.09  # 180 mm
FIG_H = 13.75
INK = "#262626"
GREY = "#666666"
MID_GREY = "#A8A8A8"
LIGHT_GREY = "#E5E5E5"
PALE_GREY = "#F5F5F5"
BLUE = "#0072B2"
SKY = "#56B4E9"
ORANGE = "#E69F00"
VERMILLION = "#D55E00"
GREEN = "#009E73"
PURPLE = "#8E6BBE"
PINK = "#CC79A7"

ROLE_COLORS = {
    "Chair": INK,
    "Internal Medicine": BLUE,
    "Pulmonology": GREEN,
    "Cardiology": VERMILLION,
    "Radiology": SKY,
    "Nuclear Medicine": PURPLE,
    "Neurology": ORANGE,
    "Genetics": PINK,
}
IMAGE_LABELS = {
    "figure1": "Chest radiograph and coronal chest CT",
    "figure2": "FDG PET-CT: pulmonary and myocardial views",
    "figure3": "Diagnostic criteria for cardiac sarcoidosis",
}


def configure() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
        "font.size": 6.0,
        "text.color": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.7,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.hashsalt": "mdtbench-case-example-268857-full",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def figure_number(label: str) -> int:
    match = re.search(r"(\d+)", label)
    return int(match.group(1)) if match else 999


def load_image_rows() -> list[dict[str, str]]:
    with IMAGE_INDEX_PATH.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("doi") == CASE_ID]
    rows.sort(key=lambda row: figure_number(row.get("caption_label", "")))
    if len(rows) != 3:
        raise ValueError(f"Expected 3 indexed images for {CASE_ID}, found {len(rows)}")
    for row in rows:
        relative = Path(row["image_path_relative"])
        if relative.parts and relative.parts[0] == DATASET_ROOT.name:
            relative = Path(*relative.parts[1:])
        image_path = DATASET_ROOT / relative
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        row["resolved_image_path"] = str(image_path)
    return rows


def wrapped(text: str, width: int, prefix: str = "") -> list[str]:
    clean = " ".join(str(text).split())
    if not clean:
        return []
    return textwrap.wrap(
        clean,
        width=width,
        initial_indent=prefix,
        subsequent_indent=" " * len(prefix),
        break_long_words=False,
        break_on_hyphens=False,
    )


def put_text(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    *,
    width: int,
    fontsize: float,
    color: str = INK,
    weight: str = "normal",
    prefix: str = "",
    leading: float = 1.14,
    style: str = "normal",
) -> float:
    lines = wrapped(text, width, prefix)
    if not lines:
        return y
    ax.text(
        x, y, "\n".join(lines), ha="left", va="top", fontsize=fontsize,
        color=color, fontweight=weight, fontstyle=style, linespacing=leading,
    )
    return y + len(lines) * fontsize / 72.0 * leading


def rule_header(ax: plt.Axes, x: float, y: float, width: float, title: str, color: str) -> None:
    ax.add_patch(Rectangle((x, y - 0.02), 0.055, 0.20, facecolor=color, edgecolor="none"))
    ax.text(x + 0.085, y + 0.08, title, fontsize=7.1, fontweight="bold", va="center")
    ax.plot([x, x + width], [y + 0.24, y + 0.24], color=LIGHT_GREY, linewidth=0.7)


def image_axes(fig: plt.Figure, x: float, y: float, width: float, height: float) -> plt.Axes:
    return fig.add_axes([
        x / FIG_W,
        1.0 - (y + height) / FIG_H,
        width / FIG_W,
        height / FIG_H,
    ])


def add_image(
    fig: plt.Figure,
    canvas: plt.Axes,
    row: dict[str, str],
    x: float,
    y: float,
    width: float,
    height: float,
) -> None:
    label = row.get("caption_label", "image").lower()
    display_label = re.sub(r"([A-Za-z]+)(\d+)", r"\1 \2", label).title()
    canvas.text(
        x, y, f"{display_label}  |  {IMAGE_LABELS.get(label, 'Case-report image')}",
        fontsize=5.25, fontweight="bold", va="top",
    )
    ax = image_axes(fig, x, y + 0.18, width, height)
    ax.imshow(plt.imread(row["resolved_image_path"]))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#777777")
        spine.set_linewidth(0.55)
    ax.set_anchor("N")
    canvas.text(
        x, y + 0.21 + height,
        f"Page {row.get('page', 'NA')} | {row.get('image_width')} x {row.get('image_height')} px",
        fontsize=4.15, color=GREY, va="top",
    )


def evidence_group(
    ax: plt.Axes,
    x: float,
    y: float,
    title: str,
    count: int,
    items: list[str],
    color: str,
) -> float:
    ax.add_patch(Rectangle((x, y), 0.030, 0.15, facecolor=color, edgecolor="none"))
    ax.text(x + 0.055, y + 0.02, f"{title} ({count} items)", fontsize=5.05, fontweight="bold", va="top")
    y += 0.20
    for item in items:
        y = put_text(ax, x + 0.055, y, item, width=80, fontsize=4.35, prefix="- ")
        y += 0.035
    return y + 0.08


def add_turn(ax: plt.Axes, x: float, y: float, width: float, turn: dict[str, Any]) -> float:
    specialty = str(turn["specialty"])
    color = ROLE_COLORS.get(specialty, MID_GREY)
    ax.add_patch(Rectangle((x, y), 0.035, 0.16, facecolor=color, edgecolor="none"))
    ax.text(
        x + 0.065, y + 0.015, f"Turn {turn['turn_id']} | {specialty}",
        fontsize=4.65, fontweight="bold", color=color, va="top",
    )
    y += 0.14
    y = put_text(ax, x + 0.065, y, "Observation: " + turn["observation"], width=90, fontsize=4.00)
    y += 0.010
    y = put_text(
        ax, x + 0.065, y, "Interpretation: " + turn["interpretation"],
        width=90, fontsize=4.00, color="#4F4F4F",
    )
    y += 0.010
    y = put_text(
        ax, x + 0.065, y, "Evidence anchor: " + turn["evidence_anchor"],
        width=90, fontsize=3.80, color=GREY, style="italic",
    )
    y += 0.035
    ax.plot([x + 0.065, x + width], [y, y], color=LIGHT_GREY, linewidth=0.45)
    return y + 0.035


def build_figure() -> dict[str, Any]:
    configure()
    transcript = read_json(TRANSCRIPT_PATH)
    evidence_record = read_json(EVIDENCE_PATH)
    evidence = evidence_record["global_evidence_packet"]
    metadata = evidence_record["extraction_metadata"]
    diagnostic = evidence["diagnostic_evidence"]
    images = load_image_rows()
    attendance = transcript["attendance"]
    turns = transcript["discussion"]

    if len(attendance) != 8 or len(turns) != 17:
        raise ValueError("Frozen case no longer matches the expected 8-role, 17-turn record")

    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set_xlim(0, FIG_W)
    canvas.set_ylim(FIG_H, 0)
    canvas.axis("off")

    # Source citation.
    canvas.text(0.28, 0.25, CITATION, fontsize=5.2, color=GREY, va="top")
    canvas.plot([0.28, 6.81], [0.44, 0.44], color=LIGHT_GREY, linewidth=0.8)

    # Top: source images (left) and condensed evidence packet (right).
    rule_header(canvas, 0.28, 0.60, 3.10, "Case-report images", BLUE)
    rule_header(canvas, 3.70, 0.60, 3.11, "Structured diagnostic evidence packet", ORANGE)

    add_image(fig, canvas, images[0], 0.28, 0.97, 3.10, 1.34)
    add_image(fig, canvas, images[1], 0.28, 2.58, 3.10, 1.05)
    add_image(fig, canvas, images[2], 0.28, 3.90, 3.10, 1.12)

    evidence_count = sum(len(values) for values in diagnostic.values())
    y_ev = 0.98
    y_ev = put_text(
        canvas, 3.70, y_ev,
        f"{len(evidence['presentation_and_clinical_findings'])} presentation findings and "
        f"{evidence_count} diagnostic evidence items grouped by source type.",
        width=80, fontsize=4.55, color=GREY,
    ) + 0.12
    y_ev = evidence_group(
        canvas, 3.70, y_ev, "Presentation", len(evidence["presentation_and_clinical_findings"]),
        [
            evidence["presentation_and_clinical_findings"][0],
            evidence["presentation_and_clinical_findings"][1],
            evidence["presentation_and_clinical_findings"][3],
        ], BLUE,
    )
    y_ev = evidence_group(
        canvas, 3.70, y_ev, "Laboratory and serology",
        len(diagnostic["laboratory"]) + len(diagnostic["microbiology_or_serology"]),
        [
            "ESR, CRP and ferritin were elevated; troponin T was 37 ng/L and BNP was 717 pmol/L.",
            "CK was normal; autoimmune, vasculitis, respiratory viral, HIV and hepatitis screens were negative.",
        ], VERMILLION,
    )
    y_ev = evidence_group(
        canvas, 3.70, y_ev, "Imaging", len(diagnostic["imaging_findings"]),
        [
            diagnostic["imaging_findings"][2],
            diagnostic["imaging_findings"][4],
            diagnostic["imaging_findings"][7],
            diagnostic["imaging_findings"][9],
        ], PURPLE,
    )
    y_ev = evidence_group(
        canvas, 3.70, y_ev, "Functional, molecular and other tests",
        len(diagnostic["functional_tests"]) + len(diagnostic["genetics_or_molecular"])
        + len(diagnostic["other_tests"]),
        [
            diagnostic["functional_tests"][0],
            diagnostic["genetics_or_molecular"][0],
            "New atrial fibrillation on ECG; EMG/NCS showed no myopathy or neuropathy.",
        ], GREEN,
    )
    y_ev = put_text(
        canvas, 3.70, y_ev,
        "Extraction boundary: case presentation, investigations and diagnostic figure captions were used; "
        "treatment, outcomes, source discussion and conclusions were excluded.",
        width=82, fontsize=4.15, color=GREY,
    )
    if y_ev > 5.28:
        raise RuntimeError(f"Evidence packet overflow: y={y_ev:.2f}")

    # Full transcript header and complete case summary.
    rule_header(canvas, 0.28, 5.42, 6.53, "Structured MDT transcript", GREEN)
    y = 5.80
    canvas.text(0.28, y, "Specialist membership list", fontsize=5.35, fontweight="bold", va="top")
    role_y = y + 0.16
    role_start = 0.28
    role_step = 5.90 / max(1, len(attendance) - 1)
    for idx, role in enumerate(attendance):
        role_x = role_start + idx * role_step
        color = ROLE_COLORS.get(role, MID_GREY)
        canvas.add_patch(Rectangle((role_x, role_y), 0.040, 0.040, facecolor=color, edgecolor="none"))
        canvas.text(role_x + 0.060, role_y + 0.020, role, fontsize=4.00, va="center")
    y = role_y + 0.22
    canvas.text(0.28, y, "Case summary", fontsize=5.35, fontweight="bold", va="top")
    y = put_text(canvas, 1.08, y, transcript["case_summary"], width=150, fontsize=4.35)
    discussion_y = max(y + 0.12, 6.60)

    # Complete discussion: turns 1-8 and 9-17 are line-count balanced.
    canvas.text(0.28, discussion_y, "Discussion | all 17 turns", fontsize=6.15, fontweight="bold", va="top")
    canvas.text(
        6.81, discussion_y + 0.01,
        "Each turn retains observation, interpretation and evidence anchor",
        fontsize=4.2, color=GREY, ha="right", va="top",
    )
    discussion_y += 0.27
    left_y = discussion_y
    right_y = discussion_y
    for turn in turns[:8]:
        left_y = add_turn(canvas, 0.28, left_y, 3.10, turn)
    for turn in turns[8:]:
        right_y = add_turn(canvas, 3.70, right_y, 3.11, turn)
    discussion_bottom = max(left_y, right_y)
    canvas.plot(
        [3.545, 3.545], [discussion_y, discussion_bottom - 0.04],
        color=LIGHT_GREY, linewidth=0.7,
    )
    if discussion_bottom > FIG_H - 1.55:
        raise RuntimeError(
            f"Discussion overflow: left={left_y:.2f}, right={right_y:.2f}; increase FIG_H or tighten layout"
        )

    # Complete terminal transcript fields, placed directly below discussion.
    terminal_y = discussion_bottom + 0.06
    canvas.plot([0.28, 6.81], [terminal_y, terminal_y], color=LIGHT_GREY, linewidth=0.8)
    terminal_y += 0.12
    canvas.text(0.28, terminal_y, "Decisions and plan", fontsize=5.5, fontweight="bold", color=BLUE, va="top")
    canvas.text(3.70, terminal_y, "Final conclusion", fontsize=5.5, fontweight="bold", color=GREEN, va="top")
    dec_bottom = put_text(
        canvas, 0.28, terminal_y + 0.19, transcript["decisions_and_plan"], width=110, fontsize=4.05,
    )
    con_bottom = put_text(
        canvas, 3.70, terminal_y + 0.19, transcript["final_conclusion"], width=110, fontsize=4.05,
    )
    terminal_bottom = max(dec_bottom, con_bottom)
    footer_rule_y = terminal_bottom + 0.18
    if footer_rule_y + 0.20 > FIG_H:
        raise RuntimeError(f"Terminal fields overflow: y={terminal_bottom:.2f}")

    canvas.plot([0.28, 6.81], [footer_rule_y, footer_rule_y], color=LIGHT_GREY, linewidth=0.7)
    canvas.text(
        0.28, footer_rule_y + 0.10,
        "Evidence-packet bullets are condensed for display; the discussion, decisions and final conclusion are reproduced in full from the frozen JSON record.",
        fontsize=4.15, color=GREY, va="top",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stem = "Supplementary_Fig_1_case_example_268857"
    fig.savefig(OUT_DIR / f"{stem}.svg", format="svg", metadata={"Date": None})
    fig.savefig(OUT_DIR / f"{stem}.pdf", format="pdf", metadata={"CreationDate": None})
    fig.savefig(OUT_DIR / f"{stem}.png", format="png", dpi=600)
    plt.close(fig)

    qc = {
        "case_id": CASE_ID,
        "citation": CITATION,
        "transcript_path": str(TRANSCRIPT_PATH.relative_to(PROJECT_ROOT)),
        "evidence_packet_path": str(EVIDENCE_PATH.relative_to(PROJECT_ROOT)),
        "image_index_path": str(IMAGE_INDEX_PATH.relative_to(PROJECT_ROOT)),
        "attendance_roles": len(attendance),
        "discussion_turns": len(turns),
        "discussion_turn_ids": [int(turn["turn_id"]) for turn in turns],
        "discussion_fields_rendered": ["specialty", "observation", "interpretation", "evidence_anchor"],
        "discussion_is_complete": True,
        "decisions_and_plan_is_complete": True,
        "final_conclusion_is_complete": True,
        "case_report_images": len(images),
        "presentation_findings": len(evidence["presentation_and_clinical_findings"]),
        "diagnostic_evidence_items": evidence_count,
        "evidence_packet_display_is_condensed": True,
        "contains_reference_mdt_turns": metadata["contains_reference_mdt_turns"],
        "layout_bottom_y_inches": {
            "evidence": round(y_ev, 3),
            "discussion_left": round(left_y, 3),
            "discussion_right": round(right_y, 3),
            "terminal_fields": round(terminal_bottom, 3),
        },
        "output_files": [
            str((OUT_DIR / f"{stem}.{suffix}").relative_to(PROJECT_ROOT))
            for suffix in ("svg", "pdf", "png")
        ],
    }
    (LOG_DIR / "case_example_268857_qc.json").write_text(
        json.dumps(qc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return qc


def main() -> None:
    print(json.dumps(build_figure(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
