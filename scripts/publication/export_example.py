#!/usr/bin/env python3
"""Export the single manuscript example; leave the dataset untouched."""
from pathlib import Path
import csv
import json
import shutil

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "MDTBench_dataset"
OUT = ROOT / "publication/data/case_example"
CASE = "10.1136/bcr-2025-268857"
STEM = CASE.replace("/", "_")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    transcript = json.loads((DATA / f"transcripts/2025/bmj/{STEM}.mdt.json").read_text())
    packet = json.loads((DATA / f"evidence_packet_outputs/evidence_packets/2025/bmj/{STEM}.evidence_packet.json").read_text())
    transcript = {key: transcript[key] for key in [
        "attendance", "case_summary", "discussion", "decisions_and_plan", "final_conclusion"]}
    packet = {"global_evidence_packet": packet["global_evidence_packet"],
              "extraction_metadata": {"contains_reference_mdt_turns":
                  packet["extraction_metadata"]["contains_reference_mdt_turns"]}}
    for name, value in [("transcript.json", transcript), ("evidence_packet.json", packet)]:
        (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    with (DATA / "runs/2025/pdf_image_extraction_index.csv").open() as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("doi") == CASE]
    assert len(rows) == 3
    minimal = []
    for i, row in enumerate(rows, 1):
        rel = Path(row["image_path_relative"])
        if rel.parts[0] == DATA.name:
            rel = Path(*rel.parts[1:])
        source = DATA / rel
        dest = OUT / f"image_{i}{source.suffix}"
        shutil.copyfile(source, dest)
        minimal.append({"doi": CASE, "caption_label": row["caption_label"],
                        "image_path_relative": dest.name})
    with (OUT / "images.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(minimal[0]))
        writer.writeheader()
        writer.writerows(minimal)
    print("Exported one example, 17 discussion turns, three figures.")


if __name__ == "__main__":
    main()
