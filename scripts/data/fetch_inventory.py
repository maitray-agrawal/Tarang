from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

DATASET_SLUG = "manufuturetoday/multi-sensor-for-metal-milling-anomaly"
REPO_ROOT = Path(__file__).resolve().parents[2]
INVENTORY_PATH = REPO_ROOT / "data" / "processed" / "kaggle_inventory.json"


def _classify_modality(file_name: str, ext: str) -> str:
    lower = file_name.lower()
    if lower.endswith("_acc.csv") or lower == "acc.csv":
        return "vibration"
    if re.search(r"(?:^|_)s[012]\.wav$", lower):
        return "acoustic"
    if lower.endswith("_ct.csv") or lower == "ct.csv":
        return "current"
    if lower.endswith("_mtc.csv") or lower == "mtc.csv":
        return "mtconnect"
    if "label" in lower and ext == ".csv":
        return "label"
    if ext == ".xml":
        return "machine_xml"
    if ext in {".xlsx", ".json", ".txt", ".md"}:
        return "metadata"
    if ext in {".mp4", ".avi", ".mov", ".mkv"}:
        return "video"
    if ext in {".nc", ".gcode"}:
        return "nc_program"
    return "other"


def _parse_entry(raw: dict[str, Any]) -> dict[str, Any]:
    kaggle_path = str(raw["name"])
    parts = kaggle_path.split("/")
    file_name = parts[-1]
    dot_idx = file_name.rfind(".")
    ext = file_name[dot_idx:].lower() if dot_idx != -1 else ""

    machine_config: str | None = None
    run_id: str | None = None
    if len(parts) >= 3:
        machine_config = parts[0]
        run_id = parts[1]
    elif len(parts) == 2 and parts[0].endswith(".xml"):
        machine_config = parts[0][:-4]
    elif len(parts) == 1 and ext == ".xml":
        machine_config = file_name[:-4]

    return {
        "kaggle_path": kaggle_path,
        "file_name": file_name,
        "extension": ext,
        "size_bytes": int(raw.get("size", 0)),
        "creation_date": raw.get("creationDate"),
        "machine_config": machine_config,
        "run_id": run_id,
        "modality": _classify_modality(file_name, ext),
    }


def fetch_all_pages(dataset: str = DATASET_SLUG) -> list[dict[str, Any]]:
    """Retrieve complete paginated file inventory via Kaggle CLI."""
    all_items: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    page_token: str | None = None
    page_num = 0

    while True:
        page_num += 1
        cmd = [
            "kaggle",
            "datasets",
            "files",
            dataset,
            "--page-size",
            "200",
            "--format",
            "json",
        ]
        if page_token:
            cmd.extend(["--page-token", page_token])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        stdout = proc.stdout.strip()
        lines = stdout.splitlines()
        next_token: str | None = None
        json_start = 0
        for idx, line in enumerate(lines):
            if line.startswith("Next Page Token = "):
                next_token = line.split("Next Page Token = ", 1)[1].strip()
            elif line.lstrip().startswith("["):
                json_start = idx
                break

        payload_text = "\n".join(lines[json_start:])
        page_entries = json.loads(payload_text)
        for item in page_entries:
            parsed = _parse_entry(item)
            if parsed["kaggle_path"] not in seen_paths:
                seen_paths.add(parsed["kaggle_path"])
                all_items.append(parsed)

        print(
            f"Page {page_num}: fetched {len(page_entries)} entries "
            f"(total unique={len(all_items)}, next_token={'yes' if next_token else 'no'})",
            file=sys.stderr,
        )
        if not next_token or not page_entries:
            break
        page_token = next_token

    return all_items


def main() -> None:
    INVENTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    items = fetch_all_pages()

    by_machine: dict[str, dict[str, Any]] = {}
    for item in items:
        mc = item["machine_config"] or "_root"
        bucket = by_machine.setdefault(mc, {"file_count": 0, "total_bytes": 0, "runs": set()})
        bucket["file_count"] += 1
        bucket["total_bytes"] += item["size_bytes"]
        if item["run_id"]:
            bucket["runs"].add(item["run_id"])

    summary_machines = {
        mc: {
            "file_count": v["file_count"],
            "total_bytes": v["total_bytes"],
            "run_count": len(v["runs"]),
            "runs": sorted(v["runs"]),
        }
        for mc, v in sorted(by_machine.items())
    }

    output = {
        "dataset": DATASET_SLUG,
        "license": "CC BY 4.0",
        "total_files": len(items),
        "total_bytes": sum(i["size_bytes"] for i in items),
        "machines": summary_machines,
        "files": items,
    }
    INVENTORY_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved complete inventory ({len(items)} files) to {INVENTORY_PATH}")
    print(json.dumps(summary_machines, indent=2))


if __name__ == "__main__":
    main()
