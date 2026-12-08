# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""Import a VR200 layer workbook and match it to the published GB300 matrix."""

import argparse
import csv
import hashlib
import json
import math
import statistics
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def read_rows(path: Path) -> list[dict]:
    """Read typed, cached cell values from the Layer results worksheet.

    Args:
        path: Author-supplied XLSX workbook.

    Returns:
        Layer records with their original worksheet row numbers.
    """
    with zipfile.ZipFile(path) as archive:
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = ["".join(t.text or "" for t in si.findall(".//m:t", NS))
                       for si in ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("m:si", NS)]
        manifest = ET.fromstring(archive.read("xl/workbook.xml"))
        sheet = next(s for s in manifest.findall("m:sheets/m:sheet", NS)
                     if s.get("name") == "Layer results")
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        target = next(r.get("Target") for r in relationships
                      if r.get("Id") == sheet.get(f"{{{REL}}}id"))
        target = target.lstrip("/") if target.startswith("/") else "xl/" + target
        rows = []
        for row in ET.fromstring(archive.read(target)).findall("m:sheetData/m:row", NS):
            cells = {}
            for cell in row.findall("m:c", NS):
                ref, kind = cell.get("r"), cell.get("t")
                value = cell.find("m:v", NS)
                value = value.text if value is not None else None
                if kind == "s" and value is not None:
                    value = strings[int(value)]
                elif kind == "inlineStr":
                    value = "".join(t.text or "" for t in cell.findall("m:is//m:t", NS))
                elif kind == "b" and value is not None:
                    value = bool(int(value))
                elif kind == "e":
                    raise ValueError(f"Spreadsheet error at {ref}: {value}")
                elif value is not None and kind != "str":
                    value = float(value)
                elif cell.find("m:f", NS) is not None:
                    raise ValueError(f"Formula at {ref} has no cached value")
                cells["".join(c for c in ref if c.isalpha())] = value
            rows.append((int(row.get("r")), cells))
        columns = rows[0][1]
        return [{**{name: cells.get(column) for column, name in columns.items()},
                 "sourceRow": number} for number, cells in rows[1:] if cells.get("A")]


def key(record: dict, imported: bool = False) -> tuple:
    """Identify an exact workload, retaining separately measured width controls."""
    return (record["mode"], int(record["ep"]), record["precision"], record["pipeline"],
            record["category"], int(record["intermediate_F" if imported else "F"]),
            float(record["imbalance"]))


def import_measurements(workbook: Path, baseline_path: Path) -> dict:
    """Validate paired workloads and convert the measured VR200 fields.

    Args:
        workbook: Source XLSX file.
        baseline_path: Published GB300 standalone snapshot.

    Returns:
        Metadata and VR200 records keyed by the existing GB300 case IDs.
    """
    baseline = json.loads(baseline_path.read_text())
    by_key = {key(r): r for r in baseline["cases"]}
    if len(by_key) != len(baseline["cases"]):
        raise ValueError("Duplicate GB300 workload key")
    imported, cases, seen = read_rows(workbook), [], set()
    for source in imported:
        workload = key(source, True)
        if workload in seen or workload not in by_key:
            raise ValueError(f"Duplicate or unmatched VR200 workload: {workload}")
        seen.add(workload)
        gb = by_key[workload]
        for field, reference in [("gb300_combined_ms", "layerMS"), ("gb300_forward_ms", "forwardMS"),
                                 ("gb300_backward_ms", "backwardMS"), ("gb300_tflops_per_gpu", "usefulTFPerGPU")]:
            a, b = source[field], gb[reference]
            if a is None and b is None:
                continue
            if a is None or b is None or abs(a-b) > .000061:
                raise ValueError(f"GB300 reference differs in {source['case_id']}: {field}")
        record = {"id": gb["id"], "sourceRow": source["sourceRow"],
                  "mode": source["mode"], "ep": int(source["ep"]),
                  "precision": source["precision"], "pipeline": source["pipeline"],
                  "category": source["category"], "F": int(source["intermediate_F"]),
                  "imbalance": source["imbalance"]}
        fields = {"forwardMS": "forward_ms", "backwardMS": "backward_ms", "layerMS": "combined_ms",
                  "minWindowMS": "combined_min_window_ms", "maxWindowMS": "combined_max_window_ms",
                  "usefulTFPerGPU": "tflops_per_gpu", "nvlinkTXGBps": "nvlink_tx_mean_gb_s",
                  "nvlinkRXGBps": "nvlink_rx_mean_gb_s", "analyticalHBMGBps": "effective_hbm_gb_s",
                  "allocatedPeakGiB": "allocated_peak_gib", "capacityRecompute": "capacity_recompute"}
        record.update({name: source[field] for name, field in fields.items()})
        if not (0 < record["minWindowMS"] <= record["layerMS"] <= record["maxWindowMS"]):
            raise ValueError(f"Invalid timing interval for {record['id']}")
        shape = baseline["meta"]["shape"]
        work = 6*shape["T"]*shape["K"]*shape["D"]*record["F"]*(3 if record["mode"] == "training" else 1)
        expected = work / record["layerMS"] / 1e9
        if abs(record["usefulTFPerGPU"]-expected)/expected > .001:
            raise ValueError(f"Useful-work accounting differs for {record['id']}")
        cases.append(record)
    if seen != set(by_key):
        raise ValueError("The VR200 workbook does not cover the full GB300 matrix")
    software = {}
    for name, field in [("cuda", "cuda"), ("nccl", "nccl"), ("cuteDSL", "cutlass_dsl")]:
        versions = {str(r[field]) for r in imported if r[field] is not None}
        if len(versions) != 1:
            raise ValueError(f"Mixed or missing VR200 software versions: {field}")
        software[name] = versions.pop()
    speedups = [by_key[key(r)]["layerMS"]/r["layerMS"] for r in cases]
    return {"meta": {"hardware": "NVIDIA Vera Rubin NVL72 (VR200)",
                     "source": workbook.name, "sourceSHA256": hashlib.sha256(workbook.read_bytes()).hexdigest(),
                     "matchedCases": len(cases), "shape": baseline["meta"]["shape"],
                     "software": {"vr200": software,
                                  "gb300": {"cuda": "13.1", "cuteDSL": "4.6"}},
                     "speedupRange": [min(speedups), max(speedups)],
                     "geometricMeanSpeedup": math.exp(statistics.mean(math.log(x) for x in speedups)),
                     "timingNote": "CUDA graphs; ten warmups and five windows of 30 replays. Measured layer iteration times.",
                     "scopeNote": "GPU and software versions differ. Useful GEMM rates include communication time. HBM is analytical; NVLink TX/RX are hardware-counter means."},
            "cases": cases}


def main() -> None:
    """Import a workbook into the site's shared data files and public downloads."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path(__file__).with_name("standalone-results.json"))
    args = parser.parse_args()
    data = import_measurements(args.workbook, args.baseline)
    directory = Path(__file__).parent
    (directory/"vera-rubin-results.json").write_text(json.dumps(data, indent=2)+"\n")
    (directory.parent/"vera-rubin-data.js").write_text("// Author-supplied VR200 measurements paired with the published GB300 matrix.\nconst VeraRubinData = "+json.dumps(data, separators=(",", ":"))+";\n")
    with (directory/"vera-rubin-results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(data["cases"][0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(data["cases"])
    print(f"Imported {len(data['cases'])} matched VR200 cases")


if __name__ == "__main__":
    main()
