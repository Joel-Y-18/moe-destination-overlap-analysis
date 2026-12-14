"""Representative subset of the trace dataset.

Design:
* Strata are (benchmark, subject). Within a benchmark the same questions are
  taken for every model that has the benchmark (file paths line up across
  models), so differences between models are not differences in prompts.
* Up to ``per_benchmark`` questions per benchmark, spread round-robin over its
  subjects (MMLU has 57), each subject's files in a seeded random order.
* The pilot is the first ``pilot`` questions of that same order, so it is a
  subset of the full sample that also spans subjects.
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from . import models as model_specs


@dataclass(frozen=True)
class Row:
    model: str
    benchmark: str
    subject: str
    file: str
    path: str
    size: int
    rank: int    # position of the question in the benchmark's sampling order
    pilot: bool


def _file_key(name: str):
    stem = name.rsplit(".", 1)[0]
    return (0, int(stem), "") if stem.isdigit() else (1, 0, stem)


def index_listing(files: list[dict]) -> dict[str, dict[str, dict[tuple[str, str], dict]]]:
    """benchmark -> model key -> (subject, file) -> listing entry. Keeps .json files of known models."""
    index: dict = defaultdict(lambda: defaultdict(dict))
    for entry in files:
        parts = entry["path"].split("/")
        if len(parts) < 4 or not parts[-1].endswith(".json"):
            continue
        spec = model_specs.BY_HF_DIR.get("/".join(parts[:2]))
        if spec is None:
            continue
        benchmark = parts[2]
        subject = "/".join(parts[3:-1])  # "" if the benchmark has no subject folder
        index[benchmark][spec.key][(subject, parts[-1])] = entry
    return index


def _round_robin(by_subject: dict[str, list[str]], n: int, rng: random.Random) -> list[tuple[str, str]]:
    subjects = sorted(by_subject)
    rng.shuffle(subjects)
    queues = {}
    for s in subjects:
        files = sorted(by_subject[s], key=_file_key)
        rng.shuffle(files)
        queues[s] = files
    picked: list[tuple[str, str]] = []
    depth = 0
    while len(picked) < n and any(depth < len(q) for q in queues.values()):
        for s in subjects:
            if depth < len(queues[s]):
                picked.append((s, queues[s][depth]))
                if len(picked) == n:
                    break
        depth += 1
    return picked


def build(files: list[dict], models: list[str], per_benchmark: int = 200, pilot: int = 50, seed: int = 0) -> list[Row]:
    for key in models:
        model_specs.get(key)
    index = index_listing(files)
    rows: list[Row] = []
    for benchmark in sorted(index):
        have = [m for m in models if index[benchmark].get(m)]
        if not have:
            continue
        common = set.intersection(*(set(index[benchmark][m]) for m in have))
        by_subject: dict[str, list[str]] = defaultdict(list)
        for subject, name in common:
            by_subject[subject].append(name)
        rng = random.Random(f"{seed}:{benchmark}")
        for rank, (subject, name) in enumerate(_round_robin(by_subject, per_benchmark, rng)):
            for m in have:
                entry = index[benchmark][m][(subject, name)]
                rows.append(Row(m, benchmark, subject, name, entry["path"], int(entry["size"]), rank, rank < pilot))
    return rows


def write(rows: list[Row], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[fl.name for fl in fields(Row)])
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def read(path: Path, pilot_only: bool = False, models: list[str] | None = None) -> list[Row]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = [
            Row(r["model"], r["benchmark"], r["subject"], r["file"], r["path"], int(r["size"]), int(r["rank"]),
                r["pilot"] == "True")
            for r in csv.DictReader(f)
        ]
    if pilot_only:
        rows = [r for r in rows if r.pilot]
    if models:
        rows = [r for r in rows if r.model in models]
    return rows


def summary(rows: list[Row]) -> str:
    agg: dict = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        a = agg[(r.model, r.benchmark)]
        a[0] += 1
        a[1] += r.size
        if r.pilot:
            a[2] += 1
            a[3] += r.size
    lines = [f"{'model':<16} {'benchmark':<18} {'requests':>8} {'GB':>6} {'pilot':>6} {'pilot GB':>8}"]
    tot = [0, 0, 0, 0]
    for (m, b), a in sorted(agg.items()):
        lines.append(f"{m:<16} {b:<18} {a[0]:>8} {a[1] / 1e9:>6.2f} {a[2]:>6} {a[3] / 1e9:>8.2f}")
        tot = [x + y for x, y in zip(tot, a)]
    lines.append(f"{'TOTAL':<35} {tot[0]:>8} {tot[1] / 1e9:>6.2f} {tot[2]:>6} {tot[3] / 1e9:>8.2f}")
    return "\n".join(lines)
