"""Per-run result files of the benchmark, their remote copy, and the summary tables.

Every fine-tuning run (task x encoder x phase x hyper-parameters x seed) is one JSON file:

    <root>/<task>/<backbone>/<phase>/<hparams>-seed<seed>.json

A run whose file exists is never repeated, so a session that ends (Molab stops notebooks after
12 hours) resumes where it stopped. With a remote store every file is uploaded as soon as it is
written; :meth:`ResultStore.pull` brings a fresh session up to date.
"""

from __future__ import annotations

import csv
import io
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

__all__ = ["ResultStore", "summarize"]


class ResultStore:
    """Result files on disk, mirrored to an optional remote object store.

    Args:
        root: Local directory.
        remote: A :class:`hamic.checkpoint.ObjectStore` (e.g. a private Hub dataset repo).
        prefix: Directory of the results inside the remote store.
    """

    def __init__(self, root: str | Path, remote: Any = None, prefix: str = "benchmark") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.remote = remote
        self.prefix = prefix.strip("/")

    @staticmethod
    def relative(task: str, backbone: str, phase: str, hparams: str, seed: int) -> str:
        """Path of one run's file, relative to the root."""
        return f"{task}/{backbone}/{phase}/{hparams}-seed{seed}.json"

    def pull(self) -> int:
        """Download remote result files missing locally; return how many were fetched."""
        if self.remote is None:
            return 0
        fetched = 0
        for remote_path in self.remote.list_files(f"{self.prefix}/"):
            if not remote_path.endswith(".json"):
                continue
            local = self.root / remote_path[len(self.prefix) + 1 :]
            if local.exists():
                continue
            data = self.remote.read_bytes(remote_path)
            if data is None:
                continue
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(data)
            fetched += 1
        return fetched

    def has(self, relative: str) -> bool:
        """Whether this run is done."""
        return (self.root / relative).exists()

    def put(self, relative: str, record: dict[str, Any]) -> None:
        """Write one run's record locally, then upload it."""
        data = json.dumps(record, indent=2, ensure_ascii=False).encode("utf-8")
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".json.part")
        partial.write_bytes(data)
        partial.replace(path)
        if self.remote is not None:
            self.remote.put_bytes(f"{self.prefix}/{relative}", data, f"result {relative}")

    def seed_from(self, directory: str | Path, backbones: Iterable[str] | None = None) -> int:
        """Copy (and upload) the run files of an older results folder that are missing here.

        Used to move results to a new remote, e.g. from a previous Kaggle session's output.
        Only ``<task>/<backbone>/<phase>/<run>.json`` files are taken (no summaries), and only
        those of ``backbones`` when given (the others run again). Returns how many were copied.
        """
        source = Path(directory)
        keep = None if backbones is None else set(backbones)
        copied = 0
        for path in sorted(source.glob("*/*/*/*.json")):
            relative = path.relative_to(source).as_posix()
            if (keep is not None and relative.split("/")[1] not in keep) or self.has(relative):
                continue
            self.put(relative, json.loads(path.read_text(encoding="utf-8")))
            copied += 1
        return copied

    def put_text(self, relative: str, text: str) -> None:
        """Write (and upload) a summary file."""
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        if self.remote is not None:
            self.remote.put_bytes(
                f"{self.prefix}/{relative}", text.encode("utf-8"), f"summary {relative}"
            )

    def records(
        self, task: str | None = None, backbone: str | None = None, phase: str | None = None
    ) -> Iterator[dict[str, Any]]:
        """Run records, filtered by task, encoder and phase."""
        pattern = f"{task or '*'}/{backbone or '*'}/{phase or '*'}/*.json"
        for path in sorted(self.root.glob(pattern)):
            yield json.loads(path.read_text(encoding="utf-8"))


def _mean_std(values: list[float]) -> tuple[float, float]:
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0  # sample std (n - 1)
    return round(mean, 2), round(std, 2)


def summarize(store: ResultStore, tasks: list[str], backbones: list[str]) -> dict[str, Any]:
    """Mean and sample standard deviation of every test metric over the final runs.

    Writes ``summary.json``, ``summary.md`` (headline metric, encoder x task) and ``runs.csv``
    (one row per final run) into the store, and returns the summary.
    """
    cells: dict[str, dict[str, Any]] = defaultdict(dict)
    rows = []
    for task in tasks:
        for backbone in backbones:
            runs = [r for r in store.records(task, backbone, "final") if r.get("test")]
            if not runs:
                continue
            by_hparams: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for run in runs:
                by_hparams[run["hparams_key"]].append(run)
            key, chosen = max(by_hparams.items(), key=lambda kv: len(kv[1]))
            metrics = sorted(chosen[0]["test"])
            cell = {
                "metric": chosen[0]["metric"],
                "hparams": chosen[0]["hparams"],
                "n": len(chosen),
                "seeds": sorted(r["seed"] for r in chosen),
                "test": {m: _mean_std([r["test"][m] for r in chosen]) for m in metrics},
                "dev": _mean_std([r["dev"] for r in chosen]),
            }
            if len(by_hparams) > 1:
                cell["warning"] = f"final runs with {len(by_hparams)} settings; used {key}"
            cells[task][backbone] = cell
            for run in sorted(chosen, key=lambda r: r["seed"]):
                rows.append(
                    {
                        "task": task,
                        "backbone": backbone,
                        "seed": run["seed"],
                        "hparams": key,
                        "dev": run["dev"],
                        "best_epoch": run["best_epoch"],
                        **{f"test_{m}": run["test"][m] for m in metrics},
                    }
                )
    summary = {"tasks": tasks, "backbones": backbones, "cells": cells}
    store.put_text("summary.json", json.dumps(summary, indent=2, ensure_ascii=False))
    store.put_text("summary.md", _markdown(summary))
    store.put_text("runs.csv", _csv(rows))
    return summary


def _markdown(summary: dict[str, Any]) -> str:
    tasks = [t for t in summary["tasks"] if t in summary["cells"]]
    metric = {t: next(iter(summary["cells"][t].values()))["metric"] for t in tasks}
    lines = [
        "| Encoder | " + " | ".join(f"{t} ({metric[t]})" for t in tasks) + " |",
        "|---|" + "---|" * len(tasks),
    ]
    for backbone in summary["backbones"]:
        cells = []
        for task in tasks:
            cell = summary["cells"][task].get(backbone)
            if cell is None:
                cells.append("-")
                continue
            mean, std = cell["test"][metric[task]]
            mark = "" if cell["n"] >= 10 else f" (n={cell['n']})"
            cells.append(f"{mean:.2f} ± {std:.2f}{mark}")
        lines.append(f"| {backbone} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Mean ± sample standard deviation over seeds of the test score; n < 10 marked.")
    return "\n".join(lines) + "\n"


def _csv(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    fields = list(dict.fromkeys(k for row in rows for k in row))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {k: ("" if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()}
        )
    return buffer.getvalue()
