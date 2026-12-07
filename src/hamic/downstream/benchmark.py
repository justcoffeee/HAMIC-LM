"""The encoder comparison: same tasks, same heads, same protocol; only the encoder changes.

Protocol, per task and encoder:

1. **search** - every setting of the encoder's grid (learning rate x batch size x warmup) is
   fine-tuned with the search seeds and scored on **dev** only. The encoder under study gets a
   wide grid and more search seeds; the other encoders a small standard grid (their papers'
   usual rates), so they are tuned no worse than in their own papers.
2. **final** - the setting with the best mean dev score is fine-tuned with every final seed
   (10 by default); each run reports its test scores at the epoch with the best dev score.

Training: AdamW (weight decay 0.01, none on biases and norms), linear warmup then linear decay,
gradient clipping 1.0, up to ``max_epochs`` with early stopping on the dev headline metric.
bfloat16 autocast where the GPU supports it, else float16 with loss scaling (float32 for
encoders unsafe in float16).

Every run is one result file (:mod:`hamic.downstream.results`); runs already done are skipped.
"""

from __future__ import annotations

import gc
import itertools
import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hamic.downstream.backbones import BACKBONES, BackboneSpec
from hamic.downstream.heads import TaskModel, load_encoder
from hamic.downstream.inputs import (
    IGNORE,
    Piecer,
    Segmenter,
    Template,
    encode_classification,
    encode_qa,
    encode_tokens,
)
from hamic.downstream.metrics import (
    classification_scores,
    entity_scores,
    qa_scores,
    token_accuracy,
    token_weighted_f1,
)
from hamic.downstream.results import ResultStore
from hamic.downstream.tasks import TASKS, TaskData, load_task

__all__ = [
    "BenchmarkConfig",
    "Grid",
    "HParams",
    "PreparedTask",
    "Protocol",
    "fine_tune",
    "prepare_task",
    "run_benchmark",
]

Log = Callable[[str], None]


# -- configuration ----------------------------------------------------------------------


@dataclass(frozen=True)
class HParams:
    """One fine-tuning setting."""

    learning_rate: float
    batch_size: int
    warmup_ratio: float = 0.1

    @property
    def key(self) -> str:
        """Stable id used in result file names."""
        return f"lr{self.learning_rate:g}-bs{self.batch_size}-wu{self.warmup_ratio:g}"


@dataclass(frozen=True)
class Grid:
    """A hyper-parameter grid (the Cartesian product of its lists)."""

    learning_rates: tuple[float, ...]
    batch_sizes: tuple[int, ...] = (32,)
    warmup_ratios: tuple[float, ...] = (0.1,)

    def settings(self) -> list[HParams]:
        """Every setting of the grid."""
        return [
            HParams(lr, bs, wu)
            for lr, bs, wu in itertools.product(
                self.learning_rates, self.batch_sizes, self.warmup_ratios
            )
        ]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Grid:
        """Read a grid from YAML-style data."""
        return cls(
            tuple(float(x) for x in data["learning_rates"]),
            tuple(int(x) for x in data.get("batch_sizes", [32])),
            tuple(float(x) for x in data.get("warmup_ratios", [0.1])),
        )


@dataclass(frozen=True)
class Protocol:
    """Training settings shared by every run."""

    max_epochs: int = 10
    patience: int = 3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    head_dropout: float = 0.1
    max_length: int = 512
    eval_batch_size: int = 64
    micro_batch_size: int | None = None
    qa_stride: int = 128
    qa_max_question: int = 64
    qa_max_answer_tokens: int = 64
    precision: str = "auto"
    #: Keep only the first N rows of every split (smoke tests; never for reported runs).
    smoke_limit: int | None = None


@dataclass
class BenchmarkConfig:
    """What to run: tasks, encoders, seeds, grids and the protocol."""

    tasks: list[str]
    backbones: list[str]
    final_seeds: list[int]
    search_seeds: list[int]
    search_seeds_ours: list[int]
    grids: dict[str, Grid]
    task_grids: dict[str, dict[str, Grid]] = field(default_factory=dict)
    protocol: Protocol = field(default_factory=Protocol)
    #: Only our encoder searches; every other encoder runs its final seeds with the setting
    #: our encoder chose on that task (and waits until that search is done).
    follow_ours: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path) -> BenchmarkConfig:
        """Load ``configs/downstream/*.yaml``."""
        import yaml

        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        unknown = sorted(set(data["tasks"]) - set(TASKS)) + sorted(
            set(data["backbones"]) - set(BACKBONES)
        )
        if unknown:
            raise ValueError(f"Unknown tasks or encoders: {unknown}")
        return cls(
            tasks=list(data["tasks"]),
            backbones=list(data["backbones"]),
            final_seeds=[int(s) for s in data["final_seeds"]],
            search_seeds=[int(s) for s in data["search_seeds"]],
            search_seeds_ours=[
                int(s) for s in data.get("search_seeds_ours", data["search_seeds"])
            ],
            grids={k: Grid.from_dict(v) for k, v in data["grids"].items()},
            task_grids={
                task: {k: Grid.from_dict(v) for k, v in groups.items()}
                for task, groups in (data.get("task_grids") or {}).items()
            },
            protocol=Protocol(**(data.get("protocol") or {})),
            follow_ours=bool(data.get("follow_ours", False)),
        )

    def ours(self) -> BackboneSpec:
        """Our encoder (the one whose search the others follow)."""
        found = [BACKBONES[n] for n in self.backbones if BACKBONES[n].ours]
        if len(found) != 1:
            raise ValueError("follow_ours needs exactly one of our encoders in `backbones`")
        return found[0]

    def grid(self, task: str, backbone: BackboneSpec) -> Grid:
        """The grid of ``backbone`` on ``task``: ``ours``, ``large`` or ``base``."""
        group = "ours" if backbone.ours else backbone.size
        return self.task_grids.get(task, {}).get(group) or self.grids[group]

    def seeds_for_search(self, backbone: BackboneSpec) -> list[int]:
        """Search seeds of ``backbone``."""
        return self.search_seeds_ours if backbone.ours else self.search_seeds


# -- task preparation -------------------------------------------------------------------


@dataclass
class PreparedTask:
    """A task encoded for one encoder."""

    data: TaskData
    backbone: BackboneSpec
    features: dict[str, list[dict[str, Any]]]
    pad_id: int
    max_length: int

    @property
    def kind(self) -> str:
        """Task kind."""
        return self.data.spec.kind

    @property
    def metric(self) -> str:
        """Headline metric."""
        return self.data.spec.metric


def load_tokenizer(backbone: BackboneSpec) -> Any:
    """The encoder's own tokenizer."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    revision = backbone.revision or "main"
    if backbone.tokenizer_json:
        return PreTrainedTokenizerFast.from_pretrained(backbone.model_id, revision=revision)
    return AutoTokenizer.from_pretrained(backbone.model_id, revision=revision)


def prepare_task(
    task: str,
    backbone: BackboneSpec,
    protocol: Protocol,
    cache_dir: str | Path,
    tokenizer: Any = None,
    segmenter: Segmenter | None = None,
    data: TaskData | None = None,
) -> PreparedTask:
    """Load ``task`` and encode every split for ``backbone``.

    Args:
        task: Task name.
        backbone: The encoder.
        protocol: Supplies the length limits and the QA stride.
        cache_dir: Dataset, model and segmentation cache.
        tokenizer: Use this tokenizer instead of loading the encoder's.
        segmenter: Use this segmenter instead of RDRSegmenter (word-level encoders).
        data: Use these rows instead of downloading the task (tests).
    """
    cache = Path(cache_dir)
    word_level = backbone.segmentation is not None
    if data is None:
        data = load_task(TASKS[task], cache_dir=str(cache / "datasets"), words=word_level)
    if protocol.smoke_limit:
        limit = protocol.smoke_limit
        data = TaskData(data.spec, {r: v[:limit] for r, v in data.splits.items()}, data.labels)
    tokenizer = tokenizer if tokenizer is not None else load_tokenizer(backbone)
    if word_level and segmenter is None and data.spec.kind != "token":
        from hamic.downstream.segment import RDRSegmenter

        segmenter = RDRSegmenter(
            cache / "vncorenlp", cache_file=cache / "segmentation" / f"{task}.jsonl"
        )
    prepare = None
    if backbone.preprocess == "hamic":
        from hamic.tokenization import prepare_text

        prepare = prepare_text
    piecer = Piecer(tokenizer, segmenter=segmenter if word_level else None, prepare=prepare)
    if word_level and data.spec.kind == "token":
        piecer = Piecer(tokenizer, segmenter=_never_called, prepare=prepare)
    template = Template.probe(tokenizer)
    max_length = min(protocol.max_length, backbone.max_length)
    features: dict[str, list[dict[str, Any]]] = {}
    for role, rows in data.splits.items():
        if data.spec.kind in {"sequence", "pair"}:
            features[role] = encode_classification(rows, piecer, template, max_length)
        elif data.spec.kind == "token":
            features[role] = encode_tokens(rows, piecer, template, data.labels, max_length)
        else:
            features[role] = encode_qa(
                rows, piecer, template, max_length, protocol.qa_stride, protocol.qa_max_question
            )
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError(f"{backbone.name}: tokenizer has no padding token")
    return PreparedTask(data, backbone, features, int(pad_id), max_length)


def _never_called(text: str) -> list[tuple[str, int, int]]:
    # Token tasks arrive pre-split into words; only the "join syllables with _" rule applies.
    raise AssertionError("token tasks are not segmented")


# -- batching ---------------------------------------------------------------------------


def _batches(
    features: Sequence[dict[str, Any]],
    batch_size: int,
    pad_id: int,
    order: list[int],
) -> list[dict[str, torch.Tensor]]:
    batches = []
    for start in range(0, len(order), batch_size):
        index = order[start : start + batch_size]
        chunk = [features[i] for i in index]
        length = max(len(f["input_ids"]) for f in chunk)
        ids = torch.full((len(chunk), length), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), length), dtype=torch.long)
        types = torch.zeros((len(chunk), length), dtype=torch.long)
        has_types = "token_type_ids" in chunk[0]
        for row, f in enumerate(chunk):
            n = len(f["input_ids"])
            ids[row, :n] = torch.tensor(f["input_ids"])
            mask[row, :n] = 1
            if has_types:
                types[row, :n] = torch.tensor(f["token_type_ids"])
        batch: dict[str, torch.Tensor] = {"input_ids": ids, "attention_mask": mask}
        if has_types:
            batch["token_type_ids"] = types
        if isinstance(chunk[0].get("labels"), list):
            labels = torch.full((len(chunk), length), IGNORE, dtype=torch.long)
            for row, f in enumerate(chunk):
                labels[row, : len(f["labels"])] = torch.tensor(f["labels"])
            batch["labels"] = labels
        elif "labels" in chunk[0]:
            batch["labels"] = torch.tensor([f["labels"] for f in chunk])
        for key in ("start_positions", "end_positions"):
            if key in chunk[0]:
                batch[key] = torch.tensor([f[key] for f in chunk])
        batch["index"] = torch.tensor(index)
        batches.append(batch)
    return batches


# -- prediction and scoring ---------------------------------------------------------------


@torch.no_grad()
def _forward(
    model: TaskModel,
    features: Sequence[dict[str, Any]],
    pad_id: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype | None,
) -> list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]]:
    model.eval()
    order = sorted(range(len(features)), key=lambda i: len(features[i]["input_ids"]))
    outputs = []
    for batch in _batches(features, batch_size, pad_id, order):
        inputs = {
            k: v.to(device)
            for k, v in batch.items()
            if k in {"input_ids", "attention_mask", "token_type_ids"}
        }
        with torch.autocast(device.type, dtype or torch.float32, enabled=dtype is not None):
            out = model(**inputs)
        outputs.append((batch, {k: v.float().cpu() for k, v in out.items()}))
    return outputs


def score(
    model: TaskModel,
    prepared: PreparedTask,
    role: str,
    protocol: Protocol,
    device: torch.device,
    dtype: torch.dtype | None,
) -> dict[str, float]:
    """Every metric of ``role`` (``"dev"`` or ``"test"``)."""
    feats = prepared.features[role]
    rows = prepared.data.splits[role]
    outputs = _forward(model, feats, prepared.pad_id, protocol.eval_batch_size, device, dtype)
    if prepared.kind in {"sequence", "pair"}:
        predicted = [0] * len(feats)
        for batch, out in outputs:
            for row, index in enumerate(batch["index"].tolist()):
                predicted[index] = int(out["logits"][row].argmax())
        return classification_scores(predicted, [f["labels"] for f in feats])
    if prepared.kind == "token":
        labels = prepared.data.labels
        tags: list[list[str]] = [[] for _ in feats]
        for batch, out in outputs:
            best = out["logits"].argmax(-1)
            for row, index in enumerate(batch["index"].tolist()):
                f = feats[index]
                first = f["first_token"]
                # Words without a piece (cut off by truncation) are predicted "O".
                tags[index] = [
                    labels[int(best[row, first[w]])] if w in first else "O"
                    for w in range(f["words"])
                ]
        gold = [row["tags"] for row in rows]
        scores = {
            "accuracy": token_accuracy(tags, gold),
            "weighted_f1": token_weighted_f1(tags, gold),
        }
        if any(t.startswith(("B-", "I-")) for row in gold for t in row):
            scores.update(entity_scores(tags, gold))
        return scores
    answers = _decode_answers(outputs, feats, rows, protocol.qa_max_answer_tokens)
    return qa_scores(answers, [[a["text"] for a in row["answers"]] for row in rows])


def _decode_answers(
    outputs: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]],
    feats: Sequence[dict[str, Any]],
    rows: Sequence[dict[str, Any]],
    max_answer_tokens: int,
    top_k: int = 20,
) -> list[str]:
    """Best span per question across its windows, or "" when "no answer" scores higher."""
    best: dict[int, tuple[float, str]] = {}
    null: dict[int, float] = {}
    for batch, out in outputs:
        for row, index in enumerate(batch["index"].tolist()):
            f = feats[index]
            example = f["example"]
            s, e = out["start_logits"][row], out["end_logits"][row]
            null[example] = min(null.get(example, math.inf), float(s[0] + e[0]))
            context = [j for j, off in enumerate(f["offsets"]) if off is not None]
            if not context:
                continue
            ctx = torch.tensor(context)
            top_s = ctx[torch.topk(s[ctx], min(top_k, len(context))).indices].tolist()
            top_e = ctx[torch.topk(e[ctx], min(top_k, len(context))).indices].tolist()
            for i in top_s:
                for j in top_e:
                    if j < i or j - i + 1 > max_answer_tokens:
                        continue
                    span_score = float(s[i] + e[j])
                    if span_score > best.get(example, (-math.inf, ""))[0]:
                        start, end = f["offsets"][i][0], f["offsets"][j][1]
                        best[example] = (span_score, rows[example]["context"][start:end])
    answers = []
    for example in range(len(rows)):
        span_score, text = best.get(example, (-math.inf, ""))
        answers.append(text if span_score > null.get(example, math.inf) else "")
    return answers


# -- training ---------------------------------------------------------------------------


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def precision_for(protocol: Protocol, backbone: BackboneSpec, device: torch.device) -> str:
    """``"bf16"``, ``"fp16"`` or ``"fp32"`` for this encoder on this device."""
    if device.type != "cuda":
        return "fp32"
    requested = protocol.precision
    if requested == "auto":
        # Native bf16 needs compute capability 8.0+ (Ampere); ``is_bf16_supported()`` also
        # counts emulation, which on a T4 runs at fp32 speed.
        if torch.cuda.get_device_capability(device)[0] >= 8:
            return "bf16"
        return "fp16" if backbone.fp16 else "fp32"
    if requested == "fp16" and not backbone.fp16:
        return "fp32"
    return requested


_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}


def fine_tune(
    prepared: PreparedTask,
    hparams: HParams,
    seed: int,
    protocol: Protocol,
    device: torch.device,
    evaluate_test: bool,
    encoder_factory: Callable[[], Any] | None = None,
    log: Log = print,
) -> dict[str, Any]:
    """Fine-tune once; return the dev history, the best dev score and (optionally) test scores.

    The model is scored on dev after every epoch; the epoch with the best dev headline score
    is kept, and test is scored with those weights only.
    """
    started = time.monotonic()
    precision = precision_for(protocol, prepared.backbone, device)
    dtype = _DTYPES[precision]
    _set_seed(seed)
    encoder = (
        encoder_factory()
        if encoder_factory
        else load_encoder(prepared.backbone.model_id, prepared.backbone.revision)
    )
    model = TaskModel(
        encoder, prepared.kind, max(len(prepared.data.labels), 2), protocol.head_dropout
    ).to(device)
    train = prepared.features["train"]
    micro = min(protocol.micro_batch_size or hparams.batch_size, hparams.batch_size)
    steps_per_epoch = math.ceil(len(train) / hparams.batch_size)
    total = steps_per_epoch * protocol.max_epochs
    warmup = max(1, round(total * hparams.warmup_ratio))
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lowered = name.lower()
        (no_decay if parameter.ndim < 2 or "norm" in lowered else decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": protocol.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=hparams.learning_rate,
        fused=device.type == "cuda",
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (
            (s + 1) / warmup if s < warmup else max(0.0, (total - s) / max(1, total - warmup))
        ),
    )
    scaler = torch.amp.GradScaler(device.type, enabled=precision == "fp16")
    metric = prepared.metric
    history: list[dict[str, Any]] = []
    best_score, best_epoch, best_state, waited = -math.inf, -1, None, 0
    best_dev: dict[str, float] = {}
    for epoch in range(protocol.max_epochs):
        model.train()
        order = list(range(len(train)))
        random.Random(seed * 1000 + epoch).shuffle(order)
        losses = []
        for step_start in range(0, len(order), hparams.batch_size):
            step_order = order[step_start : step_start + hparams.batch_size]
            for batch in _batches(train, micro, prepared.pad_id, step_order):
                inputs = {k: v.to(device) for k, v in batch.items() if k != "index"}
                with torch.autocast(
                    device.type, dtype or torch.float32, enabled=dtype is not None
                ):
                    loss = model(**inputs)["loss"] * len(batch["index"]) / len(step_order)
                scaler.scale(loss).backward()
                losses.append(float(loss.detach()) * len(step_order) / len(batch["index"]))
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), protocol.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        dev = score(model, prepared, "dev", protocol, device, dtype)
        train_loss = float(np.mean(losses)) if losses else float("nan")
        history.append({"epoch": epoch + 1, "train_loss": round(train_loss, 5), "dev": dev})
        log(f"  epoch {epoch + 1}: loss {train_loss:.4f} dev {metric} {dev[metric]:.2f}")
        if not math.isfinite(train_loss):
            log("  loss is not finite; stopping this run")
            break
        if dev[metric] > best_score:
            best_score, best_epoch, best_dev, waited = dev[metric], epoch + 1, dev, 0
            best_state = {
                k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
            }
        else:
            waited += 1
            if waited >= protocol.patience:
                break
    test: dict[str, float] = {}
    if evaluate_test and best_state is not None:
        model.load_state_dict(best_state)
        test = score(model, prepared, "test", protocol, device, dtype)
    del model, optimizer, best_state
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "dev": best_score if math.isfinite(best_score) else float("nan"),
        "dev_scores": best_dev,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "history": history,
        "test": test,
        "precision": precision,
        "seconds": round(time.monotonic() - started, 1),
    }


# -- protocol ---------------------------------------------------------------------------


def _environment(device: torch.device) -> dict[str, Any]:
    import transformers

    import hamic

    env: dict[str, Any] = {
        "hamic": getattr(hamic, "__version__", "?"),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": str(device),
    }
    if device.type == "cuda":
        env["gpu"] = torch.cuda.get_device_name(device)
    try:
        import json
        from importlib import metadata

        direct = json.loads(metadata.distribution("hamic").read_text("direct_url.json") or "{}")
        env["hamic_commit"] = direct.get("vcs_info", {}).get("commit_id")
    except Exception:  # best effort: editable or wheel installs
        env["hamic_commit"] = None
    return env


def _model_commit(backbone: BackboneSpec) -> str | None:
    try:
        from huggingface_hub import HfApi

        return str(HfApi().model_info(backbone.model_id, revision=backbone.revision).sha)
    except Exception:  # local directories, offline runs
        return backbone.revision


def choose_hparams(
    store: ResultStore,
    task: str,
    backbone: BackboneSpec,
    grid: list[HParams],
    seeds: list[int],
) -> tuple[HParams | None, dict[str, float]]:
    """The setting with the best mean dev score once every search run is done."""
    if len(grid) == 1:
        return grid[0], {}
    by_key: dict[str, list[float]] = {}
    for record in store.records(task, backbone.name, "search"):
        by_key.setdefault(record["hparams_key"], []).append(record["dev"])
    means: dict[str, float] = {}
    for hp in grid:
        values = [v for v in by_key.get(hp.key, []) if math.isfinite(v)]
        if len(by_key.get(hp.key, [])) < len(seeds):
            return None, {}
        means[hp.key] = float(np.mean(values)) if values else -math.inf
    best = max(grid, key=lambda hp: means[hp.key])
    return best, {k: round(v, 3) for k, v in means.items()}


@dataclass
class _Runner:
    """Runs one (task, encoder, phase, setting, seed) at a time, encoding each task once."""

    config: BenchmarkConfig
    store: ResultStore
    cache_dir: str | Path
    device: torch.device
    deadline: float | None
    log: Log
    env: dict[str, Any]
    counts: dict[str, int] = field(default_factory=lambda: {"done": 0, "skipped": 0, "waiting": 0})
    _key: tuple[str, str] | None = None
    _prepared: PreparedTask | None = None
    _commit: str | None = None
    _micro: dict[tuple[str, str, int], int] = field(default_factory=dict)

    def _prepare(self, task: str, backbone: BackboneSpec) -> PreparedTask:
        if self._key != (task, backbone.name) or self._prepared is None:
            self._prepared = None  # free the previous task's features first
            self.log(f"{task}/{backbone.name}: preparing data")
            self._prepared = prepare_task(task, backbone, self.config.protocol, self.cache_dir)
            self._commit = _model_commit(backbone)
            self._key = (task, backbone.name)
        return self._prepared

    def _fit(
        self, prepared: PreparedTask, hp: HParams, seed: int, evaluate_test: bool
    ) -> dict[str, Any]:
        """:func:`fine_tune`, halving the micro-batch after a CUDA out-of-memory error.

        The batch size (and so the optimization) is unchanged: smaller micro-batches only
        accumulate gradients. The micro-batch that fits is remembered per task and encoder.
        """
        protocol = self.config.protocol
        key = (prepared.data.spec.name, prepared.backbone.name, hp.batch_size)
        micro = self._micro.get(key) or protocol.micro_batch_size or hp.batch_size
        while True:
            run_protocol = replace(
                protocol,
                micro_batch_size=micro,
                eval_batch_size=min(protocol.eval_batch_size, max(micro * 2, 8)),
            )
            try:
                result = fine_tune(
                    prepared, hp, seed, run_protocol, self.device, evaluate_test, log=self.log
                )
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if micro <= 1:
                    raise
                micro = max(1, micro // 2)
                self.log(f"  CUDA out of memory: retrying with micro-batch {micro}")
                continue
            self._micro[key] = micro
            result["micro_batch_size"] = micro
            return result

    def run(self, task: str, backbone: BackboneSpec, phase: str, hp: HParams, seed: int) -> bool:
        """Do one run unless it is done; ``False`` once the deadline has passed."""
        rel = _rel(task, backbone.name, phase, hp, seed)
        if self.store.has(rel):
            self.counts["skipped"] += 1
            return True
        if self.deadline is not None and time.monotonic() > self.deadline:
            self.log("deadline reached: no new runs in this session")
            return False
        prepared = self._prepare(task, backbone)
        protocol = self.config.protocol
        self.log(f"{task}/{backbone.name} {phase} {hp.key} seed {seed}")
        result = self._fit(prepared, hp, seed, phase == "final")
        record = {
            "task": task,
            "backbone": backbone.name,
            "phase": phase,
            "seed": seed,
            "metric": prepared.metric,
            "hparams": asdict(hp),
            "hparams_key": hp.key,
            **result,
            "model": {"id": backbone.model_id, "commit": self._commit},
            "data": {
                "dataset": prepared.data.spec.dataset,
                "revision": prepared.data.spec.revision,
                "sizes": {r: len(v) for r, v in prepared.data.splits.items()},
                "features": {r: len(v) for r, v in prepared.features.items()},
                "word_level": backbone.segmentation is not None,
            },
            "protocol": asdict(protocol),
            "max_length": prepared.max_length,
            "environment": self.env,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        self.store.put(rel, record)
        self.counts["done"] += 1
        line = f"dev {result['dev']:.2f}"
        if result["test"]:
            line += f" test {result['test'][prepared.metric]:.2f}"
        self.log(f"  -> {line} ({result['seconds'] / 60:.1f} min)")
        return True


def run_benchmark(
    config: BenchmarkConfig,
    store: ResultStore,
    cache_dir: str | Path,
    phases: Sequence[str] = ("search", "final"),
    tasks: Sequence[str] | None = None,
    backbones: Sequence[str] | None = None,
    device: str = "auto",
    deadline: float | None = None,
    log: Log = print,
    wait_seconds: float | None = None,
) -> dict[str, int]:
    """Run every missing search and final run; return counts of runs done and skipped.

    With ``config.follow_ours``, our encoder's searches run first (all tasks), and the other
    encoders run their final seeds with the setting it chose; runs whose task is not yet
    searched are counted as waiting. ``wait_seconds`` makes the call poll for those (a second
    process, e.g. on another GPU, may be doing the search) until they can run or the deadline.

    Args:
        config: The benchmark.
        store: Result files (runs already there are skipped).
        cache_dir: Dataset, model and segmentation cache.
        phases: ``"search"`` and/or ``"final"``.
        tasks: Subset of ``config.tasks``.
        backbones: Subset of ``config.backbones``.
        device: ``"auto"``, ``"cuda"`` or ``"cpu"``.
        deadline: ``time.monotonic()`` value after which no new run starts.
        log: Progress output.
        wait_seconds: Poll interval for runs waiting on another process's search (``None``:
            return instead of waiting).
    """
    torch_device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    if torch_device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    runner = _Runner(
        config, store, cache_dir, torch_device, deadline, log, _environment(torch_device)
    )
    task_list = list(tasks or config.tasks)
    names = list(backbones or config.backbones)
    while True:
        runner.counts["waiting"] = runner.counts["skipped"] = 0
        done_before = runner.counts["done"]
        if not _benchmark_pass(config, store, runner, phases, task_list, names, log):
            return runner.counts
        waiting = runner.counts["waiting"]
        if not waiting or wait_seconds is None:
            return runner.counts
        if runner.counts["done"] > done_before:
            continue  # runs finished meanwhile: look again at once
        if deadline is not None and time.monotonic() + wait_seconds > deadline:
            return runner.counts
        log(f"{waiting} runs wait for another process's search; again in {wait_seconds:g} s")
        time.sleep(wait_seconds)


def _benchmark_pass(
    config: BenchmarkConfig,
    store: ResultStore,
    runner: _Runner,
    phases: Sequence[str],
    tasks: list[str],
    names: list[str],
    log: Log,
) -> bool:
    """One pass over every (task, encoder); ``False`` once the deadline has passed."""
    ours = config.ours() if config.follow_ours else None
    if ours is not None and ours.name in names and "search" in phases:
        # Our searches first, so that the other encoders (maybe on another GPU) can start.
        for task in tasks:
            for hp in config.grid(task, ours).settings():
                for seed in config.seeds_for_search(ours):
                    if not runner.run(task, ours, "search", hp, seed):
                        return False
    for task in tasks:
        for name in names:
            backbone = BACKBONES[name]
            follows = ours is not None and name != ours.name
            leader = ours if follows and ours is not None else backbone
            grid = config.grid(task, leader).settings()
            search_seeds = config.seeds_for_search(leader)
            if "search" in phases and len(grid) > 1 and not follows:
                for hp in grid:
                    for seed in search_seeds:
                        if not runner.run(task, backbone, "search", hp, seed):
                            return False
            if "final" not in phases:
                continue
            final_hp, means = choose_hparams(store, task, leader, grid, search_seeds)
            if final_hp is None:
                log(f"{task}/{name}: {leader.name} search incomplete; final runs wait for it")
                runner.counts["waiting"] += len(config.final_seeds)
                continue
            if means and not follows:
                log(f"{task}/{name}: chose {final_hp.key} (mean dev by setting {means})")
            elif follows:
                log(f"{task}/{name}: {final_hp.key}, as chosen by {leader.name}")
            for seed in config.final_seeds:
                if not runner.run(task, backbone, "final", final_hp, seed):
                    return False
    return True


def _rel(task: str, backbone: str, phase: str, hp: HParams, seed: int) -> str:
    return ResultStore.relative(task, backbone, phase, hp.key, seed)
