"""Vietnamese downstream evaluation suite.

* :mod:`hamic.downstream.tasks` - datasets (pinned), :data:`BENCHMARK` (the six-task subset);
* :mod:`hamic.downstream.finetune` - quick fine-tuning of an exported HAMIC encoder (proxy runs);
* :mod:`hamic.downstream.benchmark` - the encoder comparison: shared heads, a hyper-parameter
  search on dev, then final runs over many seeds, one result file per run.
"""

from hamic.downstream.backbones import BACKBONES, BackboneSpec
from hamic.downstream.finetune import (
    FinetuneConfig,
    TaskResult,
    build_tokenizer,
    run_task,
    save_for_finetuning,
)
from hamic.downstream.tasks import BENCHMARK, TASKS, TaskData, TaskSpec, load_task

__all__ = [
    "BACKBONES",
    "BENCHMARK",
    "TASKS",
    "BackboneSpec",
    "FinetuneConfig",
    "TaskData",
    "TaskResult",
    "TaskSpec",
    "build_tokenizer",
    "load_task",
    "run_task",
    "save_for_finetuning",
]
