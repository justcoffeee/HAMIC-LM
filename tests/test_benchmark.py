"""Encoder comparison: input templates, pieces, shared heads, protocol and result files."""

import json
import warnings

import pytest

from hamic.data import TokenizedCorpus
from hamic.downstream import TaskData, TaskSpec, build_tokenizer, save_for_finetuning
from hamic.downstream import benchmark as bench
from hamic.downstream.backbones import BACKBONES, BackboneSpec
from hamic.downstream.heads import load_encoder
from hamic.downstream.inputs import Piecer, Template, encode_qa, encode_tokens
from hamic.downstream.metrics import entity_scores, token_accuracy
from hamic.downstream.results import ResultStore, summarize
from hamic.downstream.segment import align_words
from hamic.modeling import ModelPreset
from hamic.modeling.factory import build_model
from tests.test_training import _config, tokenized  # noqa: F401 (pytest fixture)


@pytest.fixture
def fast_tokenizer(tokenized):  # noqa: F811
    return build_tokenizer(TokenizedCorpus(tokenized).tokenizer_file(), max_length=48)


@pytest.fixture
def slow_tokenizer(tmp_path):
    from transformers import BertTokenizer

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "x", "y", "hà", "nội", "_", "là", "thủ"]
    path = tmp_path / "vocab.txt"
    path.write_text("\n".join(vocab), encoding="utf-8")
    return BertTokenizer(str(path), do_lower_case=True)


@pytest.fixture
def model_dir(tmp_path, tokenized, fast_tokenizer):  # noqa: F811
    config = _config(tmp_path, tokenized, architecture="modernbert")
    model = build_model(ModelPreset.from_yaml(config.model_preset), seed=0)
    out = save_for_finetuning(model, tmp_path / "model")
    fast_tokenizer.save_pretrained(out)
    return out


# -- inputs -----------------------------------------------------------------------------


def test_template_probe_reads_both_layouts(fast_tokenizer, slow_tokenizer):
    bert = Template.probe(slow_tokenizer)
    cls, sep = slow_tokenizer.cls_token_id, slow_tokenizer.sep_token_id
    assert (bert.prefix, bert.middle, bert.suffix) == ((cls,), (sep,), (sep,))
    assert bert.types == (0, 0, 0, 1, 1)
    built = bert.build([7], [8])
    assert built["input_ids"] == [cls, 7, sep, 8, sep]
    assert built["token_type_ids"] == [0, 0, 0, 1, 1]
    hamic = Template.probe(fast_tokenizer)
    assert hamic.prefix == (fast_tokenizer.bos_token_id,)
    assert hamic.types is None


def test_fast_pieces_point_into_the_text(fast_tokenizer):
    text = "Bệnh nhân ở Hà Nội đã khỏi."
    ids, spans = Piecer(fast_tokenizer).pieces(text)
    assert len(ids) == len(spans)
    assert "".join(text[s:e] for s, e in spans).replace(" ", "") == text.replace(" ", "")


def test_word_pieces_label_the_first_piece_of_every_word(fast_tokenizer, slow_tokenizer):
    words = ["Hà", "Nội", "là", "thủ", "đô"]
    for piecer in (Piecer(fast_tokenizer), Piecer(slow_tokenizer)):
        ids, owner = piecer.word_pieces(words)
        assert len(ids) == len(owner)
        assert sorted(set(owner) - {-1}) == list(range(len(words)))
    rows = [{"tokens": words, "tags": ["B-LOC", "I-LOC", "O", "O", "O"]}]
    template = Template.probe(fast_tokenizer)
    (feature,) = encode_tokens(rows, Piecer(fast_tokenizer), template, ["B-LOC", "I-LOC", "O"], 48)
    labelled = [x for x in feature["labels"] if x != -100]
    assert labelled == [0, 1, 2, 2, 2]
    assert feature["words"] == 5


def test_word_level_input_joins_syllables(slow_tokenizer):
    seen = []

    class Recording:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

        def __call__(self, text, **kwargs):
            seen.append(text)
            return self.tokenizer(text, **kwargs)

    piecer = Piecer(Recording(slow_tokenizer), segmenter=lambda text: [])
    piecer.word_pieces(["Hà Nội", "là"])
    assert seen == ["Hà_Nội", "là"]


def test_qa_windows_mark_the_answer(fast_tokenizer):
    context = "Hà Nội là thủ đô của Việt Nam. " * 6
    rows = [
        {
            "context": context,
            "question": "Thủ đô là gì?",
            "answers": [{"text": "Việt Nam", "start": context.index("Việt Nam")}],
        }
    ]
    feats = encode_qa(rows, Piecer(fast_tokenizer), Template.probe(fast_tokenizer), 40, stride=8)
    assert len(feats) > 1  # the context does not fit one window
    marked = [f for f in feats if f["start_positions"]]
    assert marked
    f = marked[0]
    start = f["offsets"][f["start_positions"]][0]
    end = f["offsets"][f["end_positions"]][1]
    assert context[start:end] == "Việt Nam"
    assert all(len(f["input_ids"]) <= 40 for f in feats)


def test_align_words_maps_segments_back():
    text = "Bệnh viện Bạch Mai, COVID-19"
    spans = align_words(text, ["Bệnh_viện", "Bạch_Mai", ",", "COVID", "-", "19"])
    assert [text[s:e] for _, s, e in spans] == ["Bệnh viện", "Bạch Mai", ",", "COVID", "-", "19"]
    # A word the segmenter rewrote gets an empty span; the next word still aligns.
    rewritten = align_words("a b", ["a", "zzz", "b"])
    assert [(s, e) for _, s, e in rewritten] == [(0, 1), (2, 2), (2, 3)]


# -- metrics ----------------------------------------------------------------------------


def test_entity_scores_macro_averages_types():
    gold = [["B-PER", "I-PER", "O", "B-LOC", "O", "B-LOC"]]
    pred = [["B-PER", "I-PER", "O", "B-LOC", "O", "O"]]
    scores = entity_scores(pred, gold)
    assert scores["entity_f1"] == pytest.approx(80.0)
    assert scores["entity_macro_f1"] == pytest.approx((100 + 66.67) / 2, abs=0.01)
    assert token_accuracy(pred, gold) == pytest.approx(83.33, abs=0.01)


# -- protocol ---------------------------------------------------------------------------


def _spec(kind, metric):
    return TaskSpec(f"toy-{kind}", kind, "toy/dataset", "0" * 40, metric=metric)


def _toy(kind):
    if kind == "sequence":
        rows = [
            {"text": f"câu số {i} rất {'tốt' if i % 2 else 'tệ'}", "label": i % 2}
            for i in range(16)
        ]
        return TaskData(
            _spec(kind, "macro_f1"),
            {"train": rows, "dev": rows[:4], "test": rows[:6]},
            ["tệ", "tốt"],
        )
    if kind == "token":
        rows = [
            {
                "tokens": ["Bệnh", "nhân", "ở", "Hà", "Nội"],
                "tags": ["O", "O", "O", "B-LOC", "I-LOC"],
            }
        ] * 8
        return TaskData(
            _spec(kind, "entity_f1"),
            {"train": rows, "dev": rows[:2], "test": rows[:2]},
            ["B-LOC", "I-LOC", "O"],
        )
    context = "Hà Nội là thủ đô của Việt Nam. Thành phố có nhiều hồ đẹp."
    rows = [
        {
            "id": "a",
            "context": context,
            "question": "Thủ đô của Việt Nam là gì?",
            "answers": [{"text": "Hà Nội", "start": 0}],
        },
        {"id": "b", "context": context, "question": "Dân số là bao nhiêu?", "answers": []},
    ] * 4
    return TaskData(_spec(kind, "f1"), {"train": rows, "dev": rows[:2], "test": rows[:2]}, [])


def _protocol():
    return bench.Protocol(max_epochs=2, patience=1, max_length=48, eval_batch_size=4, qa_stride=8)


@pytest.mark.parametrize(
    ("kind", "keys"),
    [
        ("sequence", {"accuracy", "macro_f1", "weighted_f1"}),
        ("token", {"accuracy", "weighted_f1", "entity_f1", "entity_macro_f1"}),
        ("qa", {"exact_match", "f1"}),
    ],
)
def test_fine_tune_every_kind(model_dir, fast_tokenizer, kind, keys):
    backbone = BackboneSpec("toy", str(model_dir), max_length=48)
    prepared = bench.prepare_task(
        "toy",
        backbone,
        _protocol(),
        model_dir.parent / "cache",
        tokenizer=fast_tokenizer,
        data=_toy(kind),
    )
    import torch

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = bench.fine_tune(
            prepared,
            bench.HParams(1e-3, 4),
            1,
            _protocol(),
            torch.device("cpu"),
            evaluate_test=True,
            encoder_factory=lambda: load_encoder(str(model_dir)),
            log=lambda _: None,
        )
    assert set(result["test"]) == keys
    assert 1 <= result["best_epoch"] <= result["epochs_run"] <= 2
    assert len(result["history"]) == result["epochs_run"]


def test_benchmark_searches_then_resumes(model_dir, fast_tokenizer, tmp_path, monkeypatch):
    toy = BackboneSpec("toy", str(model_dir), max_length=48)
    ours = BackboneSpec("toy-ours", str(model_dir), max_length=48, ours=True)
    monkeypatch.setitem(BACKBONES, "toy", toy)
    monkeypatch.setitem(BACKBONES, "toy-ours", ours)
    monkeypatch.setattr(bench, "load_task", lambda *a, **k: _toy("sequence"))
    monkeypatch.setattr(bench, "load_tokenizer", lambda backbone: fast_tokenizer)
    config = bench.BenchmarkConfig(
        tasks=["vsmec"],
        backbones=["toy", "toy-ours"],
        final_seeds=[1, 2],
        search_seeds=[7],
        search_seeds_ours=[7, 8],
        grids={
            "base": bench.Grid((1e-3,)),
            "large": bench.Grid((1e-3,)),
            "ours": bench.Grid((1e-3, 5e-4)),
        },
        protocol=_protocol(),
    )
    store = ResultStore(tmp_path / "results", remote=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        counts = bench.run_benchmark(
            config, store, tmp_path / "cache", device="cpu", log=lambda _: None
        )
    # toy: one setting, no search, 2 finals; toy-ours: 2 settings x 2 seeds + 2 finals.
    assert counts["done"] == 2 + 4 + 2
    finals = list(store.records("vsmec", "toy-ours", "final"))
    assert len(finals) == 2
    assert all(r["test"] for r in finals)
    assert all(not r["test"] for r in store.records("vsmec", "toy-ours", "search"))
    again = bench.run_benchmark(
        config, store, tmp_path / "cache", device="cpu", log=lambda _: None
    )
    assert again["done"] == 0
    summary = summarize(store, config.tasks, config.backbones)
    cell = summary["cells"]["vsmec"]["toy"]
    assert cell["n"] == 2
    assert cell["metric"] == "macro_f1"
    assert "toy-ours" in (store.root / "summary.md").read_text(encoding="utf-8")
    record = json.loads(next((store.root / "vsmec" / "toy" / "final").glob("*.json")).read_text())
    assert record["environment"]["torch"]
    assert record["hparams"]["learning_rate"] == 1e-3


def test_benchmark_others_follow_our_choice(model_dir, fast_tokenizer, tmp_path, monkeypatch):
    toy = BackboneSpec("toy", str(model_dir), max_length=48)
    ours = BackboneSpec("toy-ours", str(model_dir), max_length=48, ours=True)
    monkeypatch.setitem(BACKBONES, "toy", toy)
    monkeypatch.setitem(BACKBONES, "toy-ours", ours)
    monkeypatch.setattr(bench, "load_task", lambda *a, **k: _toy("sequence"))
    monkeypatch.setattr(bench, "load_tokenizer", lambda backbone: fast_tokenizer)
    config = bench.BenchmarkConfig(
        tasks=["vsmec"],
        backbones=["toy", "toy-ours"],
        final_seeds=[1],
        search_seeds=[7],
        search_seeds_ours=[7],
        grids={
            "base": bench.Grid((1e-2, 2e-2)),  # ignored: toy follows toy-ours
            "large": bench.Grid((1e-2,)),
            "ours": bench.Grid((1e-3, 5e-4)),
        },
        protocol=_protocol(),
        follow_ours=True,
    )
    store = ResultStore(tmp_path / "results", remote=None)
    quiet = {"device": "cpu", "log": lambda _: None}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Only the follower: it must wait for our search (no polling here).
        waiting = bench.run_benchmark(config, store, tmp_path / "c", backbones=["toy"], **quiet)
        assert waiting == {"done": 0, "skipped": 0, "waiting": 1}
        counts = bench.run_benchmark(config, store, tmp_path / "c", **quiet)
    # toy-ours: 2 settings x 1 seed + 1 final; toy: no search, 1 final.
    assert counts["done"] == 2 + 1 + 1
    assert not list(store.records("vsmec", "toy", "search"))
    (chosen,) = store.records("vsmec", "toy-ours", "final")
    (follower,) = store.records("vsmec", "toy", "final")
    assert follower["hparams"] == chosen["hparams"]
    assert follower["hparams"]["learning_rate"] in {1e-3, 5e-4}


def test_benchmark_config_loads():
    config = bench.BenchmarkConfig.from_yaml("configs/downstream/benchmark.yaml")
    assert config.follow_ours
    assert config.ours().name == "vimobert-s"
    assert len(config.final_seeds) == 10
    assert config.tasks == ["phoner", "vsmec", "vihsd", "viquad2", "vtoc", "pos"]
    ours = BACKBONES["vimobert-s"]
    assert len(config.grid("vsmec", ours).settings()) > len(
        config.grid("vsmec", BACKBONES["mbert"]).settings()
    )
    assert config.grid("viquad2", ours) != config.grid("vsmec", ours)


def test_result_store_seeds_from_an_old_folder(tmp_path):
    class Remote:
        def __init__(self):
            self.files = {}

        def put_bytes(self, path, data, message):
            self.files[path] = data

    old = ResultStore(tmp_path / "old")
    old.put("phoner/mbert/final/lr5e-05-bs32-wu0.1-seed1.json", {"test": {"entity_f1": 93.5}})
    old.put("phoner/mdeberta-v3/final/lr2e-05-bs32-wu0.1-seed1.json", {"test": {"f1": 0.0}})
    old.put_text("summary.md", "old summary")
    remote = Remote()
    new = ResultStore(tmp_path / "new", remote=remote)
    new.put("phoner/xlmr-base/final/lr5e-05-bs32-wu0.1-seed1.json", {"test": {"f1": 94.6}})

    assert new.seed_from(tmp_path / "old", backbones=["mbert", "xlmr-base"]) == 1
    assert new.has("phoner/mbert/final/lr5e-05-bs32-wu0.1-seed1.json")
    assert not new.has("phoner/mdeberta-v3/final/lr2e-05-bs32-wu0.1-seed1.json")
    assert not (tmp_path / "new" / "summary.md").exists()
    assert "benchmark/phoner/mbert/final/lr5e-05-bs32-wu0.1-seed1.json" in remote.files
    assert new.seed_from(tmp_path / "old", backbones=["mbert", "xlmr-base"]) == 0  # idempotent
