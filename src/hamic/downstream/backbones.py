"""Encoders compared on the downstream benchmark.

Only the encoder changes between runs; the task heads, losses, decoding and metrics are shared
(:mod:`hamic.downstream.heads`). What belongs to an encoder is its tokenizer, its input
convention (PhoBERT reads word-segmented text) and its context length.

HuITBERT is not listed: no public paper or weights were found (2026-12-03).
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["BACKBONES", "BackboneSpec"]


@dataclass(frozen=True)
class BackboneSpec:
    """One encoder.

    Attributes:
        name: Short id used in result paths.
        model_id: Hugging Face model id (or a local directory).
        revision: Pinned model commit (``None``: the default branch at download time; the
            resolved commit is recorded in every result).
        max_length: Longest input in tokens, special tokens included.
        segmentation: ``"rdrsegmenter"`` when the model reads word-segmented text (syllables of
            a word joined by ``_``), else ``None`` (raw syllable text).
        preprocess: ``"hamic"`` applies :func:`hamic.tokenization.prepare_text` (HAMIC's
            pretraining text preparation), else nothing.
        fp16: Whether float16 autocast is safe (mDeBERTa overflows in float16; it runs in
            float32 where bfloat16 is unavailable).
        size: ``"base"`` or ``"large"``; picks the default learning-rate grid.
        ours: The model under study (gets the wider hyper-parameter search).
        tokenizer_json: Load ``tokenizer.json`` directly as a fast tokenizer, ignoring the
            ``tokenizer_class`` of the model's config (BamiBERT declares XLMRobertaTokenizer
            for a byte-level BPE file, which recent ``transformers`` reject).
    """

    name: str
    model_id: str
    revision: str | None = None
    max_length: int = 512
    segmentation: str | None = None
    preprocess: str | None = None
    fp16: bool = True
    size: str = "base"
    ours: bool = False
    tokenizer_json: bool = False


BACKBONES: dict[str, BackboneSpec] = {
    spec.name: spec
    for spec in [
        BackboneSpec("vimobert-s", "HaianCao/ViMoBERT-S", preprocess="hamic", ours=True),
        BackboneSpec("mbert", "google-bert/bert-base-multilingual-cased"),
        BackboneSpec("xlmr-base", "FacebookAI/xlm-roberta-base"),
        BackboneSpec("xlmr-large", "FacebookAI/xlm-roberta-large", size="large"),
        BackboneSpec("mdeberta-v3", "microsoft/mdeberta-v3-base", fp16=False),
        BackboneSpec("bamibert", "Qualcomm-AI-Research/BamiBERT", tokenizer_json=True),
        # PhoBERT: 256 positions, word-segmented input (RDRSegmenter, as in its paper).
        BackboneSpec(
            "phobert-base", "vinai/phobert-base", max_length=256, segmentation="rdrsegmenter"
        ),
        BackboneSpec(
            "phobert-base-v2", "vinai/phobert-base-v2", max_length=256, segmentation="rdrsegmenter"
        ),
        BackboneSpec(
            "phobert-large",
            "vinai/phobert-large",
            max_length=256,
            segmentation="rdrsegmenter",
            size="large",
        ),
        BackboneSpec("visobert", "uitnlp/visobert"),
        BackboneSpec("cafebert", "uitnlp/CafeBERT", size="large"),
        BackboneSpec("mmbert-base", "jhu-clsp/mmBERT-base"),
        BackboneSpec("sealion-modernbert-300m", "aisingapore/SEA-LION-ModernBERT-300M"),
        BackboneSpec(
            "sealion-modernbert-600m", "aisingapore/SEA-LION-ModernBERT-600M", size="large"
        ),
    ]
}
