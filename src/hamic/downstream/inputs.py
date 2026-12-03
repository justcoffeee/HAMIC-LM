"""Turn task rows into model inputs the same way for every encoder.

Every text becomes *pieces*: token ids with the character span each one covers. Fast tokenizers
give the spans through their offset mapping. Slow tokenizers (PhoBERT) and word-segmented
inputs are tokenized one word at a time, and each piece gets the span of its word. The special
tokens around one or two segments come from probing the tokenizer (:class:`Template`), so the
same code builds ``[CLS] A [SEP]``, ``<s> A </s></s> B </s>`` or any other layout, with token
type ids where the model uses them.

Spans always point into the original text, so labels and answers are scored on the original
syllables whatever the encoder's tokenization.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "IGNORE",
    "Piecer",
    "Segmenter",
    "Template",
    "encode_classification",
    "encode_qa",
    "encode_tokens",
]

IGNORE = -100

#: Splits a text into words: ``(text the model reads, start, end)`` per word.
Segmenter = Callable[[str], list[tuple[str, int, int]]]

Span = tuple[int, int]


def _find(sequence: Sequence[int], part: Sequence[int], start: int = 0) -> int:
    for i in range(start, len(sequence) - len(part) + 1):
        if list(sequence[i : i + len(part)]) == list(part):
            return i
    raise ValueError("probe content not found in the tokenizer's output")


@dataclass(frozen=True)
class Template:
    """Special tokens around one or two segments, learned by probing a tokenizer.

    Attributes:
        prefix: Ids before the first segment (e.g. ``[CLS]``).
        middle: Ids between two segments (e.g. ``</s></s>``).
        suffix: Ids after the last segment.
        single_suffix: Ids after a single segment.
        types: Token type ids of ``(prefix, a, middle, b, suffix)`` when the model takes them,
            else ``None``.
    """

    prefix: tuple[int, ...]
    middle: tuple[int, ...]
    suffix: tuple[int, ...]
    single_suffix: tuple[int, ...]
    types: tuple[int, int, int, int, int] | None = None

    @classmethod
    def probe(cls, tokenizer: Any) -> Template:
        """Read the layout from how ``tokenizer`` encodes ``"x"`` and ``("x", "y")``."""
        x = tokenizer("x", add_special_tokens=False)["input_ids"]
        y = tokenizer("y", add_special_tokens=False)["input_ids"]
        single = tokenizer("x")["input_ids"]
        a = _find(single, x)
        uses_types = "token_type_ids" in getattr(tokenizer, "model_input_names", [])
        pair_enc = tokenizer("x", "y", return_token_type_ids=uses_types)
        pair = pair_enc["input_ids"]
        pa = _find(pair, x)
        pb = _find(pair, y, pa + len(x))
        prefix = tuple(pair[:pa])
        middle = tuple(pair[pa + len(x) : pb])
        suffix = tuple(pair[pb + len(y) :])
        single_suffix = tuple(single[a + len(x) :])
        if prefix != tuple(single[:a]):
            raise ValueError("the tokenizer starts single texts and pairs differently")
        if not middle:  # no pair template: separate the segments like a single one ends
            middle = single_suffix
        types = None
        type_ids = pair_enc.get("token_type_ids") if uses_types else None
        if type_ids and max(type_ids) > 0:
            first = type_ids[0] if pa else type_ids[pa]
            mid = type_ids[pa + len(x)] if pb > pa + len(x) else type_ids[pa]
            last = type_ids[-1] if suffix else type_ids[pb]
            types = (first, type_ids[pa], mid, type_ids[pb], last)
        return cls(prefix, middle, suffix, single_suffix, types)

    def budget(self, pair: bool, max_length: int) -> int:
        """Tokens left for the segments' own pieces."""
        if pair:
            return max_length - len(self.prefix) - len(self.middle) - len(self.suffix)
        return max_length - len(self.prefix) - len(self.single_suffix)

    def build(self, a: Sequence[int], b: Sequence[int] | None = None) -> dict[str, list[int]]:
        """``input_ids`` (and ``token_type_ids``) of one or two segments."""
        if b is None:
            ids = [*self.prefix, *a, *self.single_suffix]
            out = {"input_ids": ids}
            if self.types:
                t = self.types
                out["token_type_ids"] = [t[0]] * len(self.prefix) + [t[1]] * (
                    len(a) + len(self.single_suffix)
                )
            return out
        ids = [*self.prefix, *a, *self.middle, *b, *self.suffix]
        out = {"input_ids": ids}
        if self.types:
            t = self.types
            out["token_type_ids"] = (
                [t[0]] * len(self.prefix)
                + [t[1]] * len(a)
                + [t[2]] * len(self.middle)
                + [t[3]] * len(b)
                + [t[4]] * len(self.suffix)
            )
        return out

    @property
    def a_offset(self) -> int:
        """Position of the first piece of segment A."""
        return len(self.prefix)


@dataclass
class Piecer:
    """Pieces of texts for one encoder.

    Args:
        tokenizer: The encoder's tokenizer.
        segmenter: Word segmenter for word-level encoders (``None``: raw syllable text).
        prepare: Text preparation applied before tokenizing; it must keep the text's length
            so spans stay valid (e.g. :func:`hamic.tokenization.prepare_text`).
    """

    tokenizer: Any
    segmenter: Segmenter | None = None
    prepare: Callable[[str], str] | None = None
    _cache: dict[str, tuple[list[int], list[Span]]] = field(default_factory=dict, repr=False)

    @property
    def per_word(self) -> bool:
        """Whether words are tokenized one at a time (slow tokenizer or segmented input)."""
        return self.segmenter is not None or not getattr(self.tokenizer, "is_fast", False)

    def _prep(self, text: str) -> str:
        if self.prepare is None:
            return text
        prepared = self.prepare(text)
        if len(prepared) != len(text):
            raise ValueError("text preparation must keep the text's length")
        return prepared

    def _word_ids(self, word: str) -> list[int]:
        return list(self.tokenizer(word, add_special_tokens=False)["input_ids"])

    def pieces(self, text: str) -> tuple[list[int], list[Span]]:
        """Token ids of ``text`` and the character span of each (into ``text``)."""
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        model_text = self._prep(text)
        ids: list[int] = []
        spans: list[Span] = []
        if self.per_word:
            words = self.segmenter(model_text) if self.segmenter else _whitespace_words(model_text)
            for word, start, end in words:
                word_ids = self._word_ids(word)
                ids.extend(word_ids)
                spans.extend([(start, end)] * len(word_ids))
        else:
            enc = self.tokenizer(model_text, add_special_tokens=False, return_offsets_mapping=True)
            ids = list(enc["input_ids"])
            for start, end in enc["offset_mapping"]:
                while start < end and model_text[start].isspace():
                    start += 1
                spans.append((start, end))
        if len(self._cache) < 200_000:
            self._cache[text] = (ids, spans)
        return ids, spans

    def word_pieces(self, words: Sequence[str]) -> tuple[list[int], list[int]]:
        """Token ids of pre-split ``words`` and the word index of each piece.

        Word-level encoders read each word with its syllables joined by ``_``.
        """
        ids: list[int] = []
        owner: list[int] = []
        if self.per_word:
            for i, word in enumerate(words):
                text = self._prep(word)
                if self.segmenter is not None:
                    text = "_".join(text.split())
                word_ids = self._word_ids(text)
                ids.extend(word_ids)
                owner.extend([i] * len(word_ids))
            return ids, owner
        starts: dict[int, int] = {}
        text = ""
        for i, word in enumerate(words):
            if i:
                text += " "
            starts[len(text)] = i
            text += word
        piece_ids, spans = self.pieces(text)
        current = -1  # pieces inside a word belong to the word whose first piece came last
        for start, end in spans:
            if end > start and start in starts:
                current = starts[start]
            owner.append(current)
        return piece_ids, owner


def _whitespace_words(text: str) -> list[tuple[str, int, int]]:
    words: list[tuple[str, int, int]] = []
    start = -1
    for i, ch in enumerate(text + " "):
        if ch.isspace():
            if start >= 0:
                words.append((text[start:i], start, i))
                start = -1
        elif start < 0:
            start = i
    return words


# -- task encoders ----------------------------------------------------------------------


def encode_classification(
    rows: Sequence[dict[str, Any]], piecer: Piecer, template: Template, max_length: int
) -> list[dict[str, Any]]:
    """One feature per row; pairs are truncated longest-first."""
    features = []
    for row in rows:
        a = piecer.pieces(row["text"])[0]
        if "text_b" in row:
            b = piecer.pieces(row["text_b"])[0]
            budget = template.budget(True, max_length)
            while len(a) + len(b) > budget:
                if len(a) >= len(b):
                    a = a[:-1]
                else:
                    b = b[:-1]
            enc = template.build(a, b)
        else:
            enc = template.build(a[: template.budget(False, max_length)])
        features.append({**enc, "labels": row["label"]})
    return features


def encode_tokens(
    rows: Sequence[dict[str, Any]],
    piecer: Piecer,
    template: Template,
    labels: list[str],
    max_length: int,
) -> list[dict[str, Any]]:
    """Tags go on the first piece of every word; words cut off by truncation get no piece."""
    index = {label: i for i, label in enumerate(labels)}
    budget = template.budget(False, max_length)
    features = []
    for row in rows:
        ids, owner = piecer.word_pieces(row["tokens"])
        ids, owner = ids[:budget], owner[:budget]
        enc = template.build(ids)
        label_ids = [IGNORE] * len(enc["input_ids"])
        first_token: dict[int, int] = {}
        for position, word in enumerate(owner, start=template.a_offset):
            if word >= 0 and word not in first_token:
                first_token[word] = position
                label_ids[position] = index.get(row["tags"][word], IGNORE)
        features.append(
            {**enc, "labels": label_ids, "first_token": first_token, "words": len(row["tokens"])}
        )
    return features


def encode_qa(
    rows: Sequence[dict[str, Any]],
    piecer: Piecer,
    template: Template,
    max_length: int,
    stride: int = 128,
    max_question: int = 64,
) -> list[dict[str, Any]]:
    """Question first, context second; long contexts become windows overlapping by ``stride``.

    A window that does not contain the whole answer (and every window of an unanswerable
    question) points start and end at position 0, the "no answer" position.
    """
    features = []
    for example, row in enumerate(rows):
        question = piecer.pieces(row["question"])[0][:max_question]
        ctx_ids, ctx_spans = piecer.pieces(row["context"])
        budget = template.budget(True, max_length) - len(question)
        if budget <= stride:
            raise ValueError("max_length too short for the question and the stride")
        answer = row["answers"][0] if row["answers"] else None
        offset = template.a_offset + len(question) + len(template.middle)
        start = 0
        while True:
            end = min(start + budget, len(ctx_ids))
            enc = template.build(question, ctx_ids[start:end])
            offsets: list[Span | None] = [None] * len(enc["input_ids"])
            for k in range(start, end):
                offsets[offset + k - start] = ctx_spans[k]
            start_pos = end_pos = 0
            if answer is not None and end > start:
                a_start = answer["start"]
                a_end = a_start + len(answer["text"])
                window = ctx_spans[start:end]
                if window[0][0] <= a_start and window[-1][1] >= a_end:
                    first = next(k for k, s in enumerate(window) if s[1] > a_start)
                    last = max(k for k, s in enumerate(window) if s[0] < a_end)
                    if last >= first:
                        start_pos, end_pos = offset + first, offset + last
            features.append(
                {
                    **enc,
                    "start_positions": start_pos,
                    "end_positions": end_pos,
                    "example": example,
                    "offsets": offsets,
                }
            )
            if end >= len(ctx_ids):
                break
            start = end - stride
    return features
