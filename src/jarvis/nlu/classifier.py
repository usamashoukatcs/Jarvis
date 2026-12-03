"""Multinomial Naive Bayes intent classifier, implemented from scratch.

Features are word unigrams + bigrams plus character 3-grams (which make the
model robust to typos such as "wheather"). Training applies Laplace
smoothing; prediction works in log space and returns a calibrated
probability via softmax over class log-likelihoods, so the assistant can
refuse to act when it is unsure.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path


def featurize(text: str) -> Counter[str]:
    """Binary bag of features. Numbers collapse to one token ("0") so that
    "what is 25 times 4" and "what is 7 times 9" share their features."""
    text = re.sub(r"\d+(?:\.\d+)?", " 0 ", text.lower())
    words = re.findall(r"[a-z0-9']+", text)
    feats = {f"w:{w}" for w in words}
    feats.update(f"b:{a}_{b}" for a, b in zip(words, words[1:]))
    for w in words:
        padded = f"#{w}#"
        feats.update(f"c:{padded[i : i + 3]}" for i in range(len(padded) - 2))
    return Counter(feats)


@dataclass(frozen=True)
class Prediction:
    intent: str
    confidence: float
    ranking: tuple[tuple[str, float], ...]


class NaiveBayesClassifier:
    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self.classes: list[str] = []
        self.log_prior: dict[str, float] = {}
        self.log_likelihood: dict[str, dict[str, float]] = {}
        self.log_unseen: dict[str, float] = {}
        self.vocab: set[str] = set()

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> NaiveBayesClassifier:
        if len(texts) != len(labels) or not texts:
            raise ValueError("texts and labels must be non-empty and the same length")
        counts: dict[str, Counter[str]] = defaultdict(Counter)
        docs_per_class = Counter(labels)
        for text, label in zip(texts, labels):
            counts[label].update(featurize(text))
        self.vocab = {f for c in counts.values() for f in c}
        v = len(self.vocab)
        self.classes = sorted(docs_per_class)
        n = len(texts)
        for c in self.classes:
            total = sum(counts[c].values())
            denom = total + self.alpha * v
            self.log_prior[c] = math.log(docs_per_class[c] / n)
            self.log_likelihood[c] = {
                f: math.log((cnt + self.alpha) / denom) for f, cnt in counts[c].items()
            }
            self.log_unseen[c] = math.log(self.alpha / denom)
        return self

    def predict(self, text: str) -> Prediction:
        if not self.classes:
            raise RuntimeError("Classifier is not trained")
        feats = {f: n for f, n in featurize(text).items() if f in self.vocab}
        scores = {}
        for c in self.classes:
            ll, unseen = self.log_likelihood[c], self.log_unseen[c]
            scores[c] = self.log_prior[c] + sum(n * ll.get(f, unseen) for f, n in feats.items())
        top = max(scores.values())
        exp = {c: math.exp(s - top) for c, s in scores.items()}
        z = sum(exp.values())
        ranking = tuple(sorted(((c, e / z) for c, e in exp.items()), key=lambda p: -p[1]))
        conf = ranking[0][1] if feats else 0.0
        return Prediction(ranking[0][0], conf, ranking)

    @staticmethod
    def load_dataset(path: Path) -> tuple[list[str], list[str]]:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        texts, labels = [], []
        for intent, examples in data.items():
            texts += examples
            labels += [intent] * len(examples)
        return texts, labels


DATA_PATH = Path(__file__).parent / "data" / "intents.json"


def train_default() -> NaiveBayesClassifier:
    return NaiveBayesClassifier().fit(*NaiveBayesClassifier.load_dataset(DATA_PATH))


@dataclass
class EvalReport:
    accuracy: float
    macro_f1: float
    per_class: dict[str, dict[str, float]]
    confusion: dict[str, Counter[str]]

    def render(self) -> str:
        lines = [f"accuracy  {self.accuracy:.3f}", f"macro-F1  {self.macro_f1:.3f}", ""]
        lines.append(f"{'intent':<20}{'prec':>7}{'rec':>7}{'f1':>7}{'n':>5}")
        for c, m in sorted(self.per_class.items()):
            lines.append(
                f"{c:<20}{m['precision']:>7.2f}{m['recall']:>7.2f}{m['f1']:>7.2f}{int(m['support']):>5}"
            )
        errors = [
            (gold, pred, n)
            for gold, row in self.confusion.items()
            for pred, n in row.items()
            if gold != pred
        ]
        if errors:
            lines += ["", "most common confusions (gold -> predicted):"]
            for gold, pred, n in sorted(errors, key=lambda e: -e[2])[:8]:
                lines.append(f"  {gold} -> {pred}: {n}")
        return "\n".join(lines)


def _stratified_folds(labels: Sequence[str], k: int, seed: int) -> list[list[int]]:
    by_class: dict[str, list[int]] = defaultdict(list)
    for i, y in enumerate(labels):
        by_class[y].append(i)
    rng = random.Random(seed)
    folds: list[list[int]] = [[] for _ in range(k)]
    for idx in by_class.values():
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[j % k].append(i)
    return folds


def cross_validate(
    texts: Sequence[str], labels: Sequence[str], k: int = 5, seed: int = 13
) -> EvalReport:
    """Stratified k-fold cross-validation with per-class precision/recall/F1."""
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    for fold in _stratified_folds(labels, k, seed):
        held = set(fold)
        train_idx = [i for i in range(len(texts)) if i not in held]
        model = NaiveBayesClassifier().fit(
            [texts[i] for i in train_idx], [labels[i] for i in train_idx]
        )
        for i in fold:
            confusion[labels[i]][model.predict(texts[i]).intent] += 1
    return _report(confusion, set(labels))


def _report(confusion: dict[str, Counter[str]], classes: Iterable[str]) -> EvalReport:
    per_class = {}
    total = sum(sum(r.values()) for r in confusion.values())
    correct = sum(confusion[c][c] for c in classes)
    for c in classes:
        tp = confusion[c][c]
        fp = sum(confusion[g][c] for g in classes if g != c)
        fn = sum(confusion[c].values()) - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        per_class[c] = {"precision": p, "recall": r, "f1": f1, "support": tp + fn}
    macro = sum(m["f1"] for m in per_class.values()) / len(per_class)
    return EvalReport(correct / total, macro, per_class, dict(confusion))
