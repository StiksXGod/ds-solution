"""Local extraction metrics. The competition's per-category definition is unconfirmed."""

from collections import Counter
from dataclasses import dataclass

VERTICALS = ("Goods", "Realty", "Services", "Transport")


@dataclass(frozen=True)
class ExtractionCounts:
    gold: int
    predicted: int
    exact_prices: int

    @property
    def precision(self):
        return self.exact_prices / max(1, self.predicted)

    @property
    def recall(self):
        return self.exact_prices / max(1, self.gold)

    @property
    def f1(self):
        return 2 * self.exact_prices / max(1, self.gold + self.predicted)


def counts(chats, predictions):
    gold, predicted, exact = Counter(), Counter(), Counter()
    for chat, prediction in zip(chats, predictions, strict=True):
        if chat.target is None:
            raise ValueError("Targets are required to evaluate extraction F1")
        key = chat.vertical
        gold[key] += chat.target != "NONE"
        predicted[key] += prediction != "NONE"
        exact[key] += prediction != "NONE" and prediction == chat.target
    return {key: ExtractionCounts(gold[key], predicted[key], exact[key]) for key in VERTICALS}


def evaluate_f1(chats, predictions):
    by_vertical = counts(chats, predictions)
    f1 = {key: value.f1 for key, value in by_vertical.items()}
    return {"macro_extractive_f1": sum(f1.values()) / len(f1), **f1}
