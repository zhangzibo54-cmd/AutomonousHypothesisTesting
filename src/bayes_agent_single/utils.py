"""Small shared utility functions.

This module implements:
- stable_softmax_log: numerically stable normalization of log weights.
- write_json: JSON writer that creates parent directories.
- unique_keep_order: de-duplicate lists while preserving first-seen order."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable


def stable_softmax_log(log_values: list[float]) -> list[float]:
    if not log_values:
        return []
    m = max(log_values)
    exps = [math.exp(x - m) for x in log_values]
    s = sum(exps)
    return [x / s for x in exps]


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def unique_keep_order(items: Iterable[str]) -> list[str]:
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            out.append(x)
            seen.add(x)
    return out
