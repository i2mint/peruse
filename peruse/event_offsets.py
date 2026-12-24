"""Ground truth for measuring event-offset chunkers: synthetic data, a fuzzy metric, a slow reference (#1).

Three ways to validate a chunker that finds where events start in a waveform, the three the issue names:

- **synthetic data** with offsets known by construction (:func:`synth_events`: a noise floor with a
  template planted at chosen offsets, small enough for a doctest);
- a **metric tolerant of fuzziness** (:func:`match_offsets`: a found offset is right when it is within
  ``tolerance`` samples of a true one, each used once; precision, recall, F1 and the mean error of the
  matches);
- an **accurate but slow reference** (:func:`xcorr_offsets`: normalised cross-correlation of the
  template against every position, then peak picking), to compare a fast chunker against on any
  waveform, real or synthetic, where the truth is unknown.

>>> wf, truth = synth_events(60, [10, 40], template=[1.0, 3.0, 2.0], noise=0.0)
>>> truth
[10, 40]
>>> xcorr_offsets(wf, [1.0, 3.0, 2.0])
[10, 40]
>>> match_offsets(truth, [11, 55], tolerance=2)["f1"]
0.5
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

__all__ = [
    "DFLT_TOLERANCE",
    "DFLT_THRESHOLD",
    "OffsetDetector",
    "match_offsets",
    "synth_events",
    "xcorr_offsets",
]

#: How far (in samples) a found offset may be from a true one and still count (about one hop).
DFLT_TOLERANCE = 2
#: Normalised cross-correlation a position must reach to be called an event.
DFLT_THRESHOLD = 0.8

#: Anything that finds event offsets (sample indices) in a waveform: a chunker, ``MotifDetector``, ...
OffsetDetector = Callable[[np.ndarray], Sequence[int]]

#: A short tone burst: distinctive under noise, and not constant (a constant has no correlation coefficient).
_DFLT_TEMPLATE = tuple(
    np.round(3.0 * np.sin(np.linspace(0, 3 * np.pi, 24)) * np.hanning(24), 6)
)


def synth_events(
    n: int,
    offsets: Sequence[int],
    *,
    template: Sequence[float] = _DFLT_TEMPLATE,
    noise: float = 0.1,
    seed: int = 0,
) -> tuple[np.ndarray, list[int]]:
    """A noise floor of ``n`` samples with ``template`` added at each of ``offsets``; ``(waveform, offsets)``.

    ``noise`` is the standard deviation of the Gaussian floor (0 for none); ``seed`` makes it
    reproducible. Events may not overlap or run past the end: a benchmark whose truth is ambiguous
    measures nothing.

    >>> wf, truth = synth_events(10, [2], template=[1.0, 2.0], noise=0.0)
    >>> wf.tolist()
    [0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    >>> synth_events(10, [9], template=[1.0, 2.0])
    Traceback (most recent call last):
    ...
    ValueError: event at 9 (length 2) runs past the end of 10 samples
    """
    template = np.asarray(template, dtype=float)
    wf = np.random.default_rng(seed).normal(0.0, noise, n) if noise else np.zeros(n)
    previous_end = 0
    for offset in sorted(offsets):
        if offset < 0 or offset + len(template) > n:
            raise ValueError(
                f"event at {offset} (length {len(template)}) runs past the end of {n} samples"
            )
        if offset < previous_end:
            raise ValueError(
                f"event at {offset} overlaps the one before it (which ends at {previous_end})"
            )
        wf[offset : offset + len(template)] += template
        previous_end = offset + len(template)
    return wf, sorted(offsets)


def match_offsets(
    truth: Sequence[int],
    found: Sequence[int],
    *,
    tolerance: int = DFLT_TOLERANCE,
) -> dict[str, float]:
    """Score ``found`` offsets against ``truth``, tolerating ``tolerance`` samples of fuzziness.

    A found offset matches a true one when they are within ``tolerance``; each is used once (sorted,
    two-pointer, which is a maximum matching for equal tolerances). Returns ``tp``, ``fp``, ``fn``,
    ``precision``, ``recall``, ``f1`` and ``mean_abs_error`` of the matched pairs (``nan`` with none).
    With nothing true and nothing found, precision and recall are 1.0: nothing was missed or invented.

    >>> r = match_offsets([10, 50, 90], [11, 49, 70], tolerance=2)
    >>> (r["tp"], r["fp"], r["fn"], round(r["f1"], 3), r["mean_abs_error"])
    (2, 1, 1, 0.667, 1.0)
    >>> match_offsets([], [])["f1"]
    1.0
    """
    t, f = sorted(truth), sorted(found)
    i = j = tp = 0
    errors: list[int] = []
    while i < len(t) and j < len(f):
        if abs(t[i] - f[j]) <= tolerance:
            errors.append(abs(t[i] - f[j]))
            tp += 1
            i += 1
            j += 1
        elif f[j] < t[i]:
            j += 1
        else:
            i += 1
    fp, fn = len(f) - tp, len(t) - tp
    precision = tp / (tp + fp) if tp + fp else 1.0 if not t else 0.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_abs_error": float(np.mean(errors)) if errors else float("nan"),
    }


def xcorr_offsets(
    wf: Sequence[float],
    template: Sequence[float],
    *,
    threshold: float = DFLT_THRESHOLD,
    min_distance: int | None = None,
) -> list[int]:
    """Offsets where ``template`` occurs in ``wf``: normalised cross-correlation, then non-maximum suppression.

    The score at each position is the correlation coefficient of the template with the window there
    (so it is 1.0 for a perfect, amplitude-scaled match and insensitive to the noise floor's level),
    computed for every position directly: accurate and ``O(len(wf) * len(template))``, a reference rather
    than a detector to ship. Positions scoring at least ``threshold`` are kept strongest first, each
    suppressing others within ``min_distance`` (default: the template's length).
    """
    wf = np.asarray(wf, dtype=float)
    template = np.asarray(template, dtype=float)
    m = len(template)
    if m == 0 or len(wf) < m:
        return []
    min_distance = m if min_distance is None else min_distance
    centred = template - template.mean()
    norm = np.sqrt((centred**2).sum())
    windows = np.lib.stride_tricks.sliding_window_view(wf, m)
    window_centred = windows - windows.mean(axis=1, keepdims=True)
    denominator = np.sqrt((window_centred**2).sum(axis=1)) * norm
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = np.where(
            denominator > 0, (window_centred @ centred) / denominator, 0.0
        )
    chosen: list[int] = []
    for position in np.argsort(-scores, kind="stable"):
        if scores[position] < threshold:
            break
        if all(abs(position - c) >= min_distance for c in chosen):
            chosen.append(int(position))
    return sorted(chosen)
