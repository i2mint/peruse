# peruse.event_offsets

Ground truth for measuring event-offset chunkers: synthetic data, a fuzzy metric, a slow reference (#1).

Three ways to validate a chunker that finds where events start in a waveform, the three the issue names:

- **synthetic data** with offsets known by construction ([`synth_events()`](#peruse.event_offsets.synth_events): a noise floor with a
  template planted at chosen offsets, small enough for a doctest);
- a **metric tolerant of fuzziness** ([`match_offsets()`](#peruse.event_offsets.match_offsets): a found offset is right when it is within
  `tolerance` samples of a true one, each used once; precision, recall, F1 and the mean error of the
  matches);
- an **accurate but slow reference** ([`xcorr_offsets()`](#peruse.event_offsets.xcorr_offsets): normalised cross-correlation of the
  template against every position, then peak picking), to compare a fast chunker against on any
  waveform, real or synthetic, where the truth is unknown.

```pycon
>>> wf, truth = synth_events(60, [10, 40], template=[1.0, 3.0, 2.0], noise=0.0)
>>> truth
[10, 40]
>>> xcorr_offsets(wf, [1.0, 3.0, 2.0])
[10, 40]
>>> match_offsets(truth, [11, 55], tolerance=2)["f1"]
0.5
```

### Module Attributes

| [`DFLT_TOLERANCE`](#peruse.event_offsets.DFLT_TOLERANCE)   | How far (in samples) a found offset may be from a true one and still count (about one hop).   |
|-------------------------------------------------------------------|-----------------------------------------------------------------------------------------------|
| [`DFLT_THRESHOLD`](#peruse.event_offsets.DFLT_THRESHOLD)   | Normalised cross-correlation a position must reach to be called an event.                     |
| [`OffsetDetector`](#peruse.event_offsets.OffsetDetector)   | a chunker, `MotifDetector`, ...                                                               |

### Functions

| [`match_offsets`](#peruse.event_offsets.match_offsets)(truth, found, \*[, tolerance])      | Score `found` offsets against `truth`, tolerating `tolerance` samples of fuzziness.                  |
|----------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------|
| [`synth_events`](#peruse.event_offsets.synth_events)(n, offsets, \*[, template, ...])     | A noise floor of `n` samples with `template` added at each of `offsets`; `(waveform, offsets)`.      |
| [`xcorr_offsets`](#peruse.event_offsets.xcorr_offsets)(wf, template, \*[, threshold, ...]) | Offsets where `template` occurs in `wf`: normalised cross-correlation, then non-maximum suppression. |

### peruse.event_offsets.DFLT_THRESHOLD *= 0.8*

Normalised cross-correlation a position must reach to be called an event.

### peruse.event_offsets.DFLT_TOLERANCE *= 2*

How far (in samples) a found offset may be from a true one and still count (about one hop).

### peruse.event_offsets.OffsetDetector

a chunker, `MotifDetector`, …

* **Type:**
  Anything that finds event offsets (sample indices) in a waveform

alias of [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`ndarray`], [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]]

### peruse.event_offsets.match_offsets(truth, found, `*`, tolerance=2)

Score `found` offsets against `truth`, tolerating `tolerance` samples of fuzziness.

A found offset matches a true one when they are within `tolerance`; each is used once (sorted,
two-pointer, which is a maximum matching for equal tolerances). Returns `tp`, `fp`, `fn`,
`precision`, `recall`, `f1` and `mean_abs_error` of the matched pairs (`nan` with none).
With nothing true and nothing found, precision and recall are 1.0: nothing was missed or invented.

```pycon
>>> r = match_offsets([10, 50, 90], [11, 49, 70], tolerance=2)
>>> (r["tp"], r["fp"], r["fn"], round(r["f1"], 3), r["mean_abs_error"])
(2, 1, 1, 0.667, 1.0)
>>> match_offsets([], [])["f1"]
1.0
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`float`](https://docs.python.org/3/builtins/functions.html#float)]

### peruse.event_offsets.synth_events(n, offsets, `*`, template=(np.float64(0.0), np.float64(0.022161), np.float64(0.159593), np.float64(0.448677), np.float64(0.808014), np.float64(1.060859), np.float64(1.011232), np.float64(0.540219), np.float64(-0.322037), np.float64(-1.383947), np.float64(-2.349456), np.float64(-2.923573), np.float64(-2.923573), np.float64(-2.349456), np.float64(-1.383947), np.float64(-0.322037), np.float64(0.540219), np.float64(1.011232), np.float64(1.060859), np.float64(0.808014), np.float64(0.448677), np.float64(0.159593), np.float64(0.022161), np.float64(0.0)), noise=0.1, seed=0)

A noise floor of `n` samples with `template` added at each of `offsets`; `(waveform, offsets)`.

`noise` is the standard deviation of the Gaussian floor (0 for none); `seed` makes it
reproducible. Events may not overlap or run past the end: a benchmark whose truth is ambiguous
measures nothing.

```pycon
>>> wf, truth = synth_events(10, [2], template=[1.0, 2.0], noise=0.0)
>>> wf.tolist()
[0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
>>> synth_events(10, [9], template=[1.0, 2.0])
Traceback (most recent call last):
...
ValueError: event at 9 (length 2) runs past the end of 10 samples
```

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[`ndarray`, [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]]

### peruse.event_offsets.xcorr_offsets(wf, template, `*`, threshold=0.8, min_distance=None)

Offsets where `template` occurs in `wf`: normalised cross-correlation, then non-maximum suppression.

The score at each position is the correlation coefficient of the template with the window there
(so it is 1.0 for a perfect, amplitude-scaled match and insensitive to the noise floor’s level),
computed for every position directly: accurate and `O(len(wf) * len(template))`, a reference rather
than a detector to ship. Positions scoring at least `threshold` are kept strongest first, each
suppressing others within `min_distance` (default: the template’s length).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]
