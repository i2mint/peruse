> built 2026-12-24 02:01 UTC from 4d045d8 (master) · peruse 0.0.13. Details: build_info.json

# index.html.md

# peruse

Explore a waveform with slang

To install:	`pip install peruse`

# Example

```python
from numpy import *
from hum import disp_wf, plot_wf
import soundfile as sf
from peruse.single_wf_snip_analysis import TaggedWaveformAnalysisExtended
import os
import pickle

try:
    from slang.util_data import displayable_unichr
    unichr_code_of_snip = array(displayable_unichr
                                + list(unique(list(set(range(33, 20000)).difference(displayable_unichr)))))
    snip_of_unichr_code = (nan * empty(unichr_code_of_snip.max() + 1)).astype(int)
    snip_of_unichr_code[unichr_code_of_snip] = arange(len(unichr_code_of_snip))

    def snip_to_str(snip):
        return chr(unichr_code_of_snip[snip])
except ImportError as e:
    def snip_to_str(snip):
        return chr(33 + snip)
    
def string_of_snips(snips):
    return "".join(map(snip_to_str, snips))
```

```python
filepath = "Enter audio filepath here"
wf, sr = sf.read(filepath)
disp_wf(wf, sr)
```

## Unsupervised

Perhaps you just want to get a perspective on your sound, without specifying annotations.

Perhaps you don’t know what to annotate and you want snips to help you find patterns to annotate.

Fit the snipper

```python
from peruse.single_wf_snip_analysis import TaggedWaveformAnalysisExtended

tw = TaggedWaveformAnalysisExtended(sr=sr, 
                                    tile_size_frm=2048, 
                                    chk_size_frm=43008, 
                                    prior_count=1)
tw.fit(wf)
```

Get the snips of a waveform (here the same as fit with, but could be another)

```python
snips = tw.snips_of_wf(wf)
len(snips), len(unique(snips))
```

View them as characters

```python
print(string_of_snips(snips))
```

```default
annkncckkobbjhihjacjcjeneijaeofgibiecikjjkdnhajekachbobchoadkjjjjknkkkjofglmijaiinieajdccnkjnollil
hjhkokejkeacdkcofgaldikljnekdijekkjieoboocinchjadannadnnjofgiiielaekheiccnkkeejlbbllichckkinojaeoa
aofgllllnadkdkcneian
```

Plot (inverse of) snip probabilities (says how rare they are (outliers) from the perspective of the wf that was used to fit, and gives SOME view of the sound)

```python
tw.plot_tiles(1 / array(list(map(tw.prob_of_snip.get, snips))));
```

```python
tw.plot_tiles(log(1 / array(list(map(tw.prob_of_snip.get, snips)))));
```


# api.html.md

# API reference

| [`peruse`](_autosummary/peruse.html.md#module-peruse)   | Explore a waveform with slang: tag, cluster and compare its snips.   |
|-------------------------------------------------------------------------|----------------------------------------------------------------------|


# _autosummary/peruse.html.md

# peruse

Explore a waveform with slang: tag, cluster and compare its snips.

### Modules

| [`doc_simil`](_autosummary/peruse.doc_simil.html.md#module-peruse.doc_simil)                             | Similarity between waveforms seen as documents of snips (tf-idf vectors and their distances).            |
|----------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| [`event_offsets`](_autosummary/peruse.event_offsets.html.md#module-peruse.event_offsets)                     | Ground truth for measuring event-offset chunkers: synthetic data, a fuzzy metric, a slow reference (#1). |
| [`single_wf_snip_analysis`](_autosummary/peruse.single_wf_snip_analysis.html.md#module-peruse.single_wf_snip_analysis) | Explore waveforms using "snips" - discrete symbols representing audio patterns.                          |
| [`slang_lite_py2http_ws`](_autosummary/peruse.slang_lite_py2http_ws.html.md#module-peruse.slang_lite_py2http_ws)     | Webservice for single_wf_snip_analysis (Explore a single waveform with slang)                            |
| [`slang_lite_ws`](_autosummary/peruse.slang_lite_ws.html.md#module-peruse.slang_lite_ws)                     | Webservice for single_wf_snip_analysis (Explore a single waveform with slang)                            |
| [`util`](_autosummary/peruse.util.html.md#module-peruse.util)                                       | Signal helpers shared by the package: spectra, padding, plotting and a few functional tools.             |


# _autosummary/peruse.doc_simil.html.md

# peruse.doc_simil

Similarity between waveforms seen as documents of snips (tf-idf vectors and their distances).

### Classes

| [`DocSimilScorer`](_autosummary/peruse.doc_simil.html.md#peruse.doc_simil.DocSimilScorer)([vectorizer])              |    |
|--------------------------------------------------------------------------------------------|----|
| [`SnipDocSimilScorer`](_autosummary/peruse.doc_simil.html.md#peruse.doc_simil.SnipDocSimilScorer)([vectorizer, snipper]) |    |
| [`SnipSeqStore`](_autosummary/peruse.doc_simil.html.md#peruse.doc_simil.SnipSeqStore)(snips[, doc_size])           |    |
| `Utils`()                                                                                  |    |

### *class* peruse.doc_simil.DocSimilScorer(vectorizer=TfidfVectorizer(preprocessor=<function snips_to_str>, token_pattern=None, tokenizer=<class 'list'>))

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

```pycon
>>> dss = DocSimilScorer()
>>> snips_to_learn_with = [[2, 0, 1, 0], [2, 0, 2, 0]]
>>> _ = dss.fit_vectorizer(snips_to_learn_with)
>>>
>>> vect = dss.docs_to_vect([[2, 0, 1, 0]]).toarray()
>>> assert np.isclose(vect, np.array([[0.75726441, 0.53215436, 0.37863221]])).all()
>>>
>>> simil_scores = dss.simil_scores([[2, 0, 2, 0]],
...                                 [[2, 0, 2, 0], [2, 0, 1, 0], [2, 2, 2, 2]])
>>> assert np.isclose(simil_scores,
...                   np.array([0., 0.1967998, 0.29289322])).all()
```

### *class* peruse.doc_simil.SnipDocSimilScorer(vectorizer=TfidfVectorizer(preprocessor=<function snips_to_str>, token_pattern=None, tokenizer=<class 'list'>), snipper=<slang.snippers.FittableSnipper object>)

Bases: [`DocSimilScorer`](_autosummary/peruse.doc_simil.html.md#peruse.doc_simil.DocSimilScorer)

### *class* peruse.doc_simil.SnipSeqStore(snips, doc_size=20)

Bases: `KvReader`


# _autosummary/peruse.event_offsets.html.md

# peruse.event_offsets

Ground truth for measuring event-offset chunkers: synthetic data, a fuzzy metric, a slow reference (#1).

Three ways to validate a chunker that finds where events start in a waveform, the three the issue names:

- **synthetic data** with offsets known by construction ([`synth_events()`](_autosummary/peruse.event_offsets.html.md#peruse.event_offsets.synth_events): a noise floor with a
  template planted at chosen offsets, small enough for a doctest);
- a **metric tolerant of fuzziness** ([`match_offsets()`](_autosummary/peruse.event_offsets.html.md#peruse.event_offsets.match_offsets): a found offset is right when it is within
  `tolerance` samples of a true one, each used once; precision, recall, F1 and the mean error of the
  matches);
- an **accurate but slow reference** ([`xcorr_offsets()`](_autosummary/peruse.event_offsets.html.md#peruse.event_offsets.xcorr_offsets): normalised cross-correlation of the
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

| [`DFLT_TOLERANCE`](_autosummary/peruse.event_offsets.html.md#peruse.event_offsets.DFLT_TOLERANCE)   | How far (in samples) a found offset may be from a true one and still count (about one hop).   |
|-------------------------------------------------------------------|-----------------------------------------------------------------------------------------------|
| [`DFLT_THRESHOLD`](_autosummary/peruse.event_offsets.html.md#peruse.event_offsets.DFLT_THRESHOLD)   | Normalised cross-correlation a position must reach to be called an event.                     |
| [`OffsetDetector`](_autosummary/peruse.event_offsets.html.md#peruse.event_offsets.OffsetDetector)   | a chunker, `MotifDetector`, ...                                                               |

### Functions

| [`match_offsets`](_autosummary/peruse.event_offsets.html.md#peruse.event_offsets.match_offsets)(truth, found, \*[, tolerance])      | Score `found` offsets against `truth`, tolerating `tolerance` samples of fuzziness.                  |
|----------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------|
| [`synth_events`](_autosummary/peruse.event_offsets.html.md#peruse.event_offsets.synth_events)(n, offsets, \*[, template, ...])     | A noise floor of `n` samples with `template` added at each of `offsets`; `(waveform, offsets)`.      |
| [`xcorr_offsets`](_autosummary/peruse.event_offsets.html.md#peruse.event_offsets.xcorr_offsets)(wf, template, \*[, threshold, ...]) | Offsets where `template` occurs in `wf`: normalised cross-correlation, then non-maximum suppression. |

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


# _autosummary/peruse.single_wf_snip_analysis.html.md

# peruse.single_wf_snip_analysis

Explore waveforms using “snips” - discrete symbols representing audio patterns.

This module provides tools for analyzing audio waveforms by converting them into
sequences of discrete symbols called “snips”. This enables text-like analysis and
pattern recognition in audio signals.

## Main Classes

TaggedWaveformAnalysis
: Core class for unsupervised or supervised waveform analysis using clustering.

TaggedWaveformAnalysisExtended
: Extended version with plotting capabilities (requires hum package).

## Key Concepts

Snips
```rst
Discrete audio patterns
```

: The waveform is divided into tiles (STFT windows), each tile is converted to a
  feature vector using dimensionality reduction (PCA/LDA), and then clustered into
  discrete snips using KMeans. This creates a symbolic representation of audio.

Tiles
```rst
Spectral windows
```

: Short-time Fourier transform (STFT) windows that capture local spectral content.

Tags
```rst
Semantic labels
```

: Optional annotations for supervised learning, mapping time segments to categories.

### Examples

Basic unsupervised analysis (the tiles are reduced with PCA):

```pycon
>>> import numpy as np
>>> from peruse import TaggedWaveformAnalysis
>>> wf = np.random.default_rng(0).standard_normal(3 * 44100)  # 3 seconds of noise
>>> twa = TaggedWaveformAnalysis(sr=44100, n_snips=5).fit(wf)
>>> snips = twa.snips_of_wf(wf)  # one snip per tile
>>> len(snips), len(twa.prob_of_snip)
(65, 5)
```

Supervised analysis with tags. The default `fv_tiles_model` is
`LDA(n_components=11)`, which needs at least 12 distinct tags; with fewer, give
an LDA with at most `n_tags - 1` components:

```pycon
>>> from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
>>> tag_segments = {'speech': [(0.0, 1.5)], 'music': [(1.5, 3.0)]}
>>> twa = TaggedWaveformAnalysis(fv_tiles_model=LDA(n_components=1), sr=44100, n_snips=5)
>>> twa = twa.fit(wf, annots_for_tag=tag_segments)
>>> sorted(map(str, twa.tag_prob_for_snip[0]))  # P(tag | snip) for snip 0
['music', 'speech']
```

### Functions

| `abs_stft`(wf[, tile_size, tile_step])                                                  |                                            |
|-----------------------------------------------------------------------------------------|--------------------------------------------|
| `annots_type`(annots)                                                                   |                                            |
| `count_to_prob`(count_of_item, item_set[, ...])                                         |                                            |
| `knn_dict_from_dist_mat`(dist_mat[, p])                                                 |                                            |
| `knn_dict_from_pts`(pts[, p])                                                           |                                            |
| `log_spectr`(wf[, sr, tile_size, tile_step])                                            |                                            |
| `normalized_cityblock_dist_mat`(pts)                                                    |                                            |
| [`running_mean`](_autosummary/peruse.single_wf_snip_analysis.html.md#peruse.single_wf_snip_analysis.running_mean)(it[, chk_size, chk_step]) | Running mean (moving average) on iterator. |
| `segment_tag_it_from_tag_segments_dict`(...)                                            |                                            |
| `segment_tag_item_type`(item)                                                           |                                            |
| `spectr`(wf[, sr, tile_size, tile_step])                                                |                                            |
| `tag_segments_dict_from_tag_segment_list`(...)                                          |                                            |

### Classes

| `ChkUnitConverter`([sr, buf_size_frm, ...])                                                        |                                                                                                     |
|----------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------|
| [`TaggedWaveformAnalysis`](_autosummary/peruse.single_wf_snip_analysis.html.md#peruse.single_wf_snip_analysis.TaggedWaveformAnalysis)([fv_tiles_model, sr, ...]) | Analyze waveforms by converting them to discrete "snips" using unsupervised or supervised learning. |
| [`TaggedWaveformAnalysisExtended`](_autosummary/peruse.single_wf_snip_analysis.html.md#peruse.single_wf_snip_analysis.TaggedWaveformAnalysisExtended)([...])             | Extended version of TaggedWaveformAnalysis with plotting capabilities.                              |

### *class* peruse.single_wf_snip_analysis.TaggedWaveformAnalysis(fv_tiles_model=LinearDiscriminantAnalysis(n_components=11), sr=44100, tile_size_frm=2048, chk_size_frm=43008, n_snips=None, prior_count=1, knn_dict_perc=15, tile_step_frm=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Analyze waveforms by converting them to discrete “snips” using unsupervised or supervised learning.

This class implements a pipeline for audio analysis that:

1. Converts audio waveforms to spectrograms (tiles)
2. Reduces dimensionality using PCA or LDA
3. Clusters the feature vectors into discrete “snips” using KMeans
4. Provides probability distributions over snips and tags

Snips are discrete symbols representing audio patterns, enabling text-like analysis
of audio signals. This approach supports both unsupervised exploration and supervised
classification when tags are provided.

* **Parameters:**
  * **fv_tiles_model** (*sklearn estimator* *,* *default=LDA* *(**n_components=11* *)*) – Model for dimensionality reduction, used when fitting with tags; must have
    fit() and transform() methods. An LDA needs more distinct tags than
    components (the default needs at least 12). Fitting without tags replaces it
    with `PCA(n_components=11)`. Note that the default is one shared instance
    (a mutable default argument): pass your own when several analyses are
    fitted with tags in the same process.
  * **sr** ([*int*](https://docs.python.org/3/builtins/functions.html#int) *,* *default=44100*) – Sample rate in Hz.
  * **tile_size_frm** ([*int*](https://docs.python.org/3/builtins/functions.html#int) *,* *default=2048*) – Size of each STFT window in frames.
  * **chk_size_frm** ([*int*](https://docs.python.org/3/builtins/functions.html#int) *,* *default=DFLT_TILE_SIZE \* 21*) – Chunk size in frames for processing.
  * **n_snips** ([*int*](https://docs.python.org/3/builtins/functions.html#int) *or* *None* *,* *default=None*) – Number of snip clusters. If None, round(sqrt(n_tiles)), clipped to
    [2, MAX_N_SNIPS].
  * **prior_count** ([*int*](https://docs.python.org/3/builtins/functions.html#int) *,* *default=1*) – Laplace smoothing parameter for probability calculations.
  * **knn_dict_perc** ([*int*](https://docs.python.org/3/builtins/functions.html#int) *,* *default=15*) – Percentile for k-nearest neighbors calculation.
  * **tile_step_frm** ([*int*](https://docs.python.org/3/builtins/functions.html#int) *or* *None* *,* *default=None*) – Step size between tiles in frames. If None, equals tile_size_frm (no overlap).

#### fvs_to_snips

Fitted clustering model mapping feature vectors to snips.

* **Type:**
  KMeans

#### snips

Snips extracted from the fitted waveform.

* **Type:**
  ndarray

#### prob_of_snip

Probability distribution over snips.

* **Type:**
  [*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### tag_count_for_snip

Count of tags for each snip (supervised mode only).

* **Type:**
  [*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### classes_

List of tag names (supervised mode only).

* **Type:**
  [*list*](https://docs.python.org/3/builtins/stdtypes.html#list)

### Examples

See the module docstring for runnable unsupervised and supervised examples.

#### fit(wf, annots_for_tag=None, n_snips=None)

Fit the model on a waveform, with optional tag annotations for supervised learning.

* **Parameters:**
  * **wf** (*ndarray*) – Input waveform signal (1D array of audio samples).
  * **annots_for_tag** ([*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict) *,* *optional*) – Dictionary mapping tags to time segments, format: {‘tag’: [(bt, tt), …]}.
    Time segments are (begin_time, end_time) tuples in seconds.
    If None, performs unsupervised learning using PCA.
  * **n_snips** ([*int*](https://docs.python.org/3/builtins/functions.html#int) *,* *optional*) – Number of snip clusters. Overrides the value set in \_\_init_\_.
* **Returns:**
  * **self** (*TaggedWaveformAnalysis*) – Fitted estimator.
  * *See the module docstring for examples.*

#### get_wf_for_bt_tt(wf, bt, tt)

Get waveform between bt and tt (both expressed in seconds)

* **Parameters:**
  * **wf**
  * **bt**
  * **tt**
* **Returns:**

#### snips_of_wf(wf)

Convert a waveform to a sequence of snips.

* **Parameters:**
  **wf** (*ndarray*) – Input waveform signal (1D array of audio samples).
* **Returns:**
  * **snips** (*ndarray*) – Array of snip indices, one for each tile in the waveform.
  * *See the module docstring for examples.*

### *class* peruse.single_wf_snip_analysis.TaggedWaveformAnalysisExtended(fv_tiles_model=LinearDiscriminantAnalysis(n_components=11), sr=44100, tile_size_frm=2048, chk_size_frm=43008, n_snips=None, prior_count=1, knn_dict_perc=15, tile_step_frm=None)

Bases: [`TaggedWaveformAnalysis`](_autosummary/peruse.single_wf_snip_analysis.html.md#peruse.single_wf_snip_analysis.TaggedWaveformAnalysis)

Extended version of TaggedWaveformAnalysis with plotting capabilities.

This class extends TaggedWaveformAnalysis by adding visualization methods
for waveforms, tiles, and tag probabilities. Requires matplotlib and hum packages.

All methods and attributes from TaggedWaveformAnalysis are available.
Additional methods provide plotting functionality for exploring audio patterns.

#### plot_wf(x)

Plot a waveform.

#### plot_tiles(x, figsize=(16, 5), ax=None)

Plot tiles (e.g., snip probabilities) over time.

#### plot_tag_probs_for_snips(snips, tag=None, smooth=None)

Plot tag probabilities for a sequence of snips.

### Examples

```pycon
>>> from peruse import TaggedWaveformAnalysisExtended
>>> twa = TaggedWaveformAnalysisExtended(sr=44100).fit(wf)
>>> twa.plot_wf(wf)  # Visualize waveform
>>> snips = twa.snips_of_wf(wf)
>>> twa.plot_tiles(1 / np.array([twa.prob_of_snip[s] for s in snips]))
```

### peruse.single_wf_snip_analysis.running_mean(it, chk_size=2, chk_step=1)

Running mean (moving average) on iterator.

#### NOTE
When input it is list-like, ut.stats.smooth.sliders version of running_mean is 4 times more efficient with
big (but not too big, because happens in RAM) inputs.

* **Parameters:**
  * **it** – iterable
  * **chk_size** – width of the window to take means from
* **Returns:**

```pycon
>>> list(running_mean([1, 3, 5, 7, 9], 2))
[2.0, 4.0, 6.0, 8.0]
>>> list(running_mean([1, 3, 5, 7, 9], 2, chk_step=2))
[2.0, 6.0]
>>> list(running_mean([1, 3, 5, 7, 9], 2, chk_step=3))
[2.0, 8.0]
>>> list(running_mean([1, 3, 5, 7, 9], 3))
[3.0, 5.0, 7.0]
>>> list(running_mean([1, -1, 1, -1], 2))
[0.0, 0.0, 0.0]
>>> list(running_mean([-1, -2, -3, -4], 3))
[-2.0, -3.0]
```


# _autosummary/peruse.slang_lite_py2http_ws.html.md

# peruse.slang_lite_py2http_ws

Webservice for single_wf_snip_analysis (Explore a single waveform with slang)

### Functions

| `array_input_mapper`(\*\*input_kwargs)                       |                                                       |
|--------------------------------------------------------------|-------------------------------------------------------|
| `array_or_str`(x)                                            |                                                       |
| `ensure_array`(x)                                            |                                                       |
| `input_mapper`(\*\*input_kwargs)                             |                                                       |
| `to_jdict`(obj)                                              |                                                       |
| `type_of_wf`(wf)                                             |                                                       |
| [`wf_from`](_autosummary/peruse.slang_lite_py2http_ws.html.md#peruse.slang_lite_py2http_ws.wf_from)(wf) | Getting a waveform (int16 array) from various sources |

### Classes

| [`NpEncoder`](_autosummary/peruse.slang_lite_py2http_ws.html.md#peruse.slang_lite_py2http_ws.NpEncoder)(\*[, skipkeys, ensure_ascii, ...])   |    |
|-------------------------------------------------------------------------------------------------|----|
| [`TaggedWaveformAnalysisForWS`](_autosummary/peruse.slang_lite_py2http_ws.html.md#peruse.slang_lite_py2http_ws.TaggedWaveformAnalysisForWS)([...])             |    |

### *class* peruse.slang_lite_py2http_ws.NpEncoder(`*`, skipkeys=False, ensure_ascii=True, check_circular=True, allow_nan=True, sort_keys=False, indent=None, separators=None, default=None)

Bases: [`JSONEncoder`](https://docs.python.org/3/library/json.html#json.JSONEncoder)

#### default(obj)

Implement this method in a subclass such that it returns
a serializable object for `o`, or calls the base implementation
(to raise a `TypeError`).

For example, to support arbitrary iterators, you could
implement default like this:

```default
def default(self, o):
    try:
        iterable = iter(o)
    except TypeError:
        pass
    else:
        return list(iterable)
    # Let the base class default method raise the TypeError
    return super().default(o)
```

### *class* peruse.slang_lite_py2http_ws.TaggedWaveformAnalysisForWS(fv_tiles_model=LinearDiscriminantAnalysis(n_components=11), sr=44100, tile_size_frm=2048, chk_size_frm=43008, n_snips=None, prior_count=1, knn_dict_perc=15, on_fit_return_attr=('snips', 'sr', 'chk_size_frm', 'tile_size_frm', 'n_snips', 'count_of_snip', 'tag_count_for_snip', 'knn_dict'))

Bases: [`TaggedWaveformAnalysis`](_autosummary/peruse.single_wf_snip_analysis.html.md#peruse.single_wf_snip_analysis.TaggedWaveformAnalysis)

#### fit(wf, annots_for_tag=None, n_snips=None)

Fit the model on a waveform, with optional tag annotations for supervised learning.

* **Parameters:**
  * **wf** (*ndarray*) – Input waveform signal (1D array of audio samples).
  * **annots_for_tag** ([*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict) *,* *optional*) – Dictionary mapping tags to time segments, format: {‘tag’: [(bt, tt), …]}.
    Time segments are (begin_time, end_time) tuples in seconds.
    If None, performs unsupervised learning using PCA.
  * **n_snips** ([*int*](https://docs.python.org/3/builtins/functions.html#int) *,* *optional*) – Number of snip clusters. Overrides the value set in \_\_init_\_.
* **Returns:**
  * **self** (*TaggedWaveformAnalysis*) – Fitted estimator.
  * *See the module docstring for examples.*

### peruse.slang_lite_py2http_ws.wf_from(wf)

Getting a waveform (int16 array) from various sources

* **Parameters:**
  **wf** – a waveform, a bytesarray or string of int16 bytes, etc.
* **Returns:**
  a waveform


# _autosummary/peruse.slang_lite_ws.html.md

# peruse.slang_lite_ws

Webservice for single_wf_snip_analysis (Explore a single waveform with slang)

### Functions

| `array_or_str`(x)                                            |                                                       |
|--------------------------------------------------------------|-------------------------------------------------------|
| `ensure_array`(x)                                            |                                                       |
| `to_jdict`(obj)                                              |                                                       |
| `type_of_wf`(wf)                                             |                                                       |
| [`wf_from`](_autosummary/peruse.slang_lite_ws.html.md#peruse.slang_lite_ws.wf_from)(wf) | Getting a waveform (int16 array) from various sources |

### Classes

| [`NpEncoder`](_autosummary/peruse.slang_lite_ws.html.md#peruse.slang_lite_ws.NpEncoder)(\*[, skipkeys, ensure_ascii, ...])   |    |
|-------------------------------------------------------------------------------------------------|----|
| [`TaggedWaveformAnalysisForWS`](_autosummary/peruse.slang_lite_ws.html.md#peruse.slang_lite_ws.TaggedWaveformAnalysisForWS)([...])             |    |

### *class* peruse.slang_lite_ws.NpEncoder(`*`, skipkeys=False, ensure_ascii=True, check_circular=True, allow_nan=True, sort_keys=False, indent=None, separators=None, default=None)

Bases: [`JSONEncoder`](https://docs.python.org/3/library/json.html#json.JSONEncoder)

#### default(obj)

Implement this method in a subclass such that it returns
a serializable object for `o`, or calls the base implementation
(to raise a `TypeError`).

For example, to support arbitrary iterators, you could
implement default like this:

```default
def default(self, o):
    try:
        iterable = iter(o)
    except TypeError:
        pass
    else:
        return list(iterable)
    # Let the base class default method raise the TypeError
    return super().default(o)
```

### *class* peruse.slang_lite_ws.TaggedWaveformAnalysisForWS(fv_tiles_model=LinearDiscriminantAnalysis(n_components=11), sr=44100, tile_size_frm=2048, chk_size_frm=43008, n_snips=None, prior_count=1, knn_dict_perc=15, on_fit_return_attr=('snips', 'sr', 'chk_size_frm', 'tile_size_frm', 'n_snips', 'count_of_snip', 'tag_count_for_snip', 'knn_dict'))

Bases: [`TaggedWaveformAnalysis`](_autosummary/peruse.single_wf_snip_analysis.html.md#peruse.single_wf_snip_analysis.TaggedWaveformAnalysis)

#### fit(wf, annots_for_tag=None, n_snips=None)

Fit the model on a waveform, with optional tag annotations for supervised learning.

* **Parameters:**
  * **wf** (*ndarray*) – Input waveform signal (1D array of audio samples).
  * **annots_for_tag** ([*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict) *,* *optional*) – Dictionary mapping tags to time segments, format: {‘tag’: [(bt, tt), …]}.
    Time segments are (begin_time, end_time) tuples in seconds.
    If None, performs unsupervised learning using PCA.
  * **n_snips** ([*int*](https://docs.python.org/3/builtins/functions.html#int) *,* *optional*) – Number of snip clusters. Overrides the value set in \_\_init_\_.
* **Returns:**
  * **self** (*TaggedWaveformAnalysis*) – Fitted estimator.
  * *See the module docstring for examples.*

### peruse.slang_lite_ws.wf_from(wf)

Getting a waveform (int16 array) from various sources

* **Parameters:**
  **wf** – a waveform, a bytesarray or string of int16 bytes, etc.
* **Returns:**
  a waveform


# _autosummary/peruse.util.html.md

# peruse.util

Signal helpers shared by the package: spectra, padding, plotting and a few functional tools.

### Functions

| [`lazyprop`](_autosummary/peruse.util.html.md#peruse.util.lazyprop)(fn)                                | Instead of having to implement the "if hasattr blah blah" code for lazy loading, just write the function that returns the value and decorate it with lazyprop! See example below.   |
|----------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `named_partial`(name, func, \*args, \*\*kwargs)                                              |                                                                                                                                                                                     |
| [`pad_to_align`](_autosummary/peruse.util.html.md#peruse.util.pad_to_align)(\*arrays)                      | Yields arrays that are padded (on the right) with zeros so as to all be of the same length                                                                                          |
| [`pplot`](_autosummary/peruse.util.html.md#peruse.util.pplot)(\*args[, figsize])                    | The same old matplotlib plot, but with some custom defaults                                                                                                                         |
| [`stft`](_autosummary/peruse.util.html.md#peruse.util.stft)(y[, n_fft, hop_length, win_func])      |                                                                                                                                                                                     |
| [`strongest_frequency_chk_size`](_autosummary/peruse.util.html.md#peruse.util.strongest_frequency_chk_size)(wf, sr[, ...]) | Returns the chunk size that has the most energy in a fft transform.                                                                                                                 |

### peruse.util.lazyprop(fn)

Instead of having to implement the “if hasattr blah blah” code for lazy loading, just write the function that
returns the value and decorate it with lazyprop! See example below.

Taken from [https://github.com/sorin/lazyprop](https://github.com/sorin/lazyprop).

* **Parameters:**
  **fn** – The @property method (function) to implement lazy loading on
* **Returns:**
  a decorated lazy loading property

```pycon
>>> class Test(object):
...     @lazyprop
...     def a(self):
...         print('generating "a"')
...         return list(range(5))
>>> t = Test()
>>> t.__dict__
{}
>>> t.a
generating "a"
[0, 1, 2, 3, 4]
>>> t.__dict__
{'_lazy_a': [0, 1, 2, 3, 4]}
>>> t.a
[0, 1, 2, 3, 4]
>>> del t.a
>>> t.a
generating "a"
[0, 1, 2, 3, 4]
```

### peruse.util.pad_to_align(\*arrays)

Yields arrays that are padded (on the right) with zeros so as to all be of the same length

```pycon
>>> x, y, z = pad_to_align([1, 2], [1, 2, 3, 4], [1, 2, 3])
>>> x, y, z
(array([1, 2, 0, 0]), array([1, 2, 3, 4]), array([1, 2, 3, 0]))
```

### peruse.util.pplot(\*args, figsize=(22, 5), \*\*kwargs)

The same old matplotlib plot, but with some custom defaults

### peruse.util.stft(y, n_fft=2048, hop_length=None, win_func=<function hanning>)

* **Parameters:**
  * **y** – Mx0 audio
  * **n_fft** – window size
  * **hop_length** – hop size
* **Returns:**
  S - DxN stft matrix

### peruse.util.strongest_frequency_chk_size(wf, sr, wf_to_spectrum=Line(a, n=None, axis=-1, norm=None, out=None))

Returns the chunk size that has the most energy in a fft transform.
Meant to be used as an estimate of the pattern size in cases where size=step

Usage note: The function performs a fft on the whole input waveform wf.

#### NOTE
Function picks the frequency with the highest energy to determine the chunk size, but often there are
several near-maximums around it. Perhaps we’d get a more accurate estimate by some statistics over
several of the top frequencies (`np.argsort(-spectr)[:n]`)?


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-24 02:01 UTC** from commit 4d045d8 on branch master, for **peruse 0.0.13** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.13) is behind the latest release on PyPI (0.0.14): `pip install peruse` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 4d045d872b387ea67f3c354c0713fea604c98783 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/peruse         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/peruse                                                                 |
| Run          | 51487285727                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 4d045d872b387ea67f3c354c0713fea604c98783 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme sphinxawesome_theme) |
| accent        | #006d62                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.0.14, newer than the documented version (0.0.13).

## Reproduce

```bash
git clone https://github.com/i2mint/peruse && cd peruse
git checkout 4d045d872b387ea67f3c354c0713fea604c98783
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).


