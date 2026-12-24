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
| [`running_mean`](#peruse.single_wf_snip_analysis.running_mean)(it[, chk_size, chk_step]) | Running mean (moving average) on iterator. |
| `segment_tag_it_from_tag_segments_dict`(...)                                            |                                            |
| `segment_tag_item_type`(item)                                                           |                                            |
| `spectr`(wf[, sr, tile_size, tile_step])                                                |                                            |
| `tag_segments_dict_from_tag_segment_list`(...)                                          |                                            |

### Classes

| `ChkUnitConverter`([sr, buf_size_frm, ...])                                                        |                                                                                                     |
|----------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------|
| [`TaggedWaveformAnalysis`](#peruse.single_wf_snip_analysis.TaggedWaveformAnalysis)([fv_tiles_model, sr, ...]) | Analyze waveforms by converting them to discrete "snips" using unsupervised or supervised learning. |
| [`TaggedWaveformAnalysisExtended`](#peruse.single_wf_snip_analysis.TaggedWaveformAnalysisExtended)([...])             | Extended version of TaggedWaveformAnalysis with plotting capabilities.                              |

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

Bases: [`TaggedWaveformAnalysis`](#peruse.single_wf_snip_analysis.TaggedWaveformAnalysis)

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
