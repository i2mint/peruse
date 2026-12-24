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
| [`wf_from`](#peruse.slang_lite_py2http_ws.wf_from)(wf) | Getting a waveform (int16 array) from various sources |

### Classes

| [`NpEncoder`](#peruse.slang_lite_py2http_ws.NpEncoder)(\*[, skipkeys, ensure_ascii, ...])   |    |
|-------------------------------------------------------------------------------------------------|----|
| [`TaggedWaveformAnalysisForWS`](#peruse.slang_lite_py2http_ws.TaggedWaveformAnalysisForWS)([...])             |    |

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

Bases: [`TaggedWaveformAnalysis`](peruse.single_wf_snip_analysis.html.md#peruse.single_wf_snip_analysis.TaggedWaveformAnalysis)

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
