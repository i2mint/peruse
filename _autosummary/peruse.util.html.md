# peruse.util

Signal helpers shared by the package: spectra, padding, plotting and a few functional tools.

### Functions

| [`lazyprop`](#peruse.util.lazyprop)(fn)                                | Instead of having to implement the "if hasattr blah blah" code for lazy loading, just write the function that returns the value and decorate it with lazyprop! See example below.   |
|----------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `named_partial`(name, func, \*args, \*\*kwargs)                                              |                                                                                                                                                                                     |
| [`pad_to_align`](#peruse.util.pad_to_align)(\*arrays)                      | Yields arrays that are padded (on the right) with zeros so as to all be of the same length                                                                                          |
| [`pplot`](#peruse.util.pplot)(\*args[, figsize])                    | The same old matplotlib plot, but with some custom defaults                                                                                                                         |
| [`stft`](#peruse.util.stft)(y[, n_fft, hop_length, win_func])      |                                                                                                                                                                                     |
| [`strongest_frequency_chk_size`](#peruse.util.strongest_frequency_chk_size)(wf, sr[, ...]) | Returns the chunk size that has the most energy in a fft transform.                                                                                                                 |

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

* **Parameters:**
  * **wf** – The waveform
  * **sr** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – The sample rate. The chunk size is a number of samples, so it doesn’t depend on it.
  * **wf_to_spectrum** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)) – Function giving the magnitudes of the `np.fft.rfft` frequencies of `wf`

```pycon
>>> wf = np.sin(2 * np.pi * np.arange(1000) / 50)  # a pattern of 50 samples
>>> strongest_frequency_chk_size(wf, sr=44100)
50
```
