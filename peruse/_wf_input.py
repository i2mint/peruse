"""What the web services accept as a waveform: a list of samples, or an uploaded (base64) sound file."""

import base64
from io import BytesIO

import numpy as np
import soundfile as sf
from numpy import ceil, ndarray

from peruse.single_wf_snip_analysis import DFLT_SR, DFLT_TILE_SIZE

MIN_BYTES_TO_BE_CONSIDERED_WAV_BYTES = 44 + 2 * int(
    DFLT_SR / DFLT_TILE_SIZE
)  # header + one tile
B64_MIN_BYTES = int(4 * ceil(MIN_BYTES_TO_BE_CONSIDERED_WAV_BYTES / 3.0))


def type_of_wf(wf):
    """The kind of waveform input ``wf`` is: "waveform", "wav_file_bytes" or "sref"."""
    if isinstance(wf, str):
        if wf.startswith("s3://"):
            return "sref"
        if len(wf) >= B64_MIN_BYTES:
            return "wav_file_bytes"
        raise ValueError("Couldn't figure out the format of that (string) wf input.")
    elif isinstance(wf, (list, tuple, ndarray)):
        return "waveform"
    else:
        raise ValueError("Couldn't figure out the format of that wf input.")


def _int16_mono(wf):
    """int16 samples of a float waveform in [-1, 1], its channels (columns) averaged."""
    samples = np.round(wf.mean(axis=1) * 2**15)
    return np.clip(samples, -(2**15), 2**15 - 1).astype("int16")


def wf_and_sr_from(wf):
    """The waveform of ``wf``, and its sample rate if ``wf`` says what it is (else None)."""
    wf_type = type_of_wf(wf)
    if wf_type == "wav_file_bytes":
        samples, sr = sf.read(BytesIO(base64.b64decode(wf)), always_2d=True)
        return _int16_mono(samples), sr
    elif wf_type == "sref":
        raise NotImplementedError("Not implemented sref wf_from yet.")
    else:
        return wf, None


def wf_from(wf):
    """
    Getting a waveform from various sources
    :param wf: a waveform, or the base64 string of a sound file's bytes
    :return: a waveform (of int16 samples if wf was a sound file; channels are averaged)
    """
    return wf_and_sr_from(wf)[0]
