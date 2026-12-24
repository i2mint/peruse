"""Tests of the sound input that the web services accept."""

import base64
import importlib
import io

import numpy as np
import pytest
import soundfile as sf

from peruse.slang_lite_py2http_ws import type_of_wf, wf_from

SR = 44100
TILE = 512


def _uploaded(wf, sr, **kwargs):
    b = io.BytesIO()
    sf.write(b, wf, sr, **{"format": "WAV", **kwargs})
    return base64.b64encode(b.getvalue()).decode()


def _tones(n_tiles, freqs=(500, 3000, 9000)):
    """Noise-tinged tones, one after the other"""
    t = np.arange(n_tiles * TILE) / SR
    tones = np.concatenate([np.sin(2 * np.pi * f * t) for f in freqs])
    return tones + 0.01 * np.random.RandomState(0).randn(len(tones))


INT16_WF = (_tones(4) * 10000).astype("int16")


def test_an_uploaded_int16_wav_is_read_exactly():
    wf = wf_from(_uploaded(INT16_WF, 16000))
    assert wf.dtype == "int16"
    np.testing.assert_array_equal(wf, INT16_WF)


@pytest.mark.parametrize(
    "kwargs", [dict(subtype="PCM_24"), dict(subtype="FLOAT"), dict(format="FLAC")]
)
def test_other_uploaded_formats(kwargs):
    wf = wf_from(_uploaded(INT16_WF / 2**15, SR, **kwargs))
    np.testing.assert_array_equal(wf, INT16_WF)


def test_uploaded_channels_are_averaged():
    stereo = np.stack([INT16_WF, np.zeros_like(INT16_WF)], axis=1)
    wf = wf_from(_uploaded(stereo, SR))
    assert len(wf) == len(INT16_WF)
    np.testing.assert_allclose(wf, INT16_WF / 2, atol=0.5)


def test_a_string_is_uploaded_sound_or_nothing():
    with pytest.raises(ValueError):
        type_of_wf(__file__[-20:])
    assert type_of_wf("A" * 1000) == "wav_file_bytes"


@pytest.mark.parametrize("module", ["slang_lite_ws", "slang_lite_py2http_ws"])
def test_the_service_takes_the_sample_rate_of_the_sound(module):
    cls = importlib.import_module(f"peruse.{module}").TaggedWaveformAnalysisForWS
    twa = cls(tile_size_frm=TILE, n_snips=3)
    result = twa.fit(_uploaded(INT16_WF, 16000))
    assert result["sr"] == 16000 == twa.convert_time.sr
    assert len(result["snips"]) == 12
