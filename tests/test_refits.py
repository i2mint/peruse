"""Tests of fitting more than once, of the models' independence, and of the smaller functions."""

from collections import Counter

import numpy as np
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

from peruse.doc_simil import DocSimilScorer, SnipDocSimilScorer, SnipSeqStore
from peruse.single_wf_snip_analysis import (
    TaggedWaveformAnalysis,
    normalized_cityblock_dist_mat,
)
from peruse.util import strongest_frequency_chk_size

SR = 44100
TILE = 512


def _noise(n_tiles, seed=0):
    return np.random.RandomState(seed).randn(n_tiles * TILE)


def _tones(n_tiles, freqs=(500, 3000, 9000), seed=0):
    """Noise-tinged tones, one after the other"""
    t = np.arange(n_tiles * TILE) / SR
    tones = np.concatenate([np.sin(2 * np.pi * f * t) for f in freqs])
    return tones + 0.01 * np.random.RandomState(seed).randn(len(tones))


def _analysis(**kwargs):
    return TaggedWaveformAnalysis(sr=SR, tile_size_frm=TILE, **kwargs)


def _tags(n_seconds, n_tags=3):
    step = n_seconds / n_tags
    return {str(i): [(i * step, (i + 1) * step)] for i in range(n_tags)}


# --- fit_from_tag_wf_iter ---------------------------------------------------------------


def test_fit_from_tag_wf_iter_gives_the_snips_of_the_sounds():
    tag_wfs = [(str(f), _tones(8, [f], seed=f)) for f in (500, 3000, 9000)]
    twa = _analysis(fv_tiles_model=LDA(n_components=2), n_snips=3)
    twa.fit_from_tag_wf_iter(tag_wfs)
    expected = np.concatenate([twa.snips_of_wf(wf) for _, wf in tag_wfs])
    np.testing.assert_array_equal(twa.snips, expected)
    assert len(twa.snips) == 3 * 8


# --- fitting again ----------------------------------------------------------------------


def test_a_second_fit_forgets_the_first():
    twa = _analysis(fv_tiles_model=LDA(n_components=2), n_snips=4)
    wf = _tones(8)
    twa.fit(wf, _tags(len(wf) / SR))
    first = twa.count_of_snip, twa.count_of_tag, twa.prob_of_snip, twa.tag_prob_for_snip
    assert all(first)

    wf = _tones(20, seed=1)
    twa.fit(wf, {"x" + k: v for k, v in _tags(len(wf) / SR).items()})
    assert twa.count_of_snip == dict(Counter(twa.snips))
    assert sum(twa.count_of_snip.values()) == 60
    assert set(twa.count_of_tag) == {"x0", "x1", "x2"}
    assert set(twa.prob_of_snip) == set(twa.count_of_snip)
    assert set(twa.tag_prob_for_snip[0]) == {"x0", "x1", "x2"}


def test_the_number_of_snips_is_chosen_at_each_fit():
    twa = _analysis()
    assert twa.fit(_noise(16)).n_snips == 4
    assert twa.fit(_noise(100)).n_snips == 10
    assert twa.fit(_noise(100), n_snips=5).n_snips == 5
    assert twa.fit(_noise(16)).n_snips == 5  # a given number stays


# --- one model per object ---------------------------------------------------------------


def test_analyses_do_not_share_their_model():
    assert _analysis().fv_tiles_model is not _analysis().fv_tiles_model
    assert _analysis().fv_tiles_model.n_components == 11


def test_a_fit_without_tags_keeps_the_given_model_for_later():
    model = LDA(n_components=2)
    twa = _analysis(fv_tiles_model=model, n_snips=3)
    wf = _tones(8)
    twa.fit(wf).fit(wf)
    assert twa.fv_tiles_model is not model
    twa.fit(wf, _tags(len(wf) / SR))
    assert twa.fv_tiles_model is model


def test_the_default_model_is_the_same_at_each_fit_with_tags():
    twa = _analysis(n_snips=3)
    wf = _tones(8)
    twa.fit(wf)
    # LDA(n_components=11) needs 12 tags, whether there was a fit before or not
    with pytest.raises(ValueError, match="n_components"):
        twa.fit(wf, _tags(len(wf) / SR, n_tags=3))
    twa.fit(wf, _tags(len(wf) / SR, n_tags=12))
    assert isinstance(twa.fv_tiles_model, LDA)
    assert len(twa.classes_) == 12
    twa.fit(wf)
    assert not hasattr(twa, "classes_")


def test_a_model_set_after_a_fit_without_tags_is_used():
    twa = _analysis(n_snips=3)
    wf = _tones(8)
    twa.fit(wf)
    twa.fv_tiles_model = model = LDA(n_components=2)
    twa.fit(wf, _tags(len(wf) / SR))
    assert twa.fv_tiles_model is model


@pytest.mark.parametrize("scorer_cls", [DocSimilScorer, SnipDocSimilScorer])
def test_scorers_do_not_share_their_models(scorer_cls):
    a, b = scorer_cls(), scorer_cls()
    assert a.vectorizer is not b.vectorizer
    if scorer_cls is SnipDocSimilScorer:
        assert a.snipper is not b.snipper


# --- smaller functions ------------------------------------------------------------------


@pytest.mark.parametrize("sr", [22050, 44100])
@pytest.mark.parametrize("chk_size", [3, 50, 100])
def test_strongest_frequency_chk_size_is_the_size_of_the_pattern(sr, chk_size):
    wf = 5 + np.sin(2 * np.pi * np.arange(3000) / chk_size)  # not centered
    assert strongest_frequency_chk_size(wf, sr) == chk_size


def test_snip_seq_store_is_a_consistent_mapping():
    s = SnipSeqStore([0, 1, 2, 1, 0], doc_size=3)
    assert list(s) == [0, 1, 2]
    assert len(s) == len(list(s.items())) == 3
    assert {len(doc) for doc in s.values()} == {3}
    assert 2 in s and 3 not in s
    assert (
        len(SnipSeqStore([0, 1], doc_size=3)) == 0 == len(list(SnipSeqStore([0, 1], 3)))
    )


def test_normalized_cityblock_dist_mat():
    m = normalized_cityblock_dist_mat(np.array([[0, 0], [1, 1], [0, 4]]))
    np.testing.assert_allclose(m, [[0, 0.5, 1], [0.5, 0, 1], [1, 1, 0]])
