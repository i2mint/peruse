"""Event-offset ground truth (#1): synthetic data, the fuzzy metric, the slow reference, and chunkers run on them."""

import numpy as np
import pytest

from peruse.event_offsets import DFLT_TOLERANCE, match_offsets, synth_events, xcorr_offsets

OFFSETS = [120, 400, 777, 1500]
N = 2000


def test_synth_events_plants_the_template_at_the_offsets_and_is_reproducible():
    wf, truth = synth_events(N, OFFSETS[::-1], noise=0.0)
    assert truth == OFFSETS
    template = wf[120:144]
    assert np.allclose(wf[400:424], template) and abs(template).max() > 0
    assert np.count_nonzero(wf) < 4 * 24 + 1
    a, _ = synth_events(N, OFFSETS, noise=0.2, seed=3)
    b, _ = synth_events(N, OFFSETS, noise=0.2, seed=3)
    c, _ = synth_events(N, OFFSETS, noise=0.2, seed=4)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


@pytest.mark.parametrize("offsets,match", [([10, 20], "overlaps"), ([1990], "runs past"), ([-1], "runs past")])
def test_ambiguous_truth_is_refused(offsets, match):
    with pytest.raises(ValueError, match=match):
        synth_events(N, offsets)


def test_the_metric_tolerates_fuzziness_and_uses_each_offset_once():
    exact = match_offsets(OFFSETS, OFFSETS, tolerance=0)
    assert (exact["tp"], exact["f1"], exact["mean_abs_error"]) == (4, 1.0, 0.0)
    fuzzy = match_offsets(OFFSETS, [o + 2 for o in OFFSETS], tolerance=2)
    assert fuzzy["f1"] == 1.0 and fuzzy["mean_abs_error"] == 2.0
    assert match_offsets(OFFSETS, [o + 3 for o in OFFSETS], tolerance=2)["tp"] == 0  # too far
    twice = match_offsets([100], [99, 101], tolerance=2)  # one truth cannot be matched twice
    assert (twice["tp"], twice["fp"]) == (1, 1)


def test_the_metric_edge_cases():
    assert match_offsets([], [])["f1"] == 1.0
    assert match_offsets([], [5])["precision"] == 0.0
    assert match_offsets([5], [])["recall"] == 0.0
    assert np.isnan(match_offsets([5], [])["mean_abs_error"])


def test_the_reference_finds_every_event_in_noise():
    wf, truth = synth_events(N, OFFSETS, noise=0.3, seed=1)
    score = match_offsets(truth, xcorr_offsets(wf, synth_events(24, [0], noise=0)[0]), tolerance=0)
    assert score["f1"] == 1.0


def test_the_reference_is_amplitude_blind_and_finds_nothing_in_pure_noise():
    wf, truth = synth_events(N, OFFSETS, noise=0.05, seed=2)
    template = synth_events(24, [0], noise=0)[0]
    assert xcorr_offsets(10 * wf + 5, template) == xcorr_offsets(wf, template)  # scale and offset invariant
    assert xcorr_offsets(np.random.default_rng(0).normal(size=N), template) == []
    assert xcorr_offsets([1.0], template) == [] and xcorr_offsets(wf, []) == []


def _fixed_step_chunker_offsets(step):
    """The simplest chunker: an offset at the start of every chunk. What it can promise is only ``step / 2``."""
    from peruse.scrap.correlation_detection import mk_chunker

    def detect(wf):
        chunker = mk_chunker(step)
        return [i * step for i, _ in enumerate(chunker(list(wf)))]
    return detect


def test_a_fixed_step_chunker_is_within_half_a_step_of_every_event_but_cannot_isolate_them():
    wf, truth = synth_events(N, OFFSETS, noise=0.1, seed=5)
    step = 50
    found = _fixed_step_chunker_offsets(step)(wf)
    nearest = [min(abs(f - t) for f in found) for t in truth]
    assert max(nearest) <= step // 2  # an offset within half a step of each event...
    assert match_offsets(truth, found, tolerance=DFLT_TOLERANCE)["precision"] < 0.2  # ...among many that are no event


def test_motif_detector_agrees_with_the_cross_correlation_reference_and_is_not_mirrored():
    from peruse.scrap.correlation_detection import MotifDetector

    template = synth_events(24, [0], noise=0)[0]
    wf, truth = synth_events(N, OFFSETS, noise=0.1, seed=6)
    detector = MotifDetector(template, height=0.5 * float(template @ template) / len(template))
    found = [int(i) for i in detector(wf)]
    reference = xcorr_offsets(wf, template)
    assert match_offsets(truth, reference, tolerance=0)["f1"] == 1.0
    score = match_offsets(truth, found, tolerance=DFLT_TOLERANCE)
    assert score["recall"] == 1.0 and score["f1"] >= 0.8  # the fast detector finds them, with the reference as the bar
