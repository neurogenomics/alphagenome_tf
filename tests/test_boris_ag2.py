from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from figures.fig1.boris_vs_ctcf import score_sites_ag2 as ag2


def test_site_means_use_exact_track_and_cropped_coordinates():
    meta = pd.DataFrame({
        'name': [ag2.TRACK, ag2.TRACK, ag2.TRACK + '-other'],
        'strand': ['.', '.', '.'],
        'biosample_curie': ['other', ag2.CONDITION, ag2.CONDITION],
    })
    request = SimpleNamespace(chromosome='chr1', start=0, end=ag2.SEQ_LEN, width=ag2.SEQ_LEN)
    cropped = SimpleNamespace(chromosome='chr1', start=1000, end=1768, width=768)
    track = SimpleNamespace(metadata=meta, interval=cropped, resolution=128,
                            values=np.column_stack([np.ones(6), np.arange(6), np.zeros(6)]))
    result = ag2.site_means(track, request, [1257, 1512])
    np.testing.assert_allclose(result, [1.5 + 4 / 512, 3.5])
    with pytest.raises(ValueError, match='outside the AG2 output'):
        ag2.site_means(track, request, [1255])
    with pytest.raises(ValueError, match='exactly one'):
        ag2.site_means(SimpleNamespace(metadata=meta.iloc[[0, 2]]), request, [1257])


def test_resume_retries_only_unfinished_window(tmp_path):
    sites = pd.DataFrame({'chrom': ['chr2', 'chr1', 'chr2'], 'window_start': [0, 0, 0],
                          'center': [600, 700, 500]}, index=[8, 4, 2])
    checkpoint = tmp_path / 'scores.sqlite3'
    calls = []

    def predict(chrom, start, centers):
        calls.append(chrom)
        if calls == ['chr1', 'chr2']:
            raise KeyboardInterrupt
        return centers / 100

    with pytest.raises(KeyboardInterrupt):
        ag2.score_windows(sites, checkpoint, predict, delay=0)
    np.testing.assert_array_equal(ag2.score_windows(sites, checkpoint, predict, delay=0), [6, 7, 5])
    np.testing.assert_array_equal(ag2.score_windows(sites, checkpoint, predict, delay=0), [6, 7, 5])
    assert calls == ['chr1', 'chr2', 'chr2']
    with pytest.raises(ValueError, match='different site coordinates'):
        ag2.score_windows(sites.iloc[::-1], checkpoint, predict, delay=0)
