"""Exact whitespace gap boundaries for long-line partitioning."""
import numpy as np
import pytest

from ocr_recognition.long_line_context import _blank_gaps


@pytest.mark.parametrize("width", [0, 1, 2, 4, 27, 800, 2701])
def test_gap_edges_match_column_scan(width):
    rng = np.random.default_rng(width)
    for minimum in (1, 3, 7):
        for ink in (rng.integers(0, 2, width), np.zeros(width), np.ones(width)):
            runs = []
            start = None
            for x in range(width+1):
                if x < width and ink[x] == 0:
                    if start is None:
                        start = x
                elif start is not None:
                    if x - start >= minimum:
                        runs.append([start, x])
                    start = None
            assert _blank_gaps(ink, minimum) == runs
