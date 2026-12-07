"""Concurrency tests verifying PyO3 batch kernels release the GIL."""

from __future__ import annotations

import threading

import numpy as np

import minimage


def test_batch_kernels_thread_safe_without_gil():
    cell = minimage.Cell.ortho(10.0, 10.0, 10.0)
    rng = np.random.default_rng(42)
    pts = rng.uniform(-25.0, 25.0, size=(20000, 3))
    qs = rng.uniform(-25.0, 25.0, size=(20000, 3))
    p = np.array([1.0, 2.0, 3.0])

    ref_many = np.asarray(cell.dist2_many(p, pts))
    ref_pairs = np.asarray(cell.dist2_pairs(pts, qs))
    ref_wrap = np.asarray(cell.wrap_many(pts))
    ref_euc = np.asarray(cell.dist2_euclidean_pairs(pts, qs))

    errors: list[BaseException] = []
    many_out: list[np.ndarray | None] = [None] * 4
    pairs_out: list[np.ndarray | None] = [None] * 4
    wrap_out: list[np.ndarray | None] = [None] * 4
    euc_out: list[np.ndarray | None] = [None] * 4

    def worker(idx: int) -> None:
        try:
            many_out[idx] = np.asarray(cell.dist2_many(p, pts))
            pairs_out[idx] = np.asarray(cell.dist2_pairs(pts, qs))
            wrap_out[idx] = np.asarray(cell.wrap_many(pts))
            euc_out[idx] = np.asarray(cell.dist2_euclidean_pairs(pts, qs))
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    for arr in many_out:
        assert arr is not None
        np.testing.assert_allclose(arr, ref_many, rtol=0.0, atol=0.0)
    for arr in pairs_out:
        assert arr is not None
        np.testing.assert_allclose(arr, ref_pairs, rtol=0.0, atol=0.0)
    for arr in wrap_out:
        assert arr is not None
        np.testing.assert_allclose(arr, ref_wrap, rtol=0.0, atol=0.0)
    for arr in euc_out:
        assert arr is not None
        np.testing.assert_allclose(arr, ref_euc, rtol=0.0, atol=0.0)


def test_periodic_space_wrap_batches_thread_safe_without_gil():
    space = minimage.PeriodicSpace([10.0, None, 2.0 * np.pi])
    rng = np.random.default_rng(7)
    pts = rng.uniform(-30.0, 30.0, size=(5000, 3))
    diffs = rng.uniform(-30.0, 30.0, size=(5000, 3))

    ref_pts = np.asarray(space.wrap_points(pts))
    ref_diffs = np.asarray(space.wrap_differences(diffs))

    errors: list[BaseException] = []
    pts_out: list[np.ndarray | None] = [None] * 4
    diffs_out: list[np.ndarray | None] = [None] * 4

    def worker(idx: int) -> None:
        try:
            pts_out[idx] = np.asarray(space.wrap_points(pts))
            diffs_out[idx] = np.asarray(space.wrap_differences(diffs))
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    for arr in pts_out:
        assert arr is not None
        np.testing.assert_allclose(arr, ref_pts, rtol=0.0, atol=0.0)
    for arr in diffs_out:
        assert arr is not None
        np.testing.assert_allclose(arr, ref_diffs, rtol=0.0, atol=0.0)
