"""Joining the tiles of a large scene by whole cycles (`predict_k_tiled`), with a stand-in for the network."""

import warnings

import numpy as np
import pytest

from pyunwrap import realistic as ri
from pyunwrap.training import realistic_advanced as ra

TILE = 64


@pytest.fixture
def unwrap(monkeypatch):
    """Runs predict_k_tiled with a network that is right up to another constant in every tile, and that returns
    arbitrary cycles on no data, as a real one does."""

    def run(psi, truth, seed=0):
        rng = np.random.default_rng(seed)
        valid = np.isfinite(psi)
        p0 = np.nan_to_num(psi)
        x = np.stack([p0 / np.pi, ri.input_coherence(p0, 5, 20, valid), truth]).astype(np.float32)

        def network(model, tiles, device, batch, tta, return_votes, tile):
            k = tiles[:, 2] + rng.integers(-9, 10, (len(tiles), 1, 1))
            for i in range(len(tiles)):
                k[i][tiles[i, 1] == 0] = rng.integers(-9, 10)
            return k, np.zeros(k.shape), np.ones(k.shape)

        monkeypatch.setattr(ra, "predict_k", network)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            k, _ = ra.predict_k_tiled(None, x[None], "cpu", tile=TILE, overlap=24)
        return np.ptp((k[0] - truth)[valid]) == 0, any(
            "do not overlap" in str(w.message) for w in caught
        )

    return run


def scene(shape=(150, 170)):
    r, c = np.mgrid[: shape[0], : shape[1]]
    return np.zeros(shape), np.round(3 * np.sin(r / 17) + c / 20), r, c


@pytest.mark.parametrize("seed", range(5))
def test_full_scene(unwrap, seed):
    psi, truth, _, _ = scene()
    assert unwrap(psi, truth, seed) == (True, False)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("size", [40, 64, 80])
def test_empty_first_corner(unwrap, seed, size):
    psi, truth, r, c = scene()
    psi[(r < size) & (c < size)] = np.nan
    assert unwrap(psi, truth, seed) == (True, False)


@pytest.mark.parametrize("seed", range(5))
def test_tilted_footprint(unwrap, seed):
    psi, truth, r, c = scene()
    psi[np.abs(0.94 * (c - 85) + 0.34 * (r - 75)) > 45] = np.nan
    assert unwrap(psi, truth, seed) == (True, False)


def test_incoherent_overlaps_still_join(unwrap):
    psi, truth, _, _ = scene()
    psi[:] = np.random.default_rng(1).uniform(-np.pi, np.pi, psi.shape)
    assert unwrap(psi, truth) == (True, False)


def test_separate_parts_give_a_warning(unwrap):
    psi, truth, _, c = scene((64, 300))
    psi[(c > 60) & (c < 240)] = np.nan
    assert unwrap(psi, truth)[1]


def test_scene_without_data(unwrap):
    x = np.zeros((3, 150, 170), np.float32)
    offsets, apart = ra.join_tiles(x[:1, :TILE, :TILE], [(0, 0)], TILE, x[0] > 0, x[0] > 0)
    assert offsets == {} and apart == 0
