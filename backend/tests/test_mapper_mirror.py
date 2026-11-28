import numpy as np
from mediapipe.tasks.python.vision import PoseLandmark

from mapper.landmarks import LR_PAIRS, N, NAMES, SWAP_PERM
from mapper.mirror import mirror


def _pose():
    """Synthetic standing pose (MediaPipe world coords: y down), every joint distinct."""
    rng = np.random.default_rng(0)
    w = rng.normal(0, 0.3, (N, 3))
    v = np.linspace(0.5, 0.99, N)
    return w, v


def test_names_match_mediapipe():
    assert NAMES == [p.name.lower() for p in sorted(PoseLandmark, key=lambda p: p.value)]


def test_swap_table_pairs_every_left_with_its_right():
    lefts = [i for i, n in enumerate(NAMES) if "left" in n]
    rights = [i for i, n in enumerate(NAMES) if "right" in n]
    assert len(LR_PAIRS) == len(lefts) == len(rights) == 16
    for l, r in LR_PAIRS:
        assert "left" in NAMES[l] and "right" in NAMES[r]
        assert NAMES[l].replace("left", "right") == NAMES[r]
    assert sorted(i for p in LR_PAIRS for i in p) == sorted(lefts + rights)
    assert SWAP_PERM[0] == 0  # nose stays
    assert sorted(SWAP_PERM) == list(range(N))
    assert [SWAP_PERM[SWAP_PERM[i]] for i in range(N)] == list(range(N))


def test_raised_left_wrist_becomes_raised_right_wrist():
    L_WRIST, R_WRIST = NAMES.index("left_wrist"), NAMES.index("right_wrist")
    w = np.zeros((N, 3))
    v = np.full(N, 0.9)
    w[L_WRIST] = [0.3, -0.7, 0.0]  # raised (y up is negative) on +x
    w[R_WRIST] = [-0.2, 0.1, 0.0]  # hanging down
    v[L_WRIST] = 0.97
    mw, mv = mirror(w, v)
    assert np.allclose(mw[R_WRIST], [-0.3, -0.7, 0.0])
    assert np.allclose(mw[L_WRIST], [0.2, 0.1, 0.0])
    assert mv[R_WRIST] == 0.97
    assert mw[R_WRIST][1] < mw[L_WRIST][1]  # right wrist is now the raised one


def test_mirror_every_pair_and_batch_and_involution():
    w, v = _pose()
    mw, mv = mirror(w, v)
    for l, r in LR_PAIRS:
        assert np.allclose(mw[l], w[r] * [-1, 1, 1])
        assert np.allclose(mw[r], w[l] * [-1, 1, 1])
        assert mv[l] == v[r] and mv[r] == v[l]
    assert np.allclose(mw[0], w[0] * [-1, 1, 1])
    # works on a (T, 33, 3) track, does not modify input, mirroring twice is identity
    track = np.stack([w, w * 2])
    mt, mvt = mirror(track, np.stack([v, v]))
    assert np.allclose(mt[1], mirror(w * 2, v)[0])
    back, vb = mirror(mw, mv)
    assert np.allclose(back, w) and np.allclose(vb, v)
    assert np.allclose(w, _pose()[0])
