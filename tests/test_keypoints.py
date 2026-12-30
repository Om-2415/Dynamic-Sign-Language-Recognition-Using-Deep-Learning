"""Tests for the pose-keypoint features. Run:  python tests/test_keypoints.py   (or pytest)"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slr import keypoints as K  # noqa: E402


def fake_pose(lsh=(0.6, 0.5), rsh=(0.4, 0.5), lwr=(0.7, 0.8), rwr=(0.3, 0.8)):
    """33 MediaPipe-style pose landmarks for an un-mirrored camera: the signer's left side
    appears on the image right (larger x)."""
    p = np.zeros((33, 4), np.float32)
    p[:, 3] = 1.0
    p[:, :2] = 0.5
    p[11, :2], p[12, :2], p[15, :2], p[16, :2] = lsh, rsh, lwr, rwr
    return p


def fake_hand(wrist, size=0.05):
    h = np.zeros((21, 3), np.float32)
    h[:, :2] = wrist
    h[1:, 1] -= np.linspace(0.2, 1, 20) * size      # fingers point up
    h[9, :2] = (wrist[0], wrist[1] - size)          # middle knuckle one palm length above
    return h


def test_hands_follow_pose_wrists_not_list_order():
    pose = fake_pose()
    right, left = fake_hand((0.31, 0.79)), fake_hand((0.69, 0.81))
    for order in ([right, left], [left, right]):
        f = K.assemble_frame(pose, order, aspect=1.0)
        assert np.allclose(f[K.LH, :2], (0.69, 0.81), atol=1e-5)
        assert np.allclose(f[K.RH, :2], (0.31, 0.79), atol=1e-5)
        assert f[K.LH:, 2].all()


def test_single_hand_and_no_pose_fallbacks():
    f = K.assemble_frame(fake_pose(), [fake_hand((0.32, 0.8))], 1.0)
    assert f[K.RH, 2] == 1 and f[K.LH, 2] == 0
    g = K.assemble_frame(None, [fake_hand((0.2, 0.5))], 1.0)       # image-left -> signer's right
    assert g[K.RH, 2] == 1 and g[K.LH, 2] == 0 and g[:K.N_POSE, 2].sum() == 0
    h = K.assemble_frame(None, [fake_hand((0.7, 0.5)), fake_hand((0.2, 0.5))], 1.0)
    assert np.isclose(h[K.RH, 0], 0.2) and np.isclose(h[K.LH, 0], 0.7)


def test_aspect_and_visibility():
    pose = fake_pose()
    pose[0, 3] = 0.1                                 # nose not visible
    f = K.assemble_frame(pose, [], aspect=16 / 9)
    assert f[0, 2] == 0
    assert np.isclose(f[K.P_LSH, 0], 0.6 * 16 / 9)


def clip(T=30, move=True):
    frames = []
    for t in range(T):
        dx = 0.2 * t / T if move else 0.0
        frames.append(K.assemble_frame(fake_pose(), [fake_hand((0.3 + dx, 0.8)), fake_hand((0.7, 0.8))], 1.0))
    return np.stack(frames)


def test_normalisation_is_position_and_scale_invariant():
    a = clip()
    b = a.copy()
    b[..., :2] = b[..., :2] * 0.5 + 0.2               # same signer, further away and shifted
    xa, _ = K.normalise_clip(a)
    xb, _ = K.normalise_clip(b)
    assert np.allclose(xa, xb, atol=1e-4)
    assert np.isclose(np.linalg.norm(xa[0, K.P_LSH] - xa[0, K.P_RSH]), 1.0, atol=1e-4)


def test_missing_hand_frames_are_interpolated():
    c = clip()
    c[10:15, K.RH:K.RH + K.N_HAND] = 0
    xy, hp = K.normalise_clip(c)
    assert not hp[12, 1] and hp[9, 1] and hp[15, 1]
    w = xy[:, K.RH, 0]
    assert w[9] < w[12] < w[15]                        # filled in between, not dropped to 0


def test_mirror_swaps_sides_and_is_involutive():
    xy, hp = K.normalise_clip(clip())
    hp[:, 0] = False
    m, mhp = K.mirror(xy, hp)
    assert np.allclose(m[:, K.P_LSH, 0], -xy[:, K.P_RSH, 0])
    assert np.allclose(m[:, K.LH], xy[:, K.RH] * [-1, 1])
    assert (mhp[:, 1] == hp[:, 0]).all()
    back, bhp = K.mirror(m, mhp)
    assert np.allclose(back, xy) and (bhp == hp).all()


def test_features_shape_determinism_and_motion():
    c = clip()
    f = K.features(c, seq_len=32)
    assert f.shape == (32, K.FEAT_DIM) and f.dtype == np.float32 and np.isfinite(f).all()
    assert np.allclose(f, K.features(c, seq_len=32))              # eval mode is deterministic
    vel = f[:, -K.N_POINTS * 2:]
    still = K.features(clip(move=False), seq_len=32)[:, -K.N_POINTS * 2:]
    assert np.abs(vel).sum() > 10 * np.abs(still).sum()           # moving hand shows up in velocity
    rng = np.random.default_rng(0)
    t = K.features(c, seq_len=32, train=True, rng=rng, do_mirror=True)
    assert t.shape == (32, K.FEAT_DIM) and np.isfinite(t).all()


def test_empty_detections_do_not_crash():
    empty = np.zeros((20, K.N_POINTS, 3), np.float32)
    f = K.features(empty, seq_len=16, train=True, rng=np.random.default_rng(1), do_mirror=True)
    assert f.shape == (16, K.FEAT_DIM) and np.isfinite(f).all()
    one = K.features(empty[:1], seq_len=16)
    assert one.shape == (16, K.FEAT_DIM)
    s = K.detection_summary(clip())
    assert s["any_hand_frames"] == 1.0 and s["pose_frames"] == 1.0


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
