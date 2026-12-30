"""Pose-keypoint representation for dynamic signs (torch-free, fully unit-tested).

Per frame we keep 55 points, always in the signer's own left/right terms:
    0-12   upper body from MediaPipe Pose: nose, eyes, ears, mouth corners, shoulders, elbows, wrists
    13-33  signer's LEFT hand  (21 MediaPipe hand landmarks)
    34-54  signer's RIGHT hand (21 MediaPipe hand landmarks)
Each point is stored as (x, y, present) with x already multiplied by the image aspect ratio,
so x and y share one unit. A clip is a float32 array of shape (T, 55, 3).

features() turns a clip into a fixed (seq_len, FEAT_DIM) matrix:
    body-normalised positions (centre = mid-shoulders, unit = shoulder width)   110
    hand shape: each hand relative to its wrist, scaled by palm size              84
    hand-present flags                                                             2
    frame-to-frame velocity of the positions                                     110
"""
from __future__ import annotations

import numpy as np

from .video import sample_indices

# MediaPipe Pose landmark ids we keep, in this order
POSE_IDS = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
N_POSE, N_HAND = len(POSE_IDS), 21
LH, RH = N_POSE, N_POSE + N_HAND            # first index of each hand block
N_POINTS = N_POSE + 2 * N_HAND               # 55
# positions inside the 13 pose points
P_LSH, P_RSH, P_LWR, P_RWR = 7, 8, 11, 12
# left/right pairs among the pose points (eyes, ears, mouth corners, shoulders, elbows, wrists)
POSE_MIRROR_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)]
FEAT_DIM = N_POINTS * 2 + 2 * N_HAND * 2 + 2 + N_POINTS * 2   # 306


# --------------------------------------------------------------------------- building a frame
def assemble_frame(pose: np.ndarray | None, hands: list[np.ndarray], aspect: float,
                   vis_threshold: float = 0.5) -> np.ndarray:
    """Combine one frame's detections into the (55, 3) layout.

    pose:   (33, >=3) array of MediaPipe pose landmarks (x, y, z[, visibility]) or None.
    hands:  list of (21, >=2) arrays (x, y, ...) in normalised image coordinates.
    aspect: image width / height.

    Hands are assigned to the signer's left/right by which pose wrist they are closest to,
    which does not depend on whether the camera image is mirrored. Without a pose, the hand
    further to the image left is taken as the signer's right hand (un-mirrored camera).
    """
    out = np.zeros((N_POINTS, 3), np.float32)
    lw = rw = None
    if pose is not None:
        pose = np.asarray(pose, np.float32)
        vis = pose[:, 3] if pose.shape[1] > 3 else np.ones(len(pose), np.float32)
        for j, pid in enumerate(POSE_IDS):
            if vis[pid] >= vis_threshold:
                out[j] = (pose[pid, 0] * aspect, pose[pid, 1], 1.0)
        lw = pose[15, :2] if vis[15] >= vis_threshold * 0.5 else None
        rw = pose[16, :2] if vis[16] >= vis_threshold * 0.5 else None

    hands = [np.asarray(h, np.float32)[:, :2] for h in hands[:2]]
    slots: dict[int, np.ndarray] = {}
    if hands:
        if lw is not None or rw is not None:
            def cost(h, w):
                return np.inf if w is None else float(np.linalg.norm(h[0] - w))
            if len(hands) == 1:
                h = hands[0]
                slots[LH if cost(h, lw) < cost(h, rw) else RH] = h
            else:
                a, b = hands
                straight = cost(a, lw) + cost(b, rw)
                swapped = cost(a, rw) + cost(b, lw)
                if not np.isfinite(straight) and not np.isfinite(swapped):
                    straight = 0 if a[0, 0] > b[0, 0] else 1
                    swapped = 1 - straight
                slots.update({LH: a, RH: b} if straight <= swapped else {LH: b, RH: a})
        else:
            for h in sorted(hands, key=lambda h: h[0, 0]):          # image-left first
                slots[RH if RH not in slots and (len(hands) == 2 or h[0, 0] < 0.5) else LH] = h
    for start, h in slots.items():
        out[start:start + N_HAND, 0] = h[:, 0] * aspect
        out[start:start + N_HAND, 1] = h[:, 1]
        out[start:start + N_HAND, 2] = 1.0
    return out


# --------------------------------------------------------------------------- clip normalisation
def _interpolate_hand(xy: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Fill frames where a hand was not detected by linear interpolation in time
    (holding the first/last detection at the ends). xy: (T, 21, 2), present: (T,)."""
    t = np.arange(len(xy))
    if present.all() or not present.any():
        return xy
    out = xy.copy()
    for k in range(xy.shape[1]):
        for c in range(2):
            out[:, k, c] = np.interp(t, t[present], xy[present, k, c])
    return out


def normalise_clip(kp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(T, 55, 3) raw clip -> (xy (T, 55, 2) in shoulder units, hand_present (T, 2) observed flags)."""
    kp = np.asarray(kp, np.float32)
    xy, m = kp[..., :2].copy(), kp[..., 2] > 0
    sh = m[:, P_LSH] & m[:, P_RSH]
    if sh.any():
        centre = ((xy[sh, P_LSH] + xy[sh, P_RSH]) / 2).mean(0)
        scale = float(np.linalg.norm(xy[sh, P_LSH] - xy[sh, P_RSH], axis=-1).mean())
    elif m.any():
        centre = xy[m].mean(0)
        scale = float(xy[m].std() * 2)
    else:
        centre, scale = np.zeros(2, np.float32), 1.0
    scale = max(scale, 1e-3)
    xy = (xy - centre) / scale
    xy[~m] = 0.0
    hand_present = np.stack([m[:, LH], m[:, RH]], 1)
    for i, start in enumerate((LH, RH)):
        xy[:, start:start + N_HAND] = _interpolate_hand(xy[:, start:start + N_HAND], hand_present[:, i])
    # body points: hold the last seen position instead of jumping to 0
    for j in range(N_POSE):
        if m[:, j].any() and not m[:, j].all():
            xy[:, j] = _interpolate_hand(xy[:, j:j + 1], m[:, j])[:, 0]
    return xy.astype(np.float32), hand_present


# --------------------------------------------------------------------------- augmentation
def mirror(xy: np.ndarray, hand_present: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Left-right mirror: negate x and swap the signer's left/right points (and hands)."""
    xy = xy.copy()
    xy[..., 0] *= -1
    for a, b in POSE_MIRROR_PAIRS:
        xy[:, [a, b]] = xy[:, [b, a]]
    lh = xy[:, LH:LH + N_HAND].copy()
    xy[:, LH:LH + N_HAND] = xy[:, RH:RH + N_HAND]
    xy[:, RH:RH + N_HAND] = lh
    return xy, hand_present[:, ::-1].copy()


def augment(xy: np.ndarray, rng: np.random.Generator, max_rot_deg: float = 15, scale=(0.85, 1.15),
            shift: float = 0.15, jitter: float = 0.01) -> np.ndarray:
    """Random rotation / scale / shift of the whole clip plus small per-point jitter."""
    th = np.deg2rad(rng.uniform(-max_rot_deg, max_rot_deg))
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], np.float32)
    s = rng.uniform(*scale)
    zero = np.all(xy == 0, axis=-1, keepdims=True)
    out = (xy @ rot.T) * s + rng.uniform(-shift, shift, 2).astype(np.float32)
    out = out + rng.normal(0, jitter, out.shape).astype(np.float32)
    return np.where(zero, 0.0, out).astype(np.float32)


# --------------------------------------------------------------------------- features
def hand_shape(h: np.ndarray) -> np.ndarray:
    """(T, 21, 2) hand -> wrist-relative coordinates scaled by palm length (wrist to middle knuckle)."""
    rel = h - h[:, :1]
    palm = np.linalg.norm(h[:, 9] - h[:, 0], axis=-1)[:, None, None]
    return np.where(palm > 1e-4, rel / np.maximum(palm, 1e-4), 0.0).astype(np.float32)


def features(kp: np.ndarray, seq_len: int = 32, train: bool = False, rng: np.random.Generator | None = None,
             do_augment: bool = True, do_mirror: bool = False) -> np.ndarray:
    """Raw (T, 55, 3) clip -> (seq_len, FEAT_DIM) float32 feature matrix."""
    rng = rng or np.random.default_rng()
    xy, hp = normalise_clip(kp)
    if train and do_mirror and rng.random() < 0.5:
        xy, hp = mirror(xy, hp)
    if train and do_augment:
        xy = augment(xy, rng)
    idx = sample_indices(len(xy), seq_len, train, rng)
    xy, hp = xy[idx], hp[idx].astype(np.float32)
    pos = xy.reshape(seq_len, -1)
    shape = np.concatenate([hand_shape(xy[:, LH:LH + N_HAND]) * hp[:, :1, None],
                            hand_shape(xy[:, RH:RH + N_HAND]) * hp[:, 1:, None]], 1).reshape(seq_len, -1)
    vel = np.diff(pos, axis=0, prepend=pos[:1])
    return np.concatenate([pos, shape, hp, vel], 1).astype(np.float32)


def detection_summary(kp: np.ndarray) -> dict:
    """How often MediaPipe found the body and each hand in a clip (for the extraction report)."""
    m = np.asarray(kp)[..., 2] > 0
    return {"frames": int(len(kp)),
            "pose_frames": float(m[:, P_LSH].mean()) if len(kp) else 0.0,
            "left_hand_frames": float(m[:, LH].mean()) if len(kp) else 0.0,
            "right_hand_frames": float(m[:, RH].mean()) if len(kp) else 0.0,
            "any_hand_frames": float((m[:, LH] | m[:, RH]).mean()) if len(kp) else 0.0}
