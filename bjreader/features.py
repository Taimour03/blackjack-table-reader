"""Stage 4: boundary and region descriptors of the rank symbol.

Groups (select with Config.feature_groups, which makes ablation easy):

  hu        7 moment invariants (rescaled, see hu_moments)
  shape     compactness, circularity, eccentricity, extent, solidity, aspect
  fourier   magnitudes of normalised Fourier descriptors of the outer boundary
  topology  number of connected components, number of holes, Euler number
  position  centroid and hole centroid inside the bounding box

The first three groups are invariant to rotation. That is a problem here
because a 9 is a 6 turned upside down, so those groups cannot separate them.
The rectified corner is always upright, so "position" deliberately keeps the
orientation information (where the mass and the hole sit in the box).
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import Config, FEATURE_GROUPS


def feature_names(cfg: Config, groups=None) -> list:
    groups = groups or cfg.feature_groups
    names = []
    for g in groups:
        if g == "hu":
            names += [f"hu{i + 1}" for i in range(7)]
        elif g == "shape":
            names += ["compactness", "circularity", "eccentricity",
                      "extent", "solidity", "aspect"]
        elif g == "fourier":
            n = cfg.fd_count
            names += [f"fd+{u}" for u in range(2, n + 1)]
            names += [f"fd-{u}" for u in range(1, n + 1)]
        elif g == "topology":
            names += ["n_components", "n_holes", "euler"]
        elif g == "position":
            names += ["cx", "cy", "hole_cx", "hole_cy"]
        else:
            raise ValueError(f"unknown feature group {g!r}; choose from {FEATURE_GROUPS}")
    return names


def normalise_mask(mask: np.ndarray, cfg: Config) -> np.ndarray:
    """Resize to a fixed height so pixel-count effects are the same for every
    sample, and add a 1 pixel border so contours never touch the edge."""
    h, w = mask.shape[:2]
    s = cfg.mask_norm_h / h
    nw = max(2, round(w * s))
    m = cv2.resize(mask, (nw, cfg.mask_norm_h), interpolation=cv2.INTER_LINEAR)
    m = ((m > 127) * 255).astype(np.uint8)
    return cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)


def _contours(m: np.ndarray):
    """Outer boundaries and hole boundaries, ignoring specks."""
    contours, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    outers, holes = [], []
    if hier is None:
        return outers, holes
    min_area = 0.004 * m.shape[0] * m.shape[1]
    for c, hinfo in zip(contours, hier[0]):
        if cv2.contourArea(c) < min_area:
            continue
        (holes if hinfo[3] != -1 else outers).append(c)
    return outers, holes


# Degree of each Hu invariant as a polynomial in the normalised central moments.
_HU_DEGREE = np.array([1, 2, 2, 2, 4, 3, 4], dtype=np.float64)


def hu_moments(m: np.ndarray, scaling: str = "root") -> np.ndarray:
    """The seven moment invariants, rescaled to a usable numeric range.

    The raw values span about ten orders of magnitude. Two ways to compress
    them:

      "log"   sgn(h) log10|h|, the form used in the textbook tables. It jumps
              from about +11 to -11 whenever a near-zero invariant (usually
              the 5th or 7th) changes sign between two samples of the same
              symbol, which badly distorts class means and covariances.
      "root"  sgn(h) |h|^(1/d), d being the polynomial degree of the invariant.
              Same information, similar scale for all seven, and continuous
              through zero. This is the default.
    """
    hu = cv2.HuMoments(cv2.moments(m, binaryImage=True)).ravel()
    if scaling == "log":
        return -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    if scaling == "root":
        return np.sign(hu) * np.abs(hu) ** (1.0 / _HU_DEGREE)
    raise ValueError(f"unknown hu_scaling {scaling!r}")


def shape_descriptors(m: np.ndarray, outers, holes) -> np.ndarray:
    area = float(cv2.countNonZero(m))
    perimeter = sum(cv2.arcLength(c, True) for c in outers + holes)
    compactness = perimeter ** 2 / area if area > 0 else 0.0
    circularity = 4 * np.pi * area / perimeter ** 2 if perimeter > 0 else 0.0

    ys, xs = np.nonzero(m)
    cov = np.cov(np.vstack([xs, ys]).astype(np.float64))
    lam = np.sort(np.linalg.eigvalsh(cov))          # lam[0] <= lam[1]
    eccentricity = float(np.sqrt(max(0.0, 1.0 - (lam[0] / lam[1]) ** 2))) if lam[1] > 0 else 0.0

    x, y, w, h = cv2.boundingRect(np.column_stack([xs, ys]).astype(np.int32))
    extent = area / float(w * h)
    hull = cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32))
    hull_area = cv2.contourArea(hull)
    solidity = min(1.0, area / hull_area) if hull_area > 0 else 0.0
    aspect = w / float(h)
    return np.array([compactness, circularity, eccentricity, extent, solidity, aspect])


def resample_boundary(contour: np.ndarray, k: int) -> np.ndarray:
    """k points equally spaced by arc length along a closed boundary."""
    pts = contour.reshape(-1, 2).astype(np.float64)
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    target = np.linspace(0.0, s[-1], k, endpoint=False)
    return np.column_stack([np.interp(target, s, closed[:, 0]),
                            np.interp(target, s, closed[:, 1])])


def fourier_descriptors(outers, cfg: Config) -> np.ndarray:
    """Fourier descriptors of the largest outer boundary.

    s(k) = x(k) + j y(k), S(u) = DFT{s(k)}. Then:
      translation  only changes S(0), which is dropped
      scale        multiplies every S(u), removed by dividing by |S(1)|
      rotation and starting point only change phase, removed by taking |S(u)|
    """
    n = cfg.fd_count
    out = np.zeros(2 * n - 1)
    if not outers:
        return out
    c = max(outers, key=cv2.contourArea)
    if len(c) < 8:
        return out
    b = resample_boundary(c, cfg.fd_points)
    s = np.fft.fft(b[:, 0] + 1j * b[:, 1])
    if abs(s[1]) < abs(s[-1]):          # traversal direction: make u = +1 dominant
        s = np.fft.fft(b[::-1, 0] + 1j * b[::-1, 1])
    ref = abs(s[1])
    if ref < 1e-9:
        return out
    pos = np.abs(s[2:n + 1]) / ref
    neg = np.abs(s[-1:-n - 1:-1]) / ref
    return np.concatenate([pos, neg])


def topology(outers, holes) -> np.ndarray:
    c, h = len(outers), len(holes)
    return np.array([c, h, c - h], dtype=np.float64)


def position(m: np.ndarray, holes) -> np.ndarray:
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w, h = max(1, x1 - x0), max(1, y1 - y0)
    cx, cy = (xs.mean() - x0) / w, (ys.mean() - y0) / h
    if holes:
        hm = np.zeros_like(m)
        cv2.drawContours(hm, holes, -1, 255, thickness=cv2.FILLED)
        hy, hx = np.nonzero(hm)
        hcx, hcy = (hx.mean() - x0) / w, (hy.mean() - y0) / h
    else:
        hcx, hcy = 0.5, 0.5
    return np.array([cx, cy, hcx, hcy])


def describe(mask: np.ndarray, cfg: Config, groups=None) -> np.ndarray:
    """Feature vector for one rank mask. Order matches feature_names()."""
    groups = groups or cfg.feature_groups
    m = normalise_mask(mask, cfg)
    outers, holes = _contours(m)
    parts = []
    for g in groups:
        if g == "hu":
            parts.append(hu_moments(m, cfg.hu_scaling))
        elif g == "shape":
            parts.append(shape_descriptors(m, outers, holes))
        elif g == "fourier":
            parts.append(fourier_descriptors(outers, cfg))
        elif g == "topology":
            parts.append(topology(outers, holes))
        elif g == "position":
            parts.append(position(m, holes))
        else:
            raise ValueError(f"unknown feature group {g!r}")
    v = np.concatenate(parts).astype(np.float64)
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
