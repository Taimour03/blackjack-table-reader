"""Stage 2: card corners from the region boundary, then perspective correction."""
from __future__ import annotations

import cv2
import numpy as np


def approx_quad(contour: np.ndarray):
    """Reduce the boundary to four vertices.

    The convex hull is simplified with a growing tolerance until four vertices
    remain. Returns (quad, exact) where exact is False if the fallback
    (minimum-area rectangle) had to be used.
    """
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.10, 19):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32), True
    box = cv2.boxPoints(cv2.minAreaRect(contour))
    return box.astype(np.float32), False


def _intersect(p1, d1, p2, d2):
    a = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]], dtype=np.float64)
    if abs(np.linalg.det(a)) < 1e-9:
        return None
    t = np.linalg.solve(a, np.asarray(p2, np.float64) - np.asarray(p1, np.float64))
    return np.asarray(p1, np.float64) + t[0] * np.asarray(d1, np.float64)


def refine_quad(contour: np.ndarray, quad: np.ndarray, trim: float = 0.2) -> np.ndarray:
    """Sharpen the corners by fitting a line to each side of the boundary.

    Cards have rounded corners, so the polygon vertices land slightly inside
    the true corner. For each side we take the boundary points along its middle
    section (the rounded ends are trimmed off), fit a straight line, and
    intersect neighbouring lines to get the corner a square-cornered card
    would have.
    """
    pts = contour.reshape(-1, 2).astype(np.float64)
    lines = []
    for i in range(4):
        a, b = quad[i].astype(np.float64), quad[(i + 1) % 4].astype(np.float64)
        ab = b - a
        length = np.linalg.norm(ab)
        if length < 1e-6:
            return quad
        u = ab / length
        rel = pts - a
        t = rel @ u / length                       # position along the side, 0..1
        dist = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
        tol = max(3.0, 0.06 * length)
        sel = pts[(t > trim) & (t < 1 - trim) & (dist < tol)]
        if len(sel) < 8:
            return quad
        vx, vy, x0, y0 = cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER,
                                     0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))

    refined = np.zeros((4, 2), np.float64)
    for i in range(4):
        p = _intersect(*lines[i - 1], *lines[i])   # corner i joins side i-1 and side i
        if p is None:
            return quad
        refined[i] = p
    # Reject a refinement that moved a corner implausibly far.
    side = np.mean([np.linalg.norm(quad[i] - quad[(i + 1) % 4]) for i in range(4)])
    if np.max(np.linalg.norm(refined - quad, axis=1)) > 0.15 * side:
        return quad
    return refined.astype(np.float32)


def order_corners(quad: np.ndarray) -> np.ndarray:
    """Order corners as top-left, top-right, bottom-right, bottom-left of a
    PORTRAIT card.

    Corners are sorted clockwise as seen on screen, then rotated so the first
    edge is a short edge. A card looks the same after a 180 degree turn (the
    rank index is printed in two opposite corners), so either short edge can be
    the top: the top-left corner of the rectified card always holds an upright
    rank index.
    """
    q = np.asarray(quad, np.float32).reshape(4, 2)
    c = q.mean(axis=0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]                          # clockwise on screen (y points down)
    q = np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)
    top_bottom = np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])
    left_right = np.linalg.norm(q[2] - q[1]) + np.linalg.norm(q[3] - q[0])
    if top_bottom > left_right:                     # lying on its side
        q = np.roll(q, -1, axis=0)
    return q


def warp_card(bgr: np.ndarray, quad: np.ndarray, w: int, h: int) -> np.ndarray:
    """Perspective-correct the card to a w x h upright rectangle."""
    src = order_corners(quad)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(bgr, m, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def quad_area(quad: np.ndarray) -> float:
    return float(abs(cv2.contourArea(order_corners(quad).reshape(-1, 1, 2))))


def quad_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two convex quadrilaterals."""
    pa = order_corners(a).reshape(-1, 1, 2)
    pb = order_corners(b).reshape(-1, 1, 2)
    inter, _ = cv2.intersectConvexConvex(pa, pb)
    union = quad_area(a) + quad_area(b) - inter
    return float(inter / union) if union > 0 else 0.0


def point_in_quad(pt, quad: np.ndarray) -> bool:
    poly = order_corners(quad).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False) >= 0
