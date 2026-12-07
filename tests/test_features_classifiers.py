import cv2
import numpy as np

from bjreader.classifiers import (BayesGaussianClassifier, MinDistanceClassifier,
                                  Standardizer, group_kfold)
from bjreader.config import Config, RANKS
from bjreader.features import describe, feature_names
from bjreader.models import ClassicalRankModel, classify_card
from bjreader.rank_crop import RankSymbol

CFG = Config()


def glyph(text: str) -> np.ndarray:
    img = np.zeros((120, 200), np.uint8)
    cv2.putText(img, text, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 3.5, 255, 12, cv2.LINE_AA)
    img = ((img > 127) * 255).astype(np.uint8)
    ys, xs = np.nonzero(img)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def col(name: str) -> int:
    return feature_names(CFG).index(name)


def test_vector_matches_names():
    v = describe(glyph("8"), CFG)
    assert v.shape == (len(feature_names(CFG)),)
    assert np.all(np.isfinite(v))
    for g in CFG.feature_groups:
        assert describe(glyph("8"), CFG, (g,)).shape == (len(feature_names(CFG, (g,))),)


def test_topology_counts_holes_and_parts():
    assert describe(glyph("8"), CFG)[col("n_holes")] == 2
    assert describe(glyph("6"), CFG)[col("n_holes")] == 1
    assert describe(glyph("7"), CFG)[col("n_holes")] == 0
    ten = describe(glyph("10"), CFG)
    assert ten[col("n_components")] == 2 and ten[col("n_holes")] >= 1


def test_six_and_nine_need_the_position_features():
    """A 9 is a 6 turned upside down. Rotation-invariant descriptors cannot tell
    them apart, the orientation-aware ones can."""
    six = glyph("6")
    nine = cv2.rotate(six, cv2.ROTATE_180)
    a, b = describe(six, CFG), describe(nine, CFG)
    names = feature_names(CFG)
    hu = [i for i, n in enumerate(names) if n.startswith("hu")]
    fd = [i for i, n in enumerate(names) if n.startswith("fd")]
    assert np.allclose(a[hu], b[hu], atol=0.02)
    assert np.allclose(a[fd], b[fd], atol=0.03)
    assert abs(a[col("compactness")] - b[col("compactness")]) < 0.05 * a[col("compactness")]
    assert abs(a[col("hole_cy")] - b[col("hole_cy")]) > 0.2
    assert a[col("hole_cy")] > 0.5 > b[col("hole_cy")]


def test_scale_invariance():
    small = glyph("5")
    big = cv2.resize(small, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    assert np.allclose(describe(small, CFG), describe(big, CFG), rtol=0.08, atol=0.08)


def make_blobs(seed=0, n_classes=4, n=40, dim=6):
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 6, (n_classes, dim))
    X = np.vstack([c + rng.normal(0, 1, (n, dim)) for c in centres])
    y = np.repeat(np.arange(n_classes), n)
    return X, y


def test_classifiers_separate_gaussian_blobs():
    X, y = make_blobs()
    Xs = Standardizer().fit(X).transform(X)
    assert (MinDistanceClassifier().fit(Xs, y, 4).predict(Xs) == y).mean() > 0.98
    for cov in ("full", "pooled", "diag"):
        clf = BayesGaussianClassifier(cov, 0.1).fit(Xs, y, 4)
        assert (clf.predict(Xs) == y).mean() > 0.98


def test_bayes_uses_covariance_where_min_distance_cannot():
    """Two classes with the same mean but different spread: only Bayes with a
    per-class covariance can separate them."""
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(0, 0.3, (300, 2)), rng.normal(0, 4.0, (300, 2))])
    y = np.repeat([0, 1], 300)
    assert (BayesGaussianClassifier("full", 0.0).fit(X, y, 2).predict(X) == y).mean() > 0.9
    assert (MinDistanceClassifier().fit(X, y, 2).predict(X) == y).mean() < 0.7


def test_unseen_class_is_never_predicted():
    X, y = make_blobs(n_classes=3)
    for clf in (MinDistanceClassifier(), BayesGaussianClassifier()):
        pred = clf.fit(X, y, 5).predict(X)
        assert set(pred) <= {0, 1, 2}


def test_group_kfold_keeps_photos_together():
    groups = np.repeat([f"p{i}" for i in range(10)], 4)
    for tr, va in group_kfold(groups, 5):
        assert not set(groups[tr]) & set(groups[va])


def test_model_roundtrip_and_corner_choice(tmp_path):
    texts = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
    rng = np.random.default_rng(0)
    X, y = [], []
    for k, t in enumerate(texts):
        base = describe(glyph(t), CFG)
        for _ in range(6):
            X.append(base + rng.normal(0, 0.01, base.shape))
            y.append(k)
    X, y = np.array(X), np.array(y)
    sc = Standardizer().fit(X)
    model = ClassicalRankModel(MinDistanceClassifier().fit(sc.transform(X), y, 13), sc, CFG)
    path = tmp_path / "mindist.npz"
    model.save(path)
    loaded = ClassicalRankModel.load(path, CFG)

    good = RankSymbol(True, mask=glyph("Q"))
    junk = RankSymbol(True, mask=np.full((40, 6), 255, np.uint8))      # glare-style garbage
    unreadable = RankSymbol(False)
    assert classify_card(loaded, {"tl": good, "br": unreadable})[0] == "Q"
    assert classify_card(loaded, {"tl": junk, "br": good})[0] == "Q"
    assert classify_card(loaded, {"tl": unreadable, "br": unreadable})[0] is None
    assert RANKS[int(np.argmax(loaded.scores(good)))] == "Q"
