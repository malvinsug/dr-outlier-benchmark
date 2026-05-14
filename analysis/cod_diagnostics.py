"""
Curse of Dimensionality Diagnostics
====================================
Uses: skdim (intrinsic dimensionality), scikit-learn, numpy, scipy

Install:
    pip install scikit-dimension scikit-learn numpy scipy
"""

import numpy as np
import math
from scipy.spatial.distance import pdist
from scipy.special import gamma
import warnings
warnings.filterwarnings("ignore")

# ── Optional imports ──────────────────────────────────────────────────────────
try:
    import skdim
    SKDIM_AVAILABLE = True
except ImportError:
    SKDIM_AVAILABLE = False
    print("[warn] skdim not installed. Run: pip install scikit-dimension")

try:
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("[warn] scikit-learn not installed. Run: pip install scikit-learn")


# ═══════════════════════════════════════════════════════════════════════════════
# 1. VOLUME CONCENTRATION RATIO
# ═══════════════════════════════════════════════════════════════════════════════
def volume_concentration_ratio(d: int) -> float:
    """
    Fraction of hypercube volume occupied by the inscribed hypersphere.
    Drops to near-zero quickly — a classic CoD signal.
    """
    numerator = (np.pi ** (d / 2)) / gamma(d / 2 + 1)   # unit hypersphere volume
    denominator = 2 ** d                                   # unit hypercube volume
    return numerator / denominator


# ═══════════════════════════════════════════════════════════════════════════════
# 2. PAIRWISE DISTANCE CONCENTRATION  (Relative Contrast + CV)
# ═══════════════════════════════════════════════════════════════════════════════
def pairwise_distance_stats(X: np.ndarray, sample: int = 2000) -> dict:
    """
    Measures whether distances concentrate (become uninformative).

    Returns
    -------
    cv   : coefficient of variation  (std / mean).  < 0.1 → cursed
    rc   : relative contrast         (range / min). < 0.1 → cursed
    """
    rng = np.random.default_rng(42)
    if X.shape[0] > sample:
        idx = rng.choice(X.shape[0], sample, replace=False)
        X = X[idx]

    dists = pdist(X, metric="euclidean")
    dists = dists[dists > 0]

    d_mean, d_std = dists.mean(), dists.std()
    d_min,  d_max = dists.min(),  dists.max()

    cv = d_std / d_mean
    rc = (d_max - d_min) / d_min

    return {
        "mean_dist": d_mean,
        "std_dist":  d_std,
        "cv":        cv,
        "rc":        rc,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 3. DATA SPARSITY INDEX
# ═══════════════════════════════════════════════════════════════════════════════
def sparsity_index(X: np.ndarray, eps: float = 0.1) -> float:
    n, d = X.shape
    if n == 0: return 0.0
    
    # Normalize to [0,1]^d
    ptp = np.ptp(X, axis=0) + 1e-12
    X_norm = (X - X.min(0)) / ptp
    
    # Assign each point to a cell
    # Note: set(map(tuple, ...)) is efficient for finding unique occupied cells
    occupied_cells_count = len(set(map(tuple, (X_norm / eps).astype(int).tolist())))
    
    # Use logarithms to avoid OverflowError: 
    # ratio = occupied / (1/eps)**d
    # log(ratio) = log(occupied) - d * log(1/eps)
    log_total_cells = d * math.log(1 / eps)
    log_occupied = math.log(occupied_cells_count)
    
    log_ratio = log_occupied - log_total_cells
    
    # Return the actual ratio, or 0.0 if it's too small to represent as a float
    try:
        return math.exp(log_ratio)
    except OverflowError:
        # If exp() overflows negatively, the ratio is effectively 0.0
        return 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# 4. INTRINSIC DIMENSIONALITY  (via skdim)
# ═══════════════════════════════════════════════════════════════════════════════
def intrinsic_dimensionality(X: np.ndarray) -> dict:
    """
    Estimates intrinsic dimension with three estimators from skdim:
      - TwoNN  : fast, minimal-assumption
      - MLE    : Levina-Bickel maximum-likelihood
      - lPCA   : local PCA
    If id << ambient_dim, CoD is less severe than it looks.
    """
    if not SKDIM_AVAILABLE:
        return {"error": "skdim not installed"}

    results = {}
    estimators = {
        "TwoNN": skdim.id.TwoNN(),
        "MLE":   skdim.id.MLE(),
        "lPCA":  skdim.id.lPCA(),
    }
    for name, est in estimators.items():
        try:
            results[name] = round(est.fit(X).dimension_, 2)
        except Exception as e:
            results[name] = f"error: {e}"

    vals = [v for v in results.values() if isinstance(v, float)]
    results["mean_id"] = round(np.mean(vals), 2) if vals else None
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# 5. PCA EXPLAINED VARIANCE
# ═══════════════════════════════════════════════════════════════════════════════
def pca_effective_dim(X: np.ndarray, threshold: float = 0.95) -> dict:
    """
    Number of PCA components needed to explain `threshold` variance.
    Also returns the participation ratio (a smoothed effective-dim metric).
    """
    X_c = X - X.mean(0)
    _, s, _ = np.linalg.svd(X_c, full_matrices=False)
    ev = (s ** 2) / (s ** 2).sum()
    cumvar = np.cumsum(ev)
    n_components = int(np.searchsorted(cumvar, threshold) + 1)
    participation_ratio = (ev.sum() ** 2) / (ev ** 2).sum()

    return {
        f"components_for_{int(threshold*100)}pct_variance": n_components,
        "participation_ratio": round(participation_ratio, 2),
        "top5_explained_variance": [round(float(v), 4) for v in ev[:5]],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 6. k-NN vs PARAMETRIC PERFORMANCE GAP
# ═══════════════════════════════════════════════════════════════════════════════
def knn_vs_parametric(X: np.ndarray, y: np.ndarray,
                       task: str = "classification",
                       cv: int = 5) -> dict:
    """
    Compares k-NN and a parametric model via cross-validation.
    A large gap (kNN ≪ parametric) is a CoD fingerprint.

    Parameters
    ----------
    task : "classification" or "regression"
    """
    if not SKLEARN_AVAILABLE:
        return {"error": "scikit-learn not installed"}

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)

    if task == "classification":
        knn   = KNeighborsClassifier(n_neighbors=5)
        param = LogisticRegression(max_iter=1000, C=1.0)
        scoring = "accuracy"
    else:
        knn   = KNeighborsRegressor(n_neighbors=5)
        param = Ridge(alpha=1.0)
        scoring = "r2"

    knn_scores   = cross_val_score(knn,   X_s, y, cv=cv, scoring=scoring)
    param_scores = cross_val_score(param, X_s, y, cv=cv, scoring=scoring)

    gap = float(param_scores.mean() - knn_scores.mean())
    return {
        "knn_score":       round(float(knn_scores.mean()),   4),
        "parametric_score":round(float(param_scores.mean()), 4),
        "gap (param-knn)": round(gap, 4),
        "note": (
            "Large positive gap → CoD hurting kNN; "
            "negative → kNN still competitive"
        ),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# MASTER DIAGNOSTIC FUNCTION
# ═══════════════════════════════════════════════════════════════════════════════
def _verdict(cv, rc, id_ratio, sparsity, vol_ratio):
    """Simple heuristic summary across all signals."""
    score = 0
    
    # Existing metrics
    score += (cv < 0.1) + (cv < 0.3)          # 0-2
    score += (rc < 0.1) + (rc < 0.5)           # 0-2
    score += (id_ratio < 0.2) + (id_ratio < 0.5) if id_ratio else 0  # 0-2
    
    # FIXED SPARSITY LOGIC: 
    # High score = High CoD risk. 
    # If sparsity is very LOW, the risk is HIGH.
    score += (1 if sparsity < 0.1 else 0) + (1 if sparsity < 0.01 else 0)
    
    # Volume Ratio logic (Assuming low ratio = high risk)
    score += (vol_ratio < 0.01) + (vol_ratio < 0.1) # 0-2
    
    if score <= 3:  # Adjusted threshold slightly for the 10-point scale
        return "✅  LOW  – No strong CoD signals"
    elif score <= 6:
        return "⚠️  MODERATE  – Some CoD signals present"
    else:
        return "🔴  HIGH  – Strong CoD signals; distance-based methods likely unreliable"


def diagnose(
    X: np.ndarray,
    y: np.ndarray | None = None,
    task: str = "classification",
    sparsity_eps: float = 0.1,
    pca_threshold: float = 0.95,
) -> None:
    """
    Run the full Curse of Dimensionality diagnostic suite on dataset X.

    Parameters
    ----------
    X          : (n_samples, n_features) array
    y          : optional labels/targets for kNN-vs-parametric test
    task       : "classification" or "regression" (used only if y is provided)
    sparsity_eps: grid resolution for sparsity index
    pca_threshold: explained-variance threshold for PCA effective dim
    """
    n, d = X.shape
    sep = "─" * 60

    print(f"\n{'═'*60}")
    print(f"  CURSE OF DIMENSIONALITY DIAGNOSTICS")
    print(f"{'═'*60}")
    print(f"  Dataset shape : {n} samples × {d} features")
    print(f"{'═'*60}\n")

    # ── 1. Volume ratio ───────────────────────────────────────────────────────
    vr = volume_concentration_ratio(d)
    status = "✅" if vr > 0.1 else ("⚠️ " if vr > 0.01 else "🔴")
    print(f"[1] VOLUME CONCENTRATION RATIO")
    print(f"    {status}  Hypersphere/Hypercube ratio = {vr:.2e}")
    print(f"    Threshold: > 10% safe | 1-10% warning | < 1% cursed")
    print(sep)

    # ── 2. Distance statistics ────────────────────────────────────────────────
    dist_stats = pairwise_distance_stats(X)
    cv_val = dist_stats["cv"]
    rc_val = dist_stats["rc"]
    cv_status = "✅" if cv_val > 0.3 else ("⚠️ " if cv_val > 0.1 else "🔴")
    rc_status = "✅" if rc_val > 0.5 else ("⚠️ " if rc_val > 0.1 else "🔴")
    print(f"[2] PAIRWISE DISTANCE CONCENTRATION")
    print(f"    {cv_status}  CV  (std/mean)          = {cv_val:.4f}  (> 0.3 safe, < 0.1 cursed)")
    print(f"    {rc_status}  RC  (range/min)          = {rc_val:.4f}  (> 0.5 safe, < 0.1 cursed)")
    print(sep)

    # ── 3. Sparsity ───────────────────────────────────────────────────────────
    sp = sparsity_index(X, eps=sparsity_eps)
    # Determine status based on the sparsity value
    # 0.1 is 10%, 0.01 is 1%
    if sp > 0.1:
        sp_status = "✅"
    elif sp > 0.01:
        sp_status = "⚠️ "
    else:
        sp_status = "🔴"

    print(f"[3] DATA SPARSITY INDEX  (ε = {sparsity_eps})")

    # We use .2e because in high dimensions, this number will be tiny (e.g., 1.42e-20)
    # If sp is 0.0, it means the fraction is smaller than the smallest possible float (~1e-324)
    val_display = f"{sp:.2e}" if sp > 0 else "≈ 0.00 (Extremely Sparse)"

    print(f"    {sp_status}  Occupied cells fraction  = {val_display}")
    print(f"       (> 10.0% safe, < 1.0% cursed)")
    print(sep)

    # ── 4. Intrinsic dimensionality ───────────────────────────────────────────
    id_res = intrinsic_dimensionality(X)
    if "error" not in id_res:
        mean_id = id_res.get("mean_id") or 0
        id_ratio = mean_id / d if d > 0 else 1
        id_status = "✅" if id_ratio > 0.5 else ("⚠️ " if id_ratio > 0.2 else "🔴")
        print(f"[4] INTRINSIC DIMENSIONALITY  (via skdim)")
        print(f"    Ambient dim         : {d}")
        for est, val in id_res.items():
            if est != "mean_id":
                print(f"    {est:<20}: {val}")
        print(f"    Mean ID             : {mean_id}")
        print(f"    {id_status}  ID / Ambient ratio      = {id_ratio:.2f}  (> 0.5 safe, < 0.2 cursed)")
    else:
        id_ratio = None
        print(f"[4] INTRINSIC DIMENSIONALITY  — {id_res['error']}")
    print(sep)

    # ── 5. PCA effective dim ──────────────────────────────────────────────────
    pca_res = pca_effective_dim(X, threshold=pca_threshold)
    pca_eff = pca_res[f"components_for_{int(pca_threshold*100)}pct_variance"]
    pca_ratio = pca_eff / d
    pca_status = "✅" if pca_ratio > 0.5 else ("⚠️ " if pca_ratio > 0.2 else "🔴")
    print(f"[5] PCA EFFECTIVE DIMENSIONALITY")
    print(f"    Components for {int(pca_threshold*100)}% variance : {pca_eff} / {d}")
    print(f"    Participation ratio         : {pca_res['participation_ratio']}")
    print(f"    Top-5 explained variances   : {pca_res['top5_explained_variance']}")
    print(f"    {pca_status}  PCA-eff / Ambient ratio  = {pca_ratio:.2f}")
    print(sep)

    # ── 6. kNN vs parametric (optional) ───────────────────────────────────────
    if y is not None and SKLEARN_AVAILABLE:
        knn_res = knn_vs_parametric(X, y, task=task)
        gap = knn_res["gap (param-knn)"]
        g_status = "✅" if gap < 0.05 else ("⚠️ " if gap < 0.15 else "🔴")
        print(f"[6] kNN vs PARAMETRIC PERFORMANCE GAP  ({task})")
        print(f"    kNN score         : {knn_res['knn_score']}")
        print(f"    Parametric score  : {knn_res['parametric_score']}")
        print(f"    {g_status}  Gap (param - kNN) : {gap}  (< 0.05 safe, > 0.15 cursed)")
        print(f"    {knn_res['note']}")
        print(sep)

    # ── VERDICT ───────────────────────────────────────────────────────────────
    print(f"\n{'═'*60}")
    verdict = _verdict(cv_val, rc_val, id_ratio, sp, vr)
    print(f"  OVERALL VERDICT: {verdict}")
    print(f"{'═'*60}\n")


# ═══════════════════════════════════════════════════════════════════════════════
# DEMO
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    from sklearn.datasets import make_classification, make_regression

    print("\n" + "█"*60)
    print("  DEMO 1: LOW-dimensional data embedded in low space (d=5)")
    print("█"*60)
    X_low, y_low = make_classification(
        n_samples=500, n_features=5, n_informative=4,
        n_redundant=1, random_state=0
    )
    diagnose(X_low, y=y_low, task="classification")

    print("\n" + "█"*60)
    print("  DEMO 2: HIGH-dimensional data — sparse, noisy (d=200)")
    print("█"*60)
    X_high, y_high = make_classification(
        n_samples=500, n_features=200, n_informative=5,
        n_redundant=5, n_repeated=0, random_state=0
    )
    diagnose(X_high, y=y_high, task="classification")

    print("\n" + "█"*60)
    print("  DEMO 3: MODERATE — manifold structure (Swiss roll style, d=50)")
    print("█"*60)
    rng = np.random.default_rng(0)
    t = rng.uniform(0, 4 * np.pi, 600)
    # 3D swiss-roll embedded in 50D with noise
    X_3d = np.column_stack([t * np.cos(t), t * np.sin(t), rng.uniform(0, 10, 600)])
    noise = rng.normal(0, 0.1, (600, 47))
    X_mid = np.hstack([X_3d, noise])
    y_mid = (t > 2 * np.pi).astype(int)
    diagnose(X_mid, y=y_mid, task="classification")
