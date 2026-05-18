#!/usr/bin/env python3
"""
================================================================================
DR Diagnostics for Unsupervised Outlier Detection
================================================================================
Comparative analysis toolkit for understanding when UMAP vs Autoencoder
performs better for outlier detection with Isolation Forest.

Run this after you have:
  - X_original: original feature matrix (n_samples, n_features)
  - X_umap: UMAP latent representation (n_samples, latent_dim)
  - X_ae: Autoencoder latent representation (n_samples, latent_dim)
  - y_true: ground truth labels (0=inlier, 1=outlier)
  - reconstruction_errors: per-sample AE reconstruction error (optional)

Author: Generated for comparative DR analysis
================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from sklearn.manifold import trustworthiness
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


# =============================================================================
# 1. LOCAL INTRINSIC DIMENSIONALITY (LID)
# =============================================================================

def estimate_lid(X, k=20, metric='euclidean'):
    """
    Estimate Local Intrinsic Dimensionality using the MLE method from
    k-nearest neighbor distances (Haro et al., 2008).

    LID ≈ 1 / (mean(log(r_k / r_i))) for i=1..k-1
    Lower LID → data lives on a simpler manifold.
    Higher LID → data fills space more uniformly (manifold assumption weaker).
    """
    n = X.shape[0]
    knn = NearestNeighbors(n_neighbors=k+1, metric=metric).fit(X)
    distances, _ = knn.kneighbors(X)

    # Exclude self (first neighbor)
    dists = distances[:, 1:]

    lids = []
    for i in range(n):
        r = dists[i]
        r_max = r[-1] + 1e-10  # k-th distance
        # MLE estimator
        ratios = np.log(r_max / (r[:-1] + 1e-10))
        if np.any(np.isinf(ratios)) or np.all(ratios == 0):
            lids.append(np.nan)
            continue
        lid = 1.0 / np.mean(ratios)
        if np.isfinite(lid) and lid > 0:
            lids.append(min(lid, X.shape[1] * 2))  # cap at reasonable value
        else:
            lids.append(np.nan)

    return np.array(lids)


def compute_lid_profile(X, y=None, k_values=[5, 10, 20, 50]):
    """Compute LID statistics across multiple k values and by class."""
    results = {}
    for k in k_values:
        lids = estimate_lid(X, k=k)
        results[f'k={k}'] = {
            'mean': np.nanmean(lids),
            'median': np.nanmedian(lids),
            'std': np.nanstd(lids),
            'max': np.nanmax(lids),
            'all': lids
        }
        if y is not None:
            results[f'k={k}']['inlier_mean'] = np.nanmean(lids[y == 0])
            results[f'k={k}']['outlier_mean'] = np.nanmean(lids[y == 1])
    return results


# =============================================================================
# 2. NEAREST NEIGHBOR PRESERVATION
# =============================================================================

def knn_preservation_score(X_orig, X_emb, k=10):
    """
    Compute the percentage of k-nearest neighbors preserved after DR.
    High preservation → DR faithfully represents local structure.
    """
    n = X_orig.shape[0]
    k_eff = min(k, n - 1)

    knn_orig = NearestNeighbors(n_neighbors=k_eff+1).fit(X_orig)
    knn_emb = NearestNeighbors(n_neighbors=k_eff+1).fit(X_emb)

    _, idx_orig = knn_orig.kneighbors(X_orig)
    _, idx_emb = knn_emb.kneighbors(X_emb)

    # Exclude self
    idx_orig = idx_orig[:, 1:]
    idx_emb = idx_emb[:, 1:]

    preservations = []
    for i in range(n):
        set_orig = set(idx_orig[i])
        set_emb = set(idx_emb[i])
        overlap = len(set_orig & set_emb)
        preservations.append(overlap / k_eff)

    return np.mean(preservations), preservations


def rank_preservation_score(X_orig, X_emb, k=10):
    """
    Spearman correlation of neighbor ranks before/after DR.
    """
    n = X_orig.shape[0]
    k_eff = min(k, n - 1)

    knn_orig = NearestNeighbors(n_neighbors=k_eff+1).fit(X_orig)
    _, idx_orig = knn_orig.kneighbors(X_orig)
    idx_orig = idx_orig[:, 1:]

    # Compute pairwise distances in embedded space
    dist_emb = cdist(X_emb, X_emb)

    correlations = []
    for i in range(n):
        # Original distances to k-NN
        dists_i_orig = cdist(X_orig[i:i+1], X_orig[idx_orig[i]])[0]
        # Embedded distances to same points
        dists_i_emb = dist_emb[i, idx_orig[i]]

        if len(dists_i_orig) > 1:
            corr, _ = stats.spearmanr(dists_i_orig, dists_i_emb)
            if not np.isnan(corr):
                correlations.append(corr)

    return np.mean(correlations) if correlations else 0.0


# =============================================================================
# 3. TRUSTWORTHINESS & CONTINUITY
# =============================================================================

def compute_trustworthiness_continuity(X_orig, X_emb, k=10):
    """
    Trustworthiness: are points that are neighbors in embedding also neighbors in original?
    Continuity: are points that are neighbors in original still neighbors in embedding?
    """
    tw = trustworthiness(X_orig, X_emb, n_neighbors=k)
    # Continuity is symmetric to trustworthiness with swapped roles
    cont = trustworthiness(X_emb, X_orig, n_neighbors=k)
    return tw, cont


# =============================================================================
# 4. MANIFOLD HYPOTHESIS TESTING
# =============================================================================

def manifold_hypothesis_test(X, n_permutations=100, k=20):
    """
    Test whether data has significant manifold structure by comparing
    LID of real data vs. randomly permuted data.

    Returns: z-score, p-value (significant → manifold structure likely)
    """
    real_lids = estimate_lid(X, k=k)
    real_mean = np.nanmean(real_lids)

    perm_means = []
    for _ in range(n_permutations):
        X_perm = np.random.permutation(X.flatten()).reshape(X.shape)
        lids_perm = estimate_lid(X_perm, k=k)
        perm_means.append(np.nanmean(lids_perm))

    perm_means = np.array(perm_means)
    z_score = (real_mean - perm_means.mean()) / (perm_means.std() + 1e-10)
    p_value = stats.norm.sf(abs(z_score)) * 2

    return {
        'real_lid_mean': real_mean,
        'perm_lid_mean': perm_means.mean(),
        'z_score': z_score,
        'p_value': p_value,
        'has_manifold': z_score < -2  # lower LID than random = manifold
    }


# =============================================================================
# 5. OUTLIER SUB-MANIFOLD DETECTION (Hypothesis 1)
# =============================================================================

def detect_outlier_submanifolds(X_emb, y_true, min_cluster_size=5):
    """
    Check if outliers form distinct clusters in the embedded space.
    If outliers cluster together, UMAP may have "swallowed" them into structure.

    Returns metrics indicating outlier clustering tendency.
    """
    outlier_mask = y_true == 1
    inlier_mask = y_true == 0

    if outlier_mask.sum() < min_cluster_size:
        return {'error': 'Too few outliers'}

    # Outlier-outlier vs outlier-inlier distances
    dist_matrix = squareform(pdist(X_emb))

    oo_dists = dist_matrix[np.ix_(outlier_mask, outlier_mask)]
    oi_dists = dist_matrix[np.ix_(outlier_mask, inlier_mask)]

    # Average distances (exclude diagonal)
    np.fill_diagonal(oo_dists, np.nan)
    mean_oo = np.nanmean(oo_dists)
    mean_oi = np.mean(oi_dists)

    # Clustering tendency: are outliers closer to each other than to inliers?
    clustering_ratio = mean_oi / (mean_oo + 1e-10)

    # Try k-means on outliers alone to see if they form sub-clusters
    n_outliers = outlier_mask.sum()
    n_clusters = min(3, max(1, n_outliers // min_cluster_size))

    if n_clusters > 1:
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        outlier_labels = kmeans.fit_predict(X_emb[outlier_mask])
        # Check if clusters are compact
        cluster_scores = []
        for c in range(n_clusters):
            cluster_points = X_emb[outlier_mask][outlier_labels == c]
            if len(cluster_points) > 1:
                cluster_scores.append(np.mean(pdist(cluster_points)))
        avg_intra_cluster = np.mean(cluster_scores) if cluster_scores else np.nan
    else:
        avg_intra_cluster = np.nan
        outlier_labels = np.zeros(n_outliers)

    return {
        'mean_outlier_outlier_dist': mean_oo,
        'mean_outlier_inlier_dist': mean_oi,
        'clustering_ratio': clustering_ratio,  # >1 means outliers cluster together
        'outlier_subclusters': n_clusters,
        'avg_intra_cluster_dist': avg_intra_cluster,
        'outliers_form_submanifold': clustering_ratio > 1.2  # heuristic
    }


# =============================================================================
# 6. COLLAPSE ANALYSIS (Hypothesis 3)
# =============================================================================

def collapse_analysis(X_orig, X_umap, X_ae, y_true):
    """
    Check if UMAP collapses distinct clusters from original space.
    Compare cluster separation in original vs. embedded spaces.
    """
    # Determine natural clusters in original space (using k-means on inliers)
    inlier_mask = y_true == 0
    n_clusters = min(5, max(2, int(np.log2(inlier_mask.sum()))))

    kmeans_orig = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels_orig = kmeans_orig.fit_predict(X_orig[inlier_mask])

    # Project these labels to embedded spaces and measure separation
    results = {}
    for name, X_emb in [('UMAP', X_umap), ('AE', X_ae)]:
        # Centroids in embedded space
        centroids = []
        for c in range(n_clusters):
            centroids.append(X_emb[inlier_mask][labels_orig == c].mean(axis=0))
        centroids = np.array(centroids)

        # Average inter-centroid distance vs intra-cluster spread
        inter_dist = np.mean(pdist(centroids))

        intra_spreads = []
        for c in range(n_clusters):
            cluster_points = X_emb[inlier_mask][labels_orig == c]
            if len(cluster_points) > 1:
                intra_spreads.append(np.mean(pdist(cluster_points)))
        intra_spread = np.mean(intra_spreads) if intra_spreads else 0

        separation_ratio = inter_dist / (intra_spread + 1e-10)

        # Check cluster purity: do original clusters stay pure in embedding?
        # Use k-means on embedded space and compare with original labels
        kmeans_emb = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels_emb = kmeans_emb.fit_predict(X_emb[inlier_mask])

        # Hungarian matching for cluster alignment
        from scipy.optimize import linear_sum_assignment
        from sklearn.metrics import confusion_matrix

        cm = confusion_matrix(labels_orig, labels_emb)
        row_ind, col_ind = linear_sum_assignment(-cm)
        purity = cm[row_ind, col_ind].sum() / cm.sum()

        results[name] = {
            'n_clusters': n_clusters,
            'inter_centroid_dist': inter_dist,
            'intra_cluster_spread': intra_spread,
            'separation_ratio': separation_ratio,
            'cluster_purity': purity,
            'collapsed': separation_ratio < 1.5 or purity < 0.6
        }

    return results


# =============================================================================
# 7. RECONSTRUCTION ERROR ANALYSIS (AE-specific)
# =============================================================================

def reconstruction_error_analysis(reconstruction_errors, y_true, if_scores_ae):
    """
    Analyze if AE reconstruction error correlates with outlier status
    and with Isolation Forest scores on latent space.

    reconstruction_errors: per-sample MSE or similar from AE
    if_scores_ae: Isolation Forest anomaly scores on AE latent space
    """
    inlier_mask = y_true == 0
    outlier_mask = y_true == 1

    # Basic stats
    stats_dict = {
        'inlier_recon_mean': np.mean(reconstruction_errors[inlier_mask]),
        'outlier_recon_mean': np.mean(reconstruction_errors[outlier_mask]),
        'recon_separability': (
            np.mean(reconstruction_errors[outlier_mask]) - 
            np.mean(reconstruction_errors[inlier_mask])
        ) / (np.std(reconstruction_errors[inlier_mask]) + 1e-10),
        'recon_roc_auc': roc_auc_score(y_true, reconstruction_errors),
        'recon_ap': average_precision_score(y_true, reconstruction_errors)
    }

    # Correlation between reconstruction error and IF score
    corr, pval = stats.pearsonr(reconstruction_errors, if_scores_ae)
    stats_dict['recon_if_correlation'] = corr
    stats_dict['recon_if_pvalue'] = pval

    # Are they redundant or complementary?
    # Combined score
    from sklearn.preprocessing import minmax_scale
    recon_norm = minmax_scale(reconstruction_errors.reshape(-1, 1)).ravel()
    if_norm = minmax_scale(if_scores_ae.reshape(-1, 1)).ravel()
    combined = 0.5 * recon_norm + 0.5 * if_norm
    stats_dict['combined_roc_auc'] = roc_auc_score(y_true, combined)
    stats_dict['combined_ap'] = average_precision_score(y_true, combined)

    return stats_dict


# =============================================================================
# 8. DIMENSIONALITY RATIO & COMPLEXITY METRICS
# =============================================================================

def dataset_complexity_profile(X, y_true, latent_dim):
    """
    Compute dataset characteristics that predict DR method success.
    """
    n_samples, n_features = X.shape
    n_outliers = np.sum(y_true == 1)
    outlier_ratio = n_outliers / n_samples

    # PCA to estimate effective dimensionality
    pca = PCA()
    pca.fit(X)
    explained = np.cumsum(pca.explained_variance_ratio_)
    eff_dim_90 = np.argmax(explained >= 0.90) + 1
    eff_dim_95 = np.argmax(explained >= 0.95) + 1
    eff_dim_99 = np.argmax(explained >= 0.99) + 1

    # Noise estimation: reconstruction error with PCA
    pca_reduced = PCA(n_components=eff_dim_90)
    X_reduced = pca_reduced.fit_transform(X)
    X_reconstructed = pca_reduced.inverse_transform(X_reduced)
    pca_recon_error = np.mean((X - X_reconstructed) ** 2)

    # Sample density
    sample_density = n_samples / n_features

    return {
        'n_samples': n_samples,
        'n_features': n_features,
        'latent_dim': latent_dim,
        'n_outliers': int(n_outliers),
        'outlier_ratio': outlier_ratio,
        'eff_dim_90': int(eff_dim_90),
        'eff_dim_95': int(eff_dim_95),
        'eff_dim_99': int(eff_dim_99),
        'pca_recon_error': pca_recon_error,
        'sample_density': sample_density,
        'dim_reduction_ratio': n_features / latent_dim,
        'latent_to_effdim_ratio': latent_dim / eff_dim_90
    }


# =============================================================================
# 9. MASTER ANALYSIS PIPELINE
# =============================================================================

class DRDiagnostics:
    """
    Main class to run all diagnostics comparing UMAP vs Autoencoder
    for a single dataset.
    """

    def __init__(self, X_orig, X_umap, X_ae, y_true, 
                 reconstruction_errors=None,
                 if_scores_umap=None, if_scores_ae=None,
                 dataset_name="Dataset"):
        """
        Parameters:
        -----------
        X_orig : (n, d) array — original features
        X_umap : (n, d_umap) array — UMAP embedding
        X_ae : (n, d_ae) array — AE bottleneck
        y_true : (n,) array — 0=inlier, 1=outlier
        reconstruction_errors : (n,) array — AE reconstruction error
        if_scores_umap : (n,) array — IF anomaly scores on UMAP space
        if_scores_ae : (n,) array — IF anomaly scores on AE space
        """
        self.X_orig = np.array(X_orig)
        self.X_umap = np.array(X_umap)
        self.X_ae = np.array(X_ae)
        self.y_true = np.array(y_true)
        self.recon_errors = reconstruction_errors
        self.if_scores_umap = if_scores_umap
        self.if_scores_ae = if_scores_ae
        self.name = dataset_name
        self.results = {}

    def run_all(self, k_values=[5, 10, 20]):
        """Execute complete diagnostic pipeline."""
        print(f"\n{'='*60}")
        print(f"  DR DIAGNOSTICS: {self.name}")
        print(f"{'='*60}")

        # 1. Dataset complexity
        print("\n[1] DATASET COMPLEXITY PROFILE")
        print("-" * 40)
        prof = dataset_complexity_profile(
            self.X_orig, self.y_true, self.X_umap.shape[1]
        )
        self.results['complexity'] = prof
        for k, v in prof.items():
            print(f"  {k:25s}: {v:.4f}" if isinstance(v, float) else f"  {k:25s}: {v}")

        # 2. Manifold hypothesis test
        print("\n[2] MANIFOLD HYPOTHESIS TEST (Original Space)")
        print("-" * 40)
        mtest = manifold_hypothesis_test(self.X_orig, k=20)
        self.results['manifold_test'] = mtest
        print(f"  Real LID mean       : {mtest['real_lid_mean']:.3f}")
        print(f"  Permuted LID mean   : {mtest['perm_lid_mean']:.3f}")
        print(f"  Z-score             : {mtest['z_score']:.3f}")
        print(f"  P-value             : {mtest['p_value']:.4f}")
        print(f"  Has manifold?       : {mtest['has_manifold']}")

        # 3. LID in latent spaces
        print("\n[3] LOCAL INTRINSIC DIMENSIONALITY (Latent Spaces)")
        print("-" * 40)
        for space_name, X_space in [('UMAP', self.X_umap), ('AE', self.X_ae)]:
            lids = estimate_lid(X_space, k=10)
            self.results[f'lid_{space_name.lower()}'] = lids
            print(f"\n  {space_name} space:")
            print(f"    Mean LID          : {np.nanmean(lids):.3f}")
            print(f"    Median LID        : {np.nanmedian(lids):.3f}")
            print(f"    Inlier LID        : {np.nanmean(lids[self.y_true==0]):.3f}")
            print(f"    Outlier LID       : {np.nanmean(lids[self.y_true==1]):.3f}")

        # 4. k-NN Preservation
        print("\n[4] NEAREST NEIGHBOR PRESERVATION (k=10)")
        print("-" * 40)
        for space_name, X_space in [('UMAP', self.X_umap), ('AE', self.X_ae)]:
            pres, _ = knn_preservation_score(self.X_orig, X_space, k=10)
            rank_pres = rank_preservation_score(self.X_orig, X_space, k=10)
            self.results[f'knn_pres_{space_name.lower()}'] = pres
            self.results[f'rank_pres_{space_name.lower()}'] = rank_pres
            print(f"  {space_name:10s}: k-NN preservation = {pres:.3f}, Rank preservation = {rank_pres:.3f}")

        # 5. Trustworthiness & Continuity
        print("\n[5] TRUSTWORTHINESS & CONTINUITY (k=10)")
        print("-" * 40)
        for space_name, X_space in [('UMAP', self.X_umap), ('AE', self.X_ae)]:
            tw, cont = compute_trustworthiness_continuity(self.X_orig, X_space, k=10)
            self.results[f'trust_{space_name.lower()}'] = tw
            self.results[f'cont_{space_name.lower()}'] = cont
            print(f"  {space_name:10s}: Trustworthiness = {tw:.3f}, Continuity = {cont:.3f}")

        # 6. Outlier sub-manifold detection
        print("\n[6] OUTLIER SUB-MANIFOLD DETECTION")
        print("-" * 40)
        for space_name, X_space in [('UMAP', self.X_umap), ('AE', self.X_ae)]:
            subm = detect_outlier_submanifolds(X_space, self.y_true)
            self.results[f'submanifold_{space_name.lower()}'] = subm
            print(f"\n  {space_name} space:")
            for k, v in subm.items():
                if isinstance(v, float):
                    print(f"    {k:25s}: {v:.3f}")
                else:
                    print(f"    {k:25s}: {v}")

        # 7. Collapse analysis
        print("\n[7] CLUSTER COLLAPSE ANALYSIS")
        print("-" * 40)
        collapse = collapse_analysis(self.X_orig, self.X_umap, self.X_ae, self.y_true)
        self.results['collapse'] = collapse
        for method, metrics in collapse.items():
            print(f"\n  {method}:")
            for k, v in metrics.items():
                if isinstance(v, float):
                    print(f"    {k:20s}: {v:.3f}")
                else:
                    print(f"    {k:20s}: {v}")

        # 8. AE reconstruction analysis
        if self.recon_errors is not None and self.if_scores_ae is not None:
            print("\n[8] AUTOENCODER RECONSTRUCTION ERROR ANALYSIS")
            print("-" * 40)
            recon = reconstruction_error_analysis(self.recon_errors, self.y_true, self.if_scores_ae)
            self.results['reconstruction'] = recon
            for k, v in recon.items():
                print(f"  {k:25s}: {v:.4f}")

        return self.results

    def visualize(self, save_path=None):
        """Generate comprehensive visualization dashboard."""
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(4, 4, hspace=0.35, wspace=0.35)

        # Color maps
        colors = ['#2ecc71' if y == 0 else '#e74c3c' for y in self.y_true]

        # 1. Latent space scatter plots (2D projection if needed)
        ax1 = fig.add_subplot(gs[0, :2])
        if self.X_umap.shape[1] == 2:
            scatter = ax1.scatter(self.X_umap[:, 0], self.X_umap[:, 1], 
                                c=self.y_true, cmap='RdYlGn_r', alpha=0.6, s=20)
        else:
            pca_vis = PCA(n_components=2).fit_transform(self.X_umap)
            scatter = ax1.scatter(pca_vis[:, 0], pca_vis[:, 1], 
                                c=self.y_true, cmap='RdYlGn_r', alpha=0.6, s=20)
        ax1.set_title(f'{self.name}: UMAP Latent Space (Red=Outlier)', fontsize=12, fontweight='bold')
        plt.colorbar(scatter, ax=ax1)

        ax2 = fig.add_subplot(gs[0, 2:])
        if self.X_ae.shape[1] == 2:
            scatter = ax2.scatter(self.X_ae[:, 0], self.X_ae[:, 1], 
                                c=self.y_true, cmap='RdYlGn_r', alpha=0.6, s=20)
        else:
            pca_vis = PCA(n_components=2).fit_transform(self.X_ae)
            scatter = ax2.scatter(pca_vis[:, 0], pca_vis[:, 1], 
                                c=self.y_true, cmap='RdYlGn_r', alpha=0.6, s=20)
        ax2.set_title(f'{self.name}: AE Latent Space (Red=Outlier)', fontsize=12, fontweight='bold')
        plt.colorbar(scatter, ax=ax2)

        # 2. LID distributions
        ax3 = fig.add_subplot(gs[1, :2])
        lid_umap = self.results.get('lid_umap', estimate_lid(self.X_umap, k=10))
        lid_ae = self.results.get('lid_ae', estimate_lid(self.X_ae, k=10))
        ax3.hist(lid_umap[self.y_true==0], bins=30, alpha=0.5, label='UMAP Inlier', color='green')
        ax3.hist(lid_umap[self.y_true==1], bins=30, alpha=0.5, label='UMAP Outlier', color='red')
        ax3.set_title('LID Distribution: UMAP Space')
        ax3.legend()

        ax4 = fig.add_subplot(gs[1, 2:])
        ax4.hist(lid_ae[self.y_true==0], bins=30, alpha=0.5, label='AE Inlier', color='green')
        ax4.hist(lid_ae[self.y_true==1], bins=30, alpha=0.5, label='AE Outlier', color='red')
        ax4.set_title('LID Distribution: AE Space')
        ax4.legend()

        # 3. Distance distributions (outlier-to-inlier vs outlier-to-outlier)
        ax5 = fig.add_subplot(gs[2, :2])
        outlier_mask = self.y_true == 1
        inlier_mask = self.y_true == 0

        dist_umap = squareform(pdist(self.X_umap))
        oo_umap = dist_umap[np.ix_(outlier_mask, outlier_mask)]
        oi_umap = dist_umap[np.ix_(outlier_mask, inlier_mask)]
        np.fill_diagonal(oo_umap, np.nan)
        ax5.hist(oi_umap.flatten(), bins=50, alpha=0.5, label='Outlier-Inlier', color='blue')
        ax5.hist(oo_umap.flatten(), bins=50, alpha=0.5, label='Outlier-Outlier', color='orange')
        ax5.set_title('UMAP: Outlier Distance Distributions')
        ax5.legend()

        ax6 = fig.add_subplot(gs[2, 2:])
        dist_ae = squareform(pdist(self.X_ae))
        oo_ae = dist_ae[np.ix_(outlier_mask, outlier_mask)]
        oi_ae = dist_ae[np.ix_(outlier_mask, inlier_mask)]
        np.fill_diagonal(oo_ae, np.nan)
        ax6.hist(oi_ae.flatten(), bins=50, alpha=0.5, label='Outlier-Inlier', color='blue')
        ax6.hist(oo_ae.flatten(), bins=50, alpha=0.5, label='Outlier-Outlier', color='orange')
        ax6.set_title('AE: Outlier Distance Distributions')
        ax6.legend()

        # 4. Reconstruction error vs IF score (AE only)
        if self.recon_errors is not None and self.if_scores_ae is not None:
            ax7 = fig.add_subplot(gs[3, :2])
            ax7.scatter(self.recon_errors[self.y_true==0], self.if_scores_ae[self.y_true==0],
                       alpha=0.5, label='Inlier', color='green', s=20)
            ax7.scatter(self.recon_errors[self.y_true==1], self.if_scores_ae[self.y_true==1],
                       alpha=0.5, label='Outlier', color='red', s=20)
            ax7.set_xlabel('Reconstruction Error')
            ax7.set_ylabel('IF Anomaly Score')
            ax7.set_title('AE: Reconstruction Error vs IF Score')
            ax7.legend()

            # 5. Score distributions
            ax8 = fig.add_subplot(gs[3, 2:])
            if self.if_scores_umap is not None:
                ax8.hist(self.if_scores_umap[self.y_true==0], bins=30, alpha=0.4, 
                        label='UMAP Inlier', color='green')
                ax8.hist(self.if_scores_umap[self.y_true==1], bins=30, alpha=0.4,
                        label='UMAP Outlier', color='red')
            ax8.hist(self.if_scores_ae[self.y_true==0], bins=30, alpha=0.4,
                    label='AE Inlier', color='lime', linestyle='--')
            ax8.hist(self.if_scores_ae[self.y_true==1], bins=30, alpha=0.4,
                    label='AE Outlier', color='darkred', linestyle='--')
            ax8.set_title('Isolation Forest Score Distributions')
            ax8.legend()

        plt.suptitle(f'DR Diagnostic Dashboard: {self.name}', fontsize=16, fontweight='bold', y=0.98)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved visualization to {save_path}")

        return fig


# =============================================================================
# 10. BATCH COMPARISON ACROSS DATASETS
# =============================================================================

def compare_datasets(diagnostics_list):
    """
    Compare multiple datasets to identify what predicts UMAP vs AE success.

    diagnostics_list: list of DRDiagnostics objects that have already run .run_all()
    """
    rows = []
    for diag in diagnostics_list:
        r = {
            'dataset': diag.name,
            'n_samples': diag.results['complexity']['n_samples'],
            'n_features': diag.results['complexity']['n_features'],
            'latent_dim': diag.results['complexity']['latent_dim'],
            'outlier_ratio': diag.results['complexity']['outlier_ratio'],
            'eff_dim_90': diag.results['complexity']['eff_dim_90'],
            'dim_reduction_ratio': diag.results['complexity']['dim_reduction_ratio'],
            'latent_to_effdim': diag.results['complexity']['latent_to_effdim_ratio'],
            'has_manifold': diag.results['manifold_test']['has_manifold'],
            'real_lid': diag.results['manifold_test']['real_lid_mean'],
            'umap_knn_pres': diag.results.get('knn_pres_umap', np.nan),
            'ae_knn_pres': diag.results.get('knn_pres_ae', np.nan),
            'umap_trust': diag.results.get('trust_umap', np.nan),
            'ae_trust': diag.results.get('trust_ae', np.nan),
            'umap_lid': np.nanmean(diag.results.get('lid_umap', [np.nan])),
            'ae_lid': np.nanmean(diag.results.get('lid_ae', [np.nan])),
            'umap_collapse': diag.results['collapse']['UMAP']['collapsed'],
            'ae_collapse': diag.results['collapse']['AE']['collapsed'],
            'umap_separation': diag.results['collapse']['UMAP']['separation_ratio'],
            'ae_separation': diag.results['collapse']['AE']['separation_ratio'],
        }
        # Add outlier submanifold info
        umap_sub = diag.results.get('submanifold_umap', {})
        ae_sub = diag.results.get('submanifold_ae', {})
        r['umap_outliers_cluster'] = umap_sub.get('outliers_form_submanifold', False)
        r['ae_outliers_cluster'] = ae_sub.get('outliers_form_submanifold', False)
        r['umap_clustering_ratio'] = umap_sub.get('clustering_ratio', np.nan)
        r['ae_clustering_ratio'] = ae_sub.get('clustering_ratio', np.nan)

        rows.append(r)

    df = pd.DataFrame(rows)

    print("\n" + "="*70)
    print("  CROSS-DATASET COMPARISON SUMMARY")
    print("="*70)
    print(df.to_string(index=False))

    # Correlation hints
    print("\n" + "="*70)
    print("  PREDICTIVE PATTERNS (What predicts UMAP vs AE success?)")
    print("="*70)
    print(f"  High dim_reduction_ratio  → UMAP better? (check correlation)")
    print(f"  has_manifold=True         → UMAP better? (manifold structure)")
    print(f"  umap_collapse=True        → AE better? (UMAP collapsed clusters)")
    print(f"  umap_outliers_cluster=True→ AE better? (outliers swallowed)")
    print(f"  ae_separation > umap_sep  → AE better? (AE preserves clusters)")

    return df


# =============================================================================
# EXAMPLE USAGE
# =============================================================================
"""
# After running your experiments, load your data:

from dr_diagnostics import DRDiagnostics, compare_datasets

# For each dataset:
diag_musk = DRDiagnostics(
    X_orig=X_musk_original,
    X_umap=X_musk_umap,
    X_ae=X_musk_ae,
    y_true=y_musk,
    reconstruction_errors=musk_recon_errors,
    if_scores_umap=musk_if_scores_umap,
    if_scores_ae=musk_if_scores_ae,
    dataset_name="MUSK"
)
results_musk = diag_musk.run_all()
diag_musk.visualize(save_path="musk_diagnostics.png")

# Repeat for all datasets, then compare:
all_diags = [diag_musk, diag_arr, diag_speech, diag_opt, diag_cluto]
df_comparison = compare_datasets(all_diags)

# Save comparison table:
df_comparison.to_csv("dr_comparison_summary.csv", index=False)
"""

if __name__ == "__main__":
    print("DR Diagnostics module loaded. Import and use DRDiagnostics class.")