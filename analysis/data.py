import os
import pickle
import numpy as np
import scipy.io as sio
from sklearn.preprocessing import MinMaxScaler


class DataManager:
    """
    Handles loading, generating, and preprocessing all datasets.

    Responsibilities
    ----------------
    - Load ODDS .mat files (supports both MATLAB v5 and v7.3/HDF5 formats)
    - Synthesise the Cluto t4.8k dataset
    - Apply MinMax scaling and NaN imputation
    - Expose a clean dict of dataset records
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.datasets: dict = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_all(self) -> dict:
        """Load every dataset defined in cfg['datasets'] and return the dict."""
        for name, dcfg in self.cfg['datasets'].items():
            print(f"Loading: {name} ...")
            if name == 'cluto_t4_8k':
                X, y = self._generate_cluto_t4_8k(
                    random_state=self.cfg['hyperopt']['random_state']
                )
            else:
                fpath = dcfg['path']
                if not os.path.exists(fpath):
                    print(f"  ⚠ File not found: {fpath}. Please download from ODDS.")
                    continue
                X, y = self._load_odds_mat(fpath)

            contamination = float(np.clip(dcfg['outlier_pct'], 0.001, 0.499))
            self.datasets[name] = {
                'X': X,
                'y': y,
                'contamination': contamination,
                'n_samples': X.shape[0],
                'n_features': X.shape[1],
                'outlier_pct': contamination,
                'source': dcfg['source'],
            }
            print(f"  ✓ {name}: {X.shape}, outliers={y.sum()} ({contamination*100:.1f}%)")

        print(f"\nLoaded {len(self.datasets)} datasets.")
        return self.datasets

    def preprocess_all(self) -> None:
        """MinMax-scale every loaded dataset and store result in 'X_scaled'."""
        for name, ds in self.datasets.items():
            ds['X_scaled'] = self._preprocess(ds['X'])
            print(f"{name}: scaled shape = {ds['X_scaled'].shape}")

    def remove(self, name: str) -> None:
        """Drop a dataset by name (e.g. remove cluto after CoD diagnostics)."""
        if name in self.datasets:
            del self.datasets[name]
            print(f"Removed '{name}' from datasets.")

    def save(self, path: str = 'datasets.pkl') -> None:
        """Persist datasets dict to disk."""
        with open(path, 'wb') as f:
            pickle.dump(self.datasets, f)
        print(f"Datasets saved to {path}")

    @staticmethod
    def load_from_pickle(path: str = 'datasets.pkl') -> dict:
        """Restore a previously saved datasets dict."""
        with open(path, 'rb') as f:
            return pickle.load(f)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_odds_mat(filepath: str):
        """
        Load an ODDS .mat file.
        Handles both MATLAB v5 (scipy.io.loadmat) and v7.3 HDF5 format (h5py).
        Returns X (features) and y (labels: 1=outlier, 0=inlier).
        """
        try:
            mat = sio.loadmat(filepath)
            X = mat.get('X', mat.get('data', mat.get('x', None)))
            y = mat.get('y', mat.get('labels', mat.get('label', None)))
            if X is None or y is None:
                raise KeyError(f"Cannot find X/y keys in {filepath}. Keys: {list(mat.keys())}")
            X = np.array(X, dtype=np.float32)
            y = np.array(y, dtype=int).ravel()
        except Exception as e:
            try:
                import h5py
                with h5py.File(filepath, 'r') as f:
                    X = np.array(f['X'], dtype=np.float32).T
                    y = np.array(f['y'], dtype=int).ravel()
            except Exception as e2:
                raise RuntimeError(f"Failed to load {filepath}: {e} | {e2}")
        return X, y

    @staticmethod
    def _generate_cluto_t4_8k(
        n_inliers: int = 7200,
        n_outliers: int = 800,
        n_features: int = 50,
        cluster_count: int = 6,
        cluster_std: float = 0.6,
        random_state: int = 42,
    ):
        """
        Synthetic high-dimensional Cluto-style t4.8k dataset.
        Generates `cluster_count` Gaussian clusters as inliers +
        uniform noise as outliers. Returns X and binary labels y (1=outlier).
        """
        rng = np.random.RandomState(random_state)
        centers = rng.uniform(-10, 10, size=(cluster_count, n_features))
        samples_per_cluster = n_inliers // cluster_count

        inliers = [
            rng.normal(loc=c, scale=cluster_std, size=(samples_per_cluster, n_features))
            for c in centers
        ]
        X_inliers = np.vstack(inliers).astype(np.float32)
        X_outliers = rng.uniform(-15, 15, size=(n_outliers, n_features)).astype(np.float32)

        X = np.vstack([X_inliers, X_outliers])
        y = np.hstack([np.zeros(n_inliers, dtype=int), np.ones(n_outliers, dtype=int)])

        idx = rng.permutation(len(X))
        return X[idx], y[idx]

    @staticmethod
    def _preprocess(X: np.ndarray) -> np.ndarray:
        """MinMax scale to [0, 1]. Replaces NaN with column mean."""
        X = np.nan_to_num(X, nan=np.nanmean(X))
        return MinMaxScaler().fit_transform(X).astype(np.float32)