import numpy as np
import umap
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK

from evaluation import IsolationForestEvaluator


class UMAPOptimiser:
    """
    Jointly optimises UMAP hyperparameters and Isolation Forest n_estimators
    via Hyperopt TPE to maximise ROC-AUC on the reduced representation.
    """

    def __init__(self, cfg: dict, evaluator: IsolationForestEvaluator):
        self.cfg = cfg
        self.evaluator = evaluator

    def _build_space(self, pca_res: dict) -> dict:
        uc  = self.cfg['umap']
        ifc = self.cfg['isolation_forest']
        low, high = pca_res['low'], pca_res['high']

        return {
            'n_components': hp.quniform('n_components', low, high, 1),
            'n_neighbors':  hp.quniform('n_neighbors',
                                        uc['n_neighbors']['low'],
                                        uc['n_neighbors']['high'],
                                        uc['n_neighbors']['q']),
            'min_dist':     hp.choice('min_dist', uc['min_dist']['values']),
            'metric':       hp.choice('metric',   uc['metric']['values']),
            'n_estimators': hp.quniform('n_estimators',
                                        ifc['n_estimators']['low'],
                                        ifc['n_estimators']['high'],
                                        ifc['n_estimators']['q']),
        }

    def optimise(self, ds: dict, pca_res: dict) -> dict:
        """
        Run Hyperopt and return the best params, final metrics, reduced data,
        and Trials object.
        """
        X = ds['X_scaled']
        y = ds['y']
        contamination = ds['contamination']
        uc  = self.cfg['umap']
        ifc = self.cfg['isolation_forest']

        space = self._build_space(pca_res)

        def objective(params):
            try:
                reducer = umap.UMAP(
                    n_components=int(params['n_components']),
                    n_neighbors=int(params['n_neighbors']),
                    min_dist=params['min_dist'],
                    metric=params['metric'],
                    random_state=uc['random_state'],
                    low_memory=True,
                )
                X_reduced = reducer.fit_transform(X)
                metrics = self.evaluator.evaluate(
                    X_reduced, y,
                    n_estimators=int(params['n_estimators']),
                    contamination=contamination,
                )
                loss = -metrics['roc_auc']
            except Exception:
                loss = 0.0
                metrics = {'roc_auc': 0.0, 'average_precision': 0.0, 'f1_score': 0.0}

            return {
                'loss': loss, 'status': STATUS_OK,
                'roc_auc': metrics['roc_auc'],
                'average_precision': metrics['average_precision'],
                'f1_score': metrics['f1_score'],
                'params': params,
            }

        trials = Trials()
        best = fmin(
            fn=objective,
            space=space,
            algo=tpe.suggest,
            max_evals=self.cfg['hyperopt']['max_evals_umap_if'],
            trials=trials,
            rstate=np.random.default_rng(self.cfg['hyperopt']['random_state']),
        )

        # Decode choice indices back to values
        best_params = {
            'n_components': int(best['n_components']),
            'n_neighbors':  int(best['n_neighbors']),
            'min_dist':     uc['min_dist']['values'][best['min_dist']],
            'metric':       uc['metric']['values'][best['metric']],
            'n_estimators': int(best['n_estimators']),
        }

        # Re-fit with best params to recover reduced data
        reducer = umap.UMAP(
            n_components=best_params['n_components'],
            n_neighbors=best_params['n_neighbors'],
            min_dist=best_params['min_dist'],
            metric=best_params['metric'],
            random_state=uc['random_state'],
            low_memory=True,
        )
        X_umap = reducer.fit_transform(X)

        final_metrics = self.evaluator.evaluate(
            X_umap, y,
            n_estimators=best_params['n_estimators'],
            contamination=contamination,
        )

        return {
            'best_params': best_params,
            'metrics': final_metrics,
            'X_reduced': X_umap,
            'trials': trials,
        }

    def optimise_all(self, datasets: dict, pca_results: dict) -> dict:
        """Run optimise() for every dataset and return the results dict."""
        umap_results = {}
        for name, ds in datasets.items():
            print(f"\n{'='*60}")
            print(f"Optimizing UMAP + IF for: {name}")
            print(f"PCA anchor: {pca_results[name]['anchor']}"
                  f"  range: [{pca_results[name]['low']}, {pca_results[name]['high']}]")
            print(f"{'='*60}")

            result = self.optimise(ds, pca_results[name])
            umap_results[name] = result

            p, m = result['best_params'], result['metrics']
            print(f"\nBest params: {p}")
            print(f"ROC-AUC: {m['roc_auc']:.4f} | AP: {m['average_precision']:.4f}"
                  f" | F1: {m['f1_score']:.4f}")

        return umap_results