import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score


class IsolationForestEvaluator:
    """
    Fits an Isolation Forest on a reduced representation and returns
    evaluation metrics (ROC-AUC, Average Precision, F1).

    Higher anomaly_score = more anomalous (IF decision_function is negated).
    """

    def __init__(self, max_samples: int = 256, random_state: int = 42):
        self.max_samples = max_samples
        self.random_state = random_state

    def evaluate(
        self,
        X_reduced: np.ndarray,
        y_true: np.ndarray,
        n_estimators: int,
        contamination: float,
    ) -> dict:
        """Fit IF and return a metrics dict."""
        clf = IsolationForest(
            n_estimators=int(n_estimators),
            contamination=contamination,
            max_samples=int(self.max_samples),
            random_state=self.random_state,
            n_jobs=-1,
        )
        clf.fit(X_reduced)

        scores = -clf.decision_function(X_reduced)  # higher = more anomalous
        preds = (clf.predict(X_reduced) == -1).astype(int)

        return {
            'roc_auc': roc_auc_score(y_true, scores),
            'average_precision': average_precision_score(y_true, scores),
            'f1_score': f1_score(y_true, preds, zero_division=0),
            'scores': scores,
            'preds': preds,
        }