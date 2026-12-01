"""
Baseline Gradient Boosted Decision Tree model for variant pathogenicity prediction.
Uses Scikit-learn's HistGradientBoostingClassifier trained on k-mer and mutation delta features.
"""

from sklearn.ensemble import HistGradientBoostingClassifier


class BaselineGradientBoosting:
    """
    Gradient Boosted Decision Tree classifier using HistGradientBoostingClassifier.
    Trains on k-mer counts and mutation delta features.
    """

    def __init__(self, max_iter=100, learning_rate=0.1, max_depth=5, random_state=42, verbose=0):
        self.model = HistGradientBoostingClassifier(
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=random_state,
            verbose=verbose,
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        """Returns array of shape (n_samples, 2): [P(Benign), P(Pathogenic)]"""
        return self.model.predict_proba(X)
