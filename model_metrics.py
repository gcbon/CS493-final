"""Custom scoring functions shared by the train_*.py scripts."""
from sklearn.metrics import r2_score


def brier_skill_score(estimator, X, y):
    """Classifier analogue of R²: the share of the 0/1 target's variance explained
    by the predicted probabilities, 1 - Brier / Brier(predicting the mean).
    Usable directly as a `scoring` entry in cross_validate."""
    return r2_score(y, estimator.predict_proba(X)[:, 1])
