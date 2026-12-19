"""Temperature scaling of base predictions, fitted on validation only."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax


def fit_temperature(probs, labels):
    if len(labels) < 30 or len(np.unique(labels)) < 2:
        return 1.0
    scores = np.log(np.clip(probs.astype(float), 1e-12, 1))
    true = scores[np.arange(len(labels)), labels]

    def loss(temperature):
        return np.mean(logsumexp(scores / temperature, axis=1) - true / temperature)

    result = minimize_scalar(loss, bounds=(0.05, 10.0), method='bounded')
    return float(result.x) if result.success and result.fun < loss(1.0) else 1.0


def scale(probs, temperature):
    if temperature == 1.0:
        return probs
    return softmax(np.log(np.clip(probs, 1e-12, 1)) / temperature, axis=1)
