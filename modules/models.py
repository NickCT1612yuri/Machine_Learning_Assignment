"""Classical heads for stored features and reproducible initialisation."""
import random

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .config import SEED


def seed_everything(seed: int = SEED):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True  # request deterministic cuDNN algorithms
    torch.backends.cudnn.benchmark = False


def make_classifier(name: str, param: float, scale: bool = False):
    """name in {'nb', 'logreg', 'svm'}; param is NB alpha or the C of LogReg/SVM."""
    if name == "nb":
        model = MultinomialNB(alpha=param)
    elif name == "logreg":
        model = LogisticRegression(C=param, max_iter=2000, random_state=SEED)
    elif name == "svm":
        model = LinearSVC(C=param, max_iter=5000, random_state=SEED)
    else:
        raise ValueError(f'Unsupported classifier: {name}')
    return make_pipeline(StandardScaler(), model) if scale else model


def predict_proba(model, X, n_classes):
    """Class probabilities aligned to all label ids, or None for LinearSVC (no probabilities)."""
    if not hasattr(model, "predict_proba"):
        return None
    proba = np.zeros((X.shape[0], n_classes))
    proba[:, model.classes_] = model.predict_proba(X)
    return proba
