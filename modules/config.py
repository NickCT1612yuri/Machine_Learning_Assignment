"""Fixed Banking77 data provenance and classical search settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
VAL_FRACTION = 0.15
DATASETS = {
    "banking77": dict(hf_id="mteb/banking77", train_cap=None, test_cap=None, max_len=64),
}
QUICK_CAPS = (1500, 600)
TFIDF_PARAMS = dict(min_df=2, sublinear_tf=True)
CLASSIFIER_GRID = {
    "nb": (0.01, 0.03, 0.1, 0.3, 1, 3),
    "logreg": (1, 4, 16, 64),
    "svm": (0.1, 0.3, 1, 3),
}
BGE_MODEL = "BAAI/bge-small-en-v1.5"
BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
DATASET_REVISION = "18072d2685ea682290f7b8924d94c62acc19c0b2"
N_BOOTSTRAP = 1000
