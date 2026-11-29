"""Regenerate the report's supplementary EDA and CPU inference measurements."""
import argparse
import csv
import hashlib
import json
import os
import platform
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

import joblib
import numpy as np
import pyarrow as pa
import torch
from threadpoolctl import threadpool_limits
from transformers import AutoConfig, AutoModel, AutoTokenizer

from modules.config import BGE_MODEL, BGE_REVISION, DATASET_REVISION, ROOT
from modules.data import clean_text, has_negation, tokenize
from modules.experiment import write_json as save_json
from modules.finetune import IntentTransformer
from modules.cross_dataset import DATASETS, load_external

RESULTS = ROOT / "reports/results"
THREADS = 4
BATCH_SIZE = 32
TOKEN_BUDGET = 64


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_json(key, data):
    """Store one supplementary measurement under its key in supplementary.json."""
    path = RESULTS / "supplementary.json"
    content = read_json(path) if path.exists() else {}
    content[key] = data
    save_json(path, content)


def record_data(cache, tokenizer, banking_rows):
    banking = {split: [row for row in banking_rows if row["split"] == split]
               for split in ("fit", "val", "test")}
    corpora = {"Banking77": {split: [row["text"] for row in rows] for split, rows in banking.items()}}
    counts = {"Banking77": list(Counter(row["label"] for row in banking["fit"]).values())}
    for name, title in (("ag_news", "AG News"), ("rotten_tomatoes", "Rotten Tomatoes")):
        meta = read_json(RESULTS / "cross_dataset_full" / f"{name}_run.json")
        corpus = load_external(name, meta["fit_cap"], cache)
        pairs = list(zip(corpus.text["test"], corpus.y["test"].tolist()))
        digest = hashlib.sha256(json.dumps(pairs, ensure_ascii=False).encode()).hexdigest()
        assert corpus.training_fingerprint() == meta["fit_validation_sha256"]
        assert digest == meta["test_sha256"] and DATASETS[name][1] == meta["dataset_revision"]
        corpora[title] = corpus.text
        counts[title] = np.bincount(corpus.y["fit"]).tolist()

    output = {}
    for title, splits in corpora.items():
        test = splits["test"]
        words = [len(tokenize(text)) for text in test]
        tokens = tokenizer(test, truncation=False, return_length=True, verbose=False)["length"]
        output[title] = {
            "splits": {name: len(rows) for name, rows in splits.items()},
            "labels": len(counts[title]),
            "fit_per_class": [min(counts[title]), max(counts[title])],
            "test_words": [float(median(words)), float(np.percentile(words, 95))],
            "test_bge_tokens": [float(median(tokens)), float(np.percentile(tokens, 95))],
            "test_over_budget": sum(n > TOKEN_BUDGET for n in tokens),
        }
    write_json("dataset_eda", output)

    fit = corpora["Banking77"]["fit"]
    if cache:
        path = cache / "datasets/mteb___banking77/default/0.0.0" / DATASET_REVISION / "banking77-train.arrow"
        with pa.memory_map(str(path)) as stream:
            raw = pa.ipc.open_stream(stream).read_all()["text"].to_pylist()
    else:
        from datasets import load_dataset
        raw = load_dataset("mteb/banking77", revision=DATASET_REVISION, split="train")["text"]
    test_text = set(corpora["Banking77"]["test"])
    overlap = next(text for text in map(clean_text, raw) if text in test_text)
    write_json("eda_examples", {
        "Typical fit query": next(text for text in fit if len(tokenize(text)) == 10),
        "Longest fit query": max(fit, key=lambda text: len(tokenize(text))),
        "Negation marker": next(text for text in fit if has_negation(text) and len(tokenize(text)) <= 12),
        "Removed train/test overlap": overlap,
    })


def batches(tokenizer, texts, padding):
    for start in range(0, len(texts), BATCH_SIZE):
        yield tokenizer(texts[start:start+BATCH_SIZE], padding=padding,
                        truncation=True, max_length=TOKEN_BUDGET, return_tensors="pt")


def measure_latency(tokenizer, texts):
    models = ROOT / "models"
    lexical_vectorizer = joblib.load(models / "tfidf_word_char_regex_keep_1-2_3-5.joblib")
    lexical = joblib.load(models / "word_char_svm.joblib")
    frozen_head = joblib.load(models / "bge_svm.joblib")
    frozen = AutoModel.from_pretrained(BGE_MODEL, revision=BGE_REVISION).eval()
    selection = read_json(RESULTS / "neural_selection.json")
    checkpoint = ROOT / selection["directory"]
    neural = IntentTransformer(BGE_MODEL, len(read_json(ROOT / "features/labels.json")),
                               config=AutoConfig.from_pretrained(checkpoint / "encoder_config"),
                               normalize_cls=selection["settings"]["normalize_cls"])
    neural.load_state_dict(torch.load(checkpoint / "best.pt", map_location="cpu", weights_only=True))
    neural.eval()
    neural_tokenizer = AutoTokenizer.from_pretrained(checkpoint / "tokenizer")

    def measure(name, extract, predict):
        predict(extract(texts[:BATCH_SIZE]))
        start = perf_counter()
        features = extract(texts)
        middle = perf_counter()
        predicted = predict(features)
        end = perf_counter()
        assert len(predicted) == len(texts)
        return {"model": name, "representation_s": middle-start, "prediction_s": end-middle,
                "total_s": end-start}

    def frozen_features(rows):
        return torch.cat([
            torch.nn.functional.normalize(frozen(**batch).last_hidden_state[:, 0], dim=1)
            for batch in batches(tokenizer, rows, "longest")
        ]).numpy()

    def neural_features(rows):
        return list(batches(neural_tokenizer, rows, "max_length"))

    def neural_predict(encoded):
        return torch.cat([neural(batch).argmax(1) for batch in encoded])

    with torch.inference_mode(), threadpool_limits(limits=THREADS):
        timings = [
            measure("Hybrid TF-IDF + SVM", lexical_vectorizer.transform, lexical.predict),
            measure("Frozen BGE + SVM", frozen_features, frozen_head.predict),
            measure("Fine-tuned BGE", neural_features, neural_predict),
        ]
    write_json("cpu_latency", {"n_test": len(texts), "device": "CPU",
                                   "platform": platform.platform(), "threads": THREADS,
                                   "batch_size": BATCH_SIZE, "runs": timings})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path)
    args = parser.parse_args(argv)
    if args.cache_root:
        os.environ["HF_HOME"] = str(args.cache_root.resolve())
        os.environ["HF_HUB_OFFLINE"] = "1"
    tokenizer = AutoTokenizer.from_pretrained(BGE_MODEL, revision=BGE_REVISION,
                                              cache_dir=args.cache_root / "hub" if args.cache_root else None)
    rows = read_rows(ROOT / "features/splits.csv")
    record_data(args.cache_root, tokenizer, rows)
    torch.set_num_threads(THREADS)
    measure_latency(tokenizer, [row["text"] for row in rows if row["split"] == "test"])


if __name__ == "__main__":
    main()
