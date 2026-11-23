"""Reapply the Banking77 model families with a fixed external-domain fit budget."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from modules.config import BGE_MODEL, BGE_REVISION, SEED
from modules.data import Corpus, _stratified_cap, clean_text, tokenize
from modules.evaluation import scores
from modules.experiment import vectorizer
from modules.models import make_classifier


DATASETS = {
    'ag_news': ('fancyzhx/ag_news', 'eb185aade064a813bc0b7f42de02595523103ca4'),
    'rotten_tomatoes': ('cornell-movie-review-data/rotten_tomatoes', 'aa13bc287fa6fcab6daf52f0dfb9994269ffea28'),
}
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'reports/results'


def read_split(raw, name):
    items = [(clean_text(text), int(label)) for text, label in zip(raw[name]['text'], raw[name]['label']) if text]
    items = [(text, label) for text, label in items if text]
    return [text for text, _ in items], np.array([label for _, label in items], dtype=np.int64)


def load_external(name, fit_cap, cache_root):
    dataset_id, revision = DATASETS[name]
    if cache_root:
        directory = cache_root/'datasets'/dataset_id.replace('/', '___')/'default'/'0.0.0'/revision
        raw = {}
        for filename in sorted(directory.glob(f'{name}-*.arrow')):
            split = filename.stem[len(name)+1:]
            with pa.memory_map(str(filename)) as stream:
                raw[split] = pa.ipc.open_stream(stream).read_all().to_pydict()
        labels = json.loads((directory/'dataset_info.json').read_text(encoding='utf-8'))['features']['label']['names']
    else:
        from datasets import load_dataset

        raw = load_dataset(dataset_id, revision=revision)
        labels = raw['train'].features['label'].names
    fit, y_fit = read_split(raw, 'train')
    test, y_test = read_split(raw, 'test')
    if 'validation' in raw:
        val, y_val = read_split(raw, 'validation')
    else:
        fit_idx, val_idx = train_test_split(np.arange(len(fit)), test_size=1000,
                                            stratify=y_fit, random_state=SEED)
        val, y_val = [fit[i] for i in val_idx], y_fit[val_idx]
        fit, y_fit = [fit[i] for i in fit_idx], y_fit[fit_idx]
    test_set = set(test)
    val_idx = [i for i, text in enumerate(val) if text not in test_set]
    val, y_val = [val[i] for i in val_idx], y_val[val_idx]
    excluded = test_set | set(val)
    fit_idx = [i for i, text in enumerate(fit) if text not in excluded]
    fit, y_fit = _stratified_cap([fit[i] for i in fit_idx], y_fit[fit_idx], fit_cap)
    text = dict(fit=fit, val=val, test=test)
    labels_by_split = dict(fit=y_fit, val=y_val, test=y_test)
    return Corpus(name, text, labels_by_split, labels, 64)


def run_dataset(name, fit_cap, epochs, output, chosen, cache_root, include_bge):
    corpus = load_external(name, fit_cap, cache_root)
    print(name, {split: len(y) for split, y in corpus.y.items()}, flush=True)
    records = []
    predictions = {'label': corpus.y['test']}

    def add(family, prediction):
        metrics = scores(corpus.y['test'], prediction)
        records.append(dict(dataset=name, family=family, classes=len(corpus.labels),
                            n_fit=len(corpus.y['fit']), n_val=len(corpus.y['val']), n_test=len(corpus.y['test']),
                            **{k: metrics[k] for k in ('accuracy','precision_macro','recall_macro','f1_macro')}))
        predictions[family] = prediction
        print(name, family, records[-1]['accuracy'], records[-1]['f1_macro'], flush=True)

    for family in ('word_char_nb', 'word_char_logreg', 'word_char_svm'):
        config = chosen[family]
        vec = vectorizer(config)
        fit_features = vec.fit_transform(corpus.text['fit'])
        model = make_classifier(config['classifier'], config['param']).fit(fit_features, corpus.y['fit'])
        add(family, model.predict(vec.transform(corpus.text['test'])))

    candidate = None
    if include_bge:
        candidate = run_bge(corpus, chosen, epochs, output, add)

    pd.DataFrame(records).to_csv(output/f'{name}_metrics.csv', index=False)
    pd.DataFrame(predictions).to_csv(output/f'{name}_predictions.csv', index=False)
    dataset_id, revision = DATASETS[name]
    info = dict(dataset=dataset_id, dataset_revision=revision, seed=SEED, fit_cap=fit_cap,
                official_test=True, validation='official' if name == 'rotten_tomatoes' else '1000 stratified train rows',
                fit_validation_sha256=corpus.training_fingerprint(), bge_revision=BGE_REVISION if candidate else None,
                block_params={k: chosen[k] for k in predictions if k in chosen},
                mean_fit_words=float(np.mean([len(tokenize(t)) for t in corpus.text['fit']])))
    if candidate:
        info['fine_tuning'] = dict(lr=1e-5, max_epochs=epochs, best_epoch=candidate['best_epoch'],
                                   batch_size=32, token_budget=64)
    (output/f'{name}_run.json').write_text(pd.Series(info).to_json(indent=2), encoding='utf-8')
    return records


def run_bge(corpus, chosen, epochs, output, add):
    import tempfile

    import joblib
    import torch

    from modules.features import encode_bge, load_dense, save_dense
    from modules.finetune import evaluate_candidate, train_candidate

    torch.set_num_threads(4)
    name = corpus.name
    with tempfile.TemporaryDirectory(prefix='banking77-cross-') as folder:
        cache = Path(folder)
        print(name, 'encoding frozen features', flush=True)
        save_dense(cache, encode_bge(corpus.text, corpus.max_len, 'dynamic', 32))
        features = load_dense(cache)
        initial_head = cache / 'head.joblib'
        for family in ('bge_logreg', 'bge_svm'):
            cfg = chosen[family]
            head = make_classifier(cfg['classifier'], cfg['param'], scale=cfg['scale'])
            head.fit(features['fit'], corpus.y['fit'])
            if family == 'bge_logreg':
                joblib.dump(head, initial_head)
            add(family, head.predict(features['test']))
        checkpoint = cache / 'warm'
        candidate = train_candidate(corpus, checkpoint, BGE_MODEL, lr=1e-5, epochs=epochs,
                                    batch_size=32, max_len=64, initial_head=initial_head)
        add('finetuned_bge', evaluate_candidate(corpus, checkpoint).argmax(axis=1))
        pd.read_csv(checkpoint/'history.csv').to_csv(output/f'{name}_history.csv', index=False)

    return candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-cap', type=int, default=2000)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--cache-root', type=Path, help='Use a local Hugging Face cache')
    parser.add_argument('--include-bge', action='store_true', help='Also run frozen BGE and neural fine-tuning')
    args = parser.parse_args()
    if args.fit_cap < 8 or args.epochs < 1:
        parser.error('Use --fit-cap >= 8 and --epochs >= 1')
    if args.cache_root:
        os.environ['HF_HOME'] = str(args.cache_root.resolve())
        os.environ['HF_HUB_OFFLINE'] = '1'
    output = args.output or RESULTS/('cross_dataset_full' if args.include_bge else 'cross_dataset')
    output.mkdir(parents=True, exist_ok=True)
    selected = json.loads((RESULTS/'selected.json').read_text())
    started = time.perf_counter()
    records = []
    for name in DATASETS:
        with threadpool_limits(limits=4):
            records.extend(run_dataset(name, args.fit_cap, args.epochs, output, selected,
                                       args.cache_root, args.include_bge))
    pd.DataFrame(records).to_csv(output/'comparison.csv', index=False)
    print('Completed external-domain comparison in', round(time.perf_counter()-started), 'seconds', flush=True)


if __name__ == '__main__':
    main()
