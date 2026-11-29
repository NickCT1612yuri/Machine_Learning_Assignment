"""Banking77 feature searches, persisted models, and held-out evaluation."""
import hashlib
import itertools
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import FeatureUnion

from .config import BGE_MODEL, BGE_REVISION, CLASSIFIER_GRID, DATASET_REVISION
from .data import SPLITS, load_corpus, run_eda
from .evaluation import bootstrap_f1, scores, top_confusions
from .features import encode_bge, feature_file, load_dense, load_sparse, make_vectorizer, save_dense, save_sparse
from .models import make_classifier, predict_proba


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')


def selection_key(row):
    return row['accuracy'], row['f1_macro']


def vectorizer(config):
    word = make_vectorizer(config['tokenizer'], config['stop_words'], config['max_ngram'])
    char = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, config['char_max']),
                           min_df=2, sublinear_tf=True, dtype=np.float32)
    if config['representation'] == 'word':
        return word
    if config['representation'] == 'char':
        return char
    return FeatureUnion([('word', word), ('char', char)])


def representation_grid(tokenizers=('regex', 'whitespace'), stops=(False, True)):
    for representation in ('word', 'word_char'):
        for tok, stop, ngram in itertools.product(tokenizers, stops, (1, 2)):
            yield dict(representation=representation, tokenizer=tok, stop_words=stop,
                       max_ngram=ngram, char_max=5)
    for char_max in (5, 6):
        yield dict(representation='char', tokenizer='regex', stop_words=False,
                   max_ngram=1, char_max=char_max)


def save_split_files(corpus, folder):
    """Labels (y_*.npy, labels.json) and the text of every row (splits.csv) next to the feature files."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for split in SPLITS:
        np.save(folder / f'y_{split}.npy', corpus.y[split])
        for i, (text, label) in enumerate(zip(corpus.text[split], corpus.y[split])):
            records.append(dict(split=split, row=i, text=text, label=int(label),
                                text_sha256=hashlib.sha256(text.encode()).hexdigest()))
    pd.DataFrame(records).to_csv(folder / 'splits.csv', index=False)
    write_json(folder / 'labels.json', corpus.labels)


def prepare(output, quick=False):
    output = Path(output)
    for folder in ('features', 'models', 'reports/results', 'reports/figures'):
        (output / folder).mkdir(parents=True, exist_ok=True)
    corpus = load_corpus('banking77', quick)
    stats = run_eda(corpus, output / 'reports/figures')
    write_json(output / 'reports/results/eda.json', stats)
    save_split_files(corpus, output / 'features')
    return corpus


def baseline_search(corpus, output, padding='dynamic', batch_size=64,
                    tokenizers=('regex', 'whitespace'), stops=(False, True),
                    classifiers=('nb', 'logreg', 'svm'),
                    representations=('word','char','word_char'), use_bge=True):
    output = Path(output)
    rows, winners = [], {}
    for config in representation_grid(tokenizers, stops):
        if config['representation'] not in representations:
            continue
        started = time.perf_counter()
        vec = vectorizer(config)
        fit = vec.fit_transform(corpus.text['fit'])
        val = vec.transform(corpus.text['val'])
        extraction_seconds = time.perf_counter() - started
        for clf in classifiers:
            name = config['representation'] + '_' + clf
            for param in CLASSIFIER_GRID[clf]:
                started = time.perf_counter()
                model = make_classifier(clf, param).fit(fit, corpus.y['fit'])
                fit_seconds = time.perf_counter() - started
                metrics = scores(corpus.y['val'], model.predict(val))
                row = dict(family=name, **config, classifier=clf, param=param,
                           dimensions=fit.shape[1], extraction_seconds=extraction_seconds,
                           fit_seconds=fit_seconds, **metrics)
                rows.append(row)
                if name not in winners or selection_key(row) > selection_key(winners[name]):
                    winners[name] = row
        print('searched', config, fit.shape, flush=True)
        pd.DataFrame(rows).to_csv(output / 'reports/results/validation.csv', index=False)
    written = set()
    for name, selected in winners.items():
        vec = vectorizer(selected)
        path = output / 'features' / feature_file(selected)
        if path not in written:  # families with the same selected features share one feature and vectorizer file
            matrices = {'fit': vec.fit_transform(corpus.text['fit'])}
            matrices.update({s: vec.transform(corpus.text[s]) for s in ('val', 'test')})
            save_sparse(path, matrices, corpus.y)
            joblib.dump(vec, output / 'models' / path.with_suffix('.joblib').name, compress=3)
            written.add(path)
        matrices = load_sparse(path)
        model = make_classifier(selected['classifier'], selected['param']).fit(matrices['fit'], corpus.y['fit'])
        joblib.dump(model, output / 'models' / f'{name}.joblib', compress=3)
    if use_bge:
        print('Encoding frozen BGE', flush=True)
        started = time.perf_counter()
        embeddings = encode_bge(corpus.text, corpus.max_len, padding, batch_size)
        extraction_seconds = time.perf_counter() - started
        save_dense(output / 'features', embeddings)
        embeddings = load_dense(output / 'features')
        dense_rows, dense_winners = search_bge(corpus, output, embeddings, extraction_seconds)
        rows.extend(dense_rows)
        winners.update(dense_winners)
    pd.DataFrame(rows).to_csv(output / 'reports/results/validation.csv', index=False)
    write_json(output / 'reports/results/selected.json', winners)
    write_json(output / 'reports/results/run.json', dict(
        dataset='mteb/banking77', dataset_revision=DATASET_REVISION, seed=42, quick=len(corpus.y['fit'])<2000,
        model=BGE_MODEL, model_revision=BGE_REVISION, padding=padding, max_length=corpus.max_len,
        selection='validation Accuracy, then Macro-F1', python=platform.python_version(),
        packages={p: version(p) for p in ('numpy','pandas','scipy','scikit-learn','torch','transformers','datasets','h5py','matplotlib')},
        counts={s: len(corpus.y[s]) for s in SPLITS}, quality=corpus.quality,
    ))
    return winners


def search_bge(corpus, output, embeddings, extraction_seconds=float('nan')):
    """Search C ranges adjusted to the feature scale; persist validation winners."""
    rows, winners = [], {}
    for clf, scale in itertools.product(('logreg','svm'),(False,True)):
        params=(0.003,0.03,0.3,3,30) if not scale else (0.0003,0.003,0.03)
        if scale and clf=='logreg':
            params=(*params,0.3)
        for param in params:
            name='bge_'+clf
            started=time.perf_counter()
            model=make_classifier(clf,param,scale=scale).fit(embeddings['fit'],corpus.y['fit'])
            fit_seconds=time.perf_counter()-started
            row=dict(family=name,representation='bge',classifier=clf,scale=scale,param=param,
                     dimensions=384,extraction_seconds=extraction_seconds,fit_seconds=fit_seconds,
                     **scores(corpus.y['val'],model.predict(embeddings['val'])))
            rows.append(row)
            print('BGE head',clf,'scale',scale,'C',param,'val Accuracy',row['accuracy'],'seconds',fit_seconds,flush=True)
            if name not in winners or selection_key(row)>selection_key(winners[name]):
                winners[name]=row
                joblib.dump(model,output/'models'/f'{name}.joblib',compress=3)
    return rows,winners


def evaluate(corpus, output, neural_directory=None):
    output = Path(output)
    selected = json.loads((output / 'reports/results/selected.json').read_text())
    pred, prob, times = {}, {}, {}
    dense = load_dense(output / 'features') if any(n.startswith('bge_') for n in selected) else None
    for name in selected:
        model = joblib.load(output / 'models' / f'{name}.joblib')
        if name.startswith('bge_'):
            x = dense['test']
        else:
            x = load_sparse(output / 'features' / feature_file(selected[name]))['test']
        started = time.perf_counter()
        pred[name] = model.predict(x)
        times[name] = time.perf_counter() - started
        prob[name] = predict_proba(model, x, len(corpus.labels))
    if neural_directory:
        from .finetune import evaluate_candidate
        started = time.perf_counter()
        prob['finetuned_bge'] = evaluate_candidate(corpus, neural_directory)
        neural_check=json.loads((Path(neural_directory)/'checkpoint_check.json').read_text())
        times['finetuned_bge'] = neural_check['test_forward_seconds']
        pred['finetuned_bge'] = prob['finetuned_bge'].argmax(1)
        neural = json.loads((Path(neural_directory) / 'selection.json').read_text())
        selected['finetuned_bge'] = dict(accuracy=neural['validation_accuracy'], f1_macro=neural['validation_f1'])
    report = output / 'reports/results'
    draws = bootstrap_f1(corpus.y['test'], pred)
    rows, per_intent, probabilities = [], [], {}
    for name, p in pred.items():
        rows.append(dict(family=name, validation_accuracy=selected[name]['accuracy'],
                         validation_f1=selected[name]['f1_macro'],
                         **scores(corpus.y['test'], p, prob[name]),
                         f1_ci_low=np.percentile(draws[name],2.5), f1_ci_high=np.percentile(draws[name],97.5),
                         test_prediction_seconds=times[name],
                         timing_scope='encoder_and_head_forward' if name=='finetuned_bge' else 'classifier_on_saved_features'))
        cr = classification_report(corpus.y['test'], p, labels=np.arange(len(corpus.labels)),
                                   target_names=corpus.labels, output_dict=True, zero_division=0)
        per_intent.append(pd.DataFrame(cr).T.rename_axis('intent').reset_index())
        per_intent[-1].insert(0, 'family', name)
        if prob[name] is not None:
            probabilities[name] = prob[name]
    pd.concat(per_intent).to_csv(report / 'per_intent.csv', index=False)
    np.savez_compressed(report / 'probabilities.npz', **probabilities)
    result = pd.DataFrame(rows)
    result.to_csv(report / 'test_results.csv', index=False)
    winner = max(selected, key=lambda n: selection_key(selected[n]))
    pd.DataFrame([dict(reference=winner, other=n, delta_mean=float((draws[winner]-draws[n]).mean()),
                       ci_low=float(np.percentile(draws[winner]-draws[n],2.5)),
                       ci_high=float(np.percentile(draws[winner]-draws[n],97.5))) for n in pred if n!=winner]).to_csv(report/'paired.csv',index=False)
    pd.DataFrame(dict(text=corpus.text['test'], true=[corpus.labels[i] for i in corpus.y['test']],
                      **{n:[corpus.labels[i] for i in p] for n,p in pred.items()})).to_csv(report/'predictions.csv',index=False)
    ref = pred[winner]
    top_confusions(corpus.y['test'], ref, corpus.labels, k=20).to_csv(report/'top_confusions.csv',index=False)
    fig, ax = plt.subplots(figsize=(9,8))
    cm = confusion_matrix(corpus.y['test'],ref,labels=np.arange(len(corpus.labels)))
    im = ax.imshow(cm, cmap='Greys')
    ax.set(xlabel='Predicted intent ID',ylabel='True intent ID',title=f'Banking77: {winner}')
    fig.colorbar(im,ax=ax)
    fig.tight_layout()
    fig.savefig(output/'reports/figures/confusion.png',dpi=180)
    plt.close(fig)
    print(result[['family','validation_accuracy','accuracy','f1_macro']].to_string(index=False),flush=True)
    return result
