"""Feature integrity, tokenizer truncation, and controlled validation ablations."""
import hashlib
import json
from pathlib import Path
import h5py
import joblib
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from .config import BGE_MODEL, BGE_REVISION
from .experiment import vectorizer, write_json
from .features import encode_bge, load_sparse
from .models import make_classifier
from .evaluation import scores
from .data import Corpus


def run_diagnostics(corpus, root):
    root = Path(root)
    selected = json.loads((root/'reports/results/selected.json').read_text())
    rows = []
    convergence = []
    for name, cfg in selected.items():
        saved=joblib.load(root/'models'/f'{name}.joblib')
        model=saved['model'] if isinstance(saved,dict) else saved
        validation=np.load(root/'features/bge_val.npy') if name.startswith('bge_') else load_sparse(root/'features'/f'{name}.h5')['val']
        actual=scores(corpus.y['val'],model.predict(validation))
        assert abs(actual['accuracy']-cfg['accuracy'])<1e-12
        assert abs(actual['f1_macro']-cfg['f1_macro'])<1e-12
        if hasattr(model,'steps'):
            model=model.steps[-1][1]
        assert float(model.get_params().get('C',model.get_params().get('alpha')))==float(cfg['param'])
        if hasattr(model,'n_iter_'):
            used=int(np.max(model.n_iter_))
            convergence.append(dict(family=name,iterations=used,max_iter=model.max_iter,reached_limit=used>=model.max_iter))
        if name.startswith('bge_'):
            continue
        matrices = load_sparse(root/'features'/f'{name}.h5')
        with h5py.File(root/'features'/f'{name}.h5') as f:
            for split, matrix in matrices.items():
                assert matrix.shape[0] == len(corpus.y[split])
                np.testing.assert_array_equal(f[split]['y'][:],corpus.y[split])
                assert np.isfinite(matrix.data).all()
        rows.append(dict(artifact=name, status='PASS', dimensions=matrices['fit'].shape[1]))
    for split in ('fit','val','test'):
        x = np.load(root/'features'/f'bge_{split}.npy')
        assert x.shape == (len(corpus.y[split]),384)
        assert np.isfinite(x).all()
        np.testing.assert_allclose(np.linalg.norm(x,axis=1),1,atol=1e-5)
    tokenizer = AutoTokenizer.from_pretrained(BGE_MODEL,revision=BGE_REVISION)
    lengths = np.array([len(ids) for ids in tokenizer(corpus.text['fit'],truncation=False)['input_ids']])
    write_json(root/'reports/results/token_lengths.json',dict(
        mean=float(lengths.mean()),p95=float(np.percentile(lengths,95)),maximum=int(lengths.max()),
        max_length=corpus.max_len, truncated_count=int((lengths>corpus.max_len).sum()),
        truncated_share=float((lengths>corpus.max_len).mean())))
    # Same fixed fit/val texts; attention masks retained for both padding strategies.
    sample = {s:corpus.text[s][:16] for s in ('fit','val','test')}
    dynamic = encode_bge(sample,corpus.max_len,'dynamic',8)
    fixed = encode_bge(sample,corpus.max_len,'fixed',8)
    diff = max(float(np.abs(dynamic[s]-fixed[s]).max()) for s in sample)
    write_json(root/'reports/results/padding_check.json',dict(texts_per_split=16,max_abs_difference=diff))
    # Hold all model and n-gram settings fixed while switching one preprocessing factor.
    anchor = dict(representation='word_char',tokenizer='regex',stop_words=False,max_ngram=2,char_max=5)
    variants = [('anchor',anchor),('remove_stop_words',dict(anchor,stop_words=True)),
                ('whitespace',dict(anchor,tokenizer='whitespace')),('unigrams',dict(anchor,max_ngram=1)),
                ('word_only',dict(anchor,representation='word'))]
    ablation = []
    for name,cfg in variants:
        vec = vectorizer(cfg)
        fit = vec.fit_transform(corpus.text['fit'])
        val = vec.transform(corpus.text['val'])
        model = make_classifier('svm',3).fit(fit,corpus.y['fit'])
        ablation.append(dict(variant=name,**cfg,classifier='svm',C=3,
                             **scores(corpus.y['val'],model.predict(val))))
    pd.DataFrame(ablation).to_csv(root/'reports/results/ablation.csv',index=False)
    hashes = {}
    for p in sorted((root/'features').iterdir()):
        if p.is_file() and p.name!='manifest.json':
            with p.open('rb') as stream:
                digest=hashlib.file_digest(stream,'sha256').hexdigest()
            hashes[p.name]=dict(bytes=p.stat().st_size,sha256=digest)
    write_json(root/'features/manifest.json',hashes)
    write_json(root/'reports/results/integrity.json',dict(sparse=rows,dense='PASS',padding_max_difference=diff))
    write_json(root/'reports/results/convergence.json',convergence)

