"""Verify numerical consistency and publish an honest submission-readiness checklist."""
import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from modules.evaluation import scores

ROOT=Path(__file__).resolve().parents[1]


def verify_sources(root):
    """Compare the actual source with the notebook or its Colab runtime manifest."""
    root=Path(root)
    notebook_path=root/'notebooks/Banking77_Colab.ipynb'
    if notebook_path.exists():
        notebook=json.loads(notebook_path.read_text(encoding='utf-8'))
        source=next(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code' and 'SOURCES = ' in ''.join(c['source']))
        tree=ast.parse(source)
        embedded=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SOURCES' for t in n.targets))
        source_hashes={name:hashlib.sha256(content.encode('utf-8')).hexdigest() for name,content in embedded.items()}
    else:
        # Hosted Colab executes a document without placing its .ipynb on disk.
        source_hashes=json.loads((root/'notebooks/runtime_source_manifest.json').read_text(encoding='utf-8'))
    assert source_hashes,'The source manifest must not be empty'
    for filename,digest in source_hashes.items():
        content=(root/filename).read_text(encoding='utf-8')
        assert hashlib.sha256(content.encode('utf-8')).hexdigest()==digest,filename


def verify_cross_dataset(directory):
    """Recompute every reported external-test score from its prediction file."""
    summary = directory/'comparison.csv'
    if not summary.exists():
        return None
    table = pd.read_csv(summary)
    assert set(table.dataset) == {'ag_news', 'rotten_tomatoes'}
    assert not table.duplicated(['dataset', 'family']).any()
    for name, rows in table.groupby('dataset'):
        pred = pd.read_csv(directory/f'{name}_predictions.csv')
        assert set(rows.family) == set(pred.columns) - {'label'}
        for row in rows.itertuples():
            assert len(pred) == row.n_test
            classes = np.arange(row.classes)
            assert np.array_equal(np.unique(pred.label), classes)
            assert np.isin(pred[row.family], classes).all()
            p, r, f, _ = precision_recall_fscore_support(
                pred.label, pred[row.family], labels=classes, average='macro', zero_division=0
            )
            np.testing.assert_allclose(
                [accuracy_score(pred.label, pred[row.family]), p, r, f],
                [row.accuracy, row.precision_macro, row.recall_macro, row.f1_macro], atol=1e-12,
            )
    return len(table)


def verify():
    results=ROOT/'reports/results'
    table=pd.read_csv(results/'test_results.csv')
    labels=np.load(ROOT/'features/y_test.npy')
    label_ids={name:i for i,name in enumerate(json.loads((ROOT/'features/labels.json').read_text()))}
    predictions=pd.read_csv(results/'predictions.csv',keep_default_na=False)
    probabilities=np.load(results/'probabilities.npz')
    np.testing.assert_array_equal(predictions.true.map(label_ids),labels)
    checks=[]
    tests=subprocess.run([sys.executable,'-m','unittest','-v'],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
    count=re.search(r'Ran (\d+) tests?',tests.stderr)
    assert tests.returncode==0 and count and int(count.group(1))>=8,tests.stderr
    checks.append(dict(check='unit regression tests',tests=int(count.group(1)),status='PASS'))
    for _,row in table.iterrows():
        pred=predictions[row.family].map(label_ids).to_numpy()
        assert pred.shape==labels.shape
        p = None
        if row.family in probabilities.files:
            p=probabilities[row.family]
            assert p.shape==(len(labels),77)
            assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
            np.testing.assert_allclose(p.sum(1),1,atol=1e-5)
            np.testing.assert_array_equal(p.argmax(1),pred)
        actual = scores(labels, pred, p)
        np.testing.assert_allclose(
            list(actual.values()), [row[key] for key in actual], rtol=0, atol=1e-12,
            equal_nan=True, err_msg=row.family,
        )
        checks.append(dict(check='metrics and predictions',family=row.family,status='PASS'))
    split=pd.read_csv(ROOT/'features/splits.csv', keep_default_na=False)
    sets={}
    for name in ('fit','val','test'):
        rows = split[split.split == name]
        hashes = rows.text.map(lambda text: hashlib.sha256(text.encode('utf-8')).hexdigest())
        np.testing.assert_array_equal(hashes, rows.text_sha256)
        np.testing.assert_array_equal(rows.row, np.arange(len(rows)))
        np.testing.assert_array_equal(rows.label, np.load(ROOT/f'features/y_{name}.npy'))
        sets[name] = set(hashes)
    assert not sets['fit']&sets['val']
    assert not sets['fit']&sets['test']
    assert not sets['val']&sets['test']
    checks.append(dict(check='exact text split separation',status='PASS'))
    verify_sources(ROOT)
    checks.append(dict(check='notebook/source equality',status='PASS'))
    for name in ('cross_dataset_full',):
        cross_count = verify_cross_dataset(results/name)
        if cross_count is not None:
            checks.append(dict(check='external dataset metrics from predictions', study=name,
                               rows=cross_count, status='PASS'))
    unresolved=[]
    latex_pdf = ROOT/'reports/main.pdf'
    if not latex_pdf.is_file():
        unresolved.append('Include the compiled reports/main.pdf in the submission')
    output=dict(technical_checks=checks,technical_status='PASS',unverified_submission_items=unresolved,
                submission_ready=not unresolved)
    print(json.dumps(output,indent=2))
    return output

def main(argv=None):
    verify()


if __name__=='__main__':
    main()
