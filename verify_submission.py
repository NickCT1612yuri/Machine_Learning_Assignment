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
from sklearn.metrics import accuracy_score, f1_score

ROOT=Path(__file__).resolve().parent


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
        if filename=='TEAM.json':
            continue  # runtime course/member metadata is intentionally editable
        content=(root/filename).read_text(encoding='utf-8')
        assert hashlib.sha256(content.encode('utf-8')).hexdigest()==digest,filename


def verify():
    results=ROOT/'reports/results'
    table=pd.read_csv(results/'test_results.csv')
    labels=np.load(ROOT/'features/y_test.npy')
    checks=[]
    tests=subprocess.run([sys.executable,'-m','unittest','-v'],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (ROOT/'reports/unit_tests.txt').write_text(tests.stdout+tests.stderr,encoding='utf-8')
    count=re.search(r'Ran (\d+) tests?',tests.stderr)
    assert tests.returncode==0 and count and int(count.group(1))>=8,tests.stderr
    checks.append(dict(check='unit regression tests',tests=int(count.group(1)),status='PASS'))
    for _,row in table.iterrows():
        pred=np.load(results/f'{row.family}_pred.npy')
        assert pred.shape==labels.shape
        assert abs(accuracy_score(labels,pred)-row.accuracy)<1e-12
        assert abs(f1_score(labels,pred,average='macro')-row.f1_macro)<1e-12
        probability=results/f'{row.family}_proba.npy'
        if probability.exists():
            p=np.load(probability)
            assert p.shape==(len(labels),77)
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p.sum(1),1,atol=1e-5)
            np.testing.assert_array_equal(p.argmax(1),pred)
        checks.append(dict(check='metrics and predictions',family=row.family,status='PASS'))
    manifest=json.loads((ROOT/'features/manifest.json').read_text())
    for filename,info in manifest.items():
        with (ROOT/'features'/filename).open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==info['sha256']
    checks.append(dict(check='feature checksums',status='PASS'))
    split=pd.read_csv(ROOT/'features/splits.csv')
    sets={s:set(split[split.split==s].text_sha256) for s in ('fit','val','test')}
    assert not sets['fit']&sets['val']
    assert not sets['fit']&sets['test']
    assert not sets['val']&sets['test']
    checks.append(dict(check='exact text split separation',status='PASS'))
    verify_sources(ROOT)
    checks.append(dict(check='notebook/source equality',status='PASS'))
    local_check=ROOT/'reports/notebook_local_check.json'
    if local_check.exists():
        execution=json.loads(local_check.read_text())
        assert execution['status']=='PASS'
        assert execution['notebook_sha256']==hashlib.sha256((ROOT/'notebooks/Banking77_Colab.ipynb').read_bytes()).hexdigest()
        checks.append(dict(check='local notebook quick execution',status='PASS'))
    report=ROOT/'reports/Banking77_Report.pdf'
    assert report.stat().st_size>10000
    team=json.loads((ROOT/'TEAM.json').read_text(encoding='utf-8'))
    unresolved=[]
    for key in ('course_code','instructor','dataset_registration','collaboration_evidence','contribution_confirmation'):
        if key not in team:
            continue
        if not team[key].strip() or any(s in team[key].lower() for s in ('pending','no group evidence')):
            unresolved.append(key)
    for index,member in enumerate(team['members'],1):
        for key in ('name','student_id','email','contribution'):
            if not member.get(key,'').strip() or 'pending' in member.get(key,'').lower():
                unresolved.append(f'Member {index}: {key} intentionally blank or unconfirmed')
    hosted=ROOT/'reports/execution_context.json'
    if not hosted.exists() or not json.loads(hosted.read_text()).get('hosted_colab',False):
        unresolved.append('Hosted Google Colab Run all requires direct confirmation')
    output=dict(technical_checks=checks,technical_status='PASS',unverified_submission_items=unresolved,
                submission_ready=not unresolved)
    (ROOT/'reports/verification.json').write_text(json.dumps(output,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(output,indent=2))
    return output

if __name__=='__main__':
    verify()
