"""Execute notebook Python cells in a fresh local directory and retain outputs.

This records a local execution check. Dependency installation is skipped because
the host already has the required packages. It is not a hosted Colab execution.
"""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
notebook=json.loads((ROOT/'notebooks/Banking77_Colab.ipynb').read_text(encoding='utf-8'))
folder=Path(tempfile.mkdtemp(prefix='banking77-notebook-'))
os.chdir(folder)
sys.path.insert(0,str(folder))
scope={'__name__':'__main__'}
count=0
status='PASS'
for item in notebook['cells']:
    if item['cell_type']!='code':continue
    count+=1
    code=''.join(item['source'])
    if 'INSTALL = True' in code:
        code=code.replace('INSTALL = True','INSTALL = False')
    if 'QUICK = False' in code:
        code=code.replace('QUICK = False','QUICK = True').replace('2 if QUICK else 10','1 if QUICK else 10')
    buffer=io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            exec(compile(code,f'notebook-cell-{count}','exec'),scope)
        item['outputs']=[dict(output_type='stream',name='stdout',text=buffer.getvalue().splitlines(keepends=True))]
    except Exception as exc:
        status='FAIL'
        item['outputs']=[dict(output_type='error',ename=type(exc).__name__,evalue=str(exc),traceback=traceback.format_exc().splitlines())]
    item['execution_count']=count
    print(f'Cell {count}: {status}',flush=True)
    if status=='FAIL':break
notebook['metadata']['local_check']=dict(status=status,folder=str(folder),mode='quick, 1 epoch, 1 LR, installation skipped',
    notebook_sha256=hashlib.sha256((ROOT/'notebooks/Banking77_Colab.ipynb').read_bytes()).hexdigest())
(ROOT/'notebooks/Banking77_Local_Check.executed.ipynb').write_text(json.dumps(notebook,indent=1,ensure_ascii=False),encoding='utf-8')
(ROOT/'reports/notebook_local_check.json').write_text(json.dumps(notebook['metadata']['local_check'],indent=2),encoding='utf-8')
if status=='FAIL':raise RuntimeError('Notebook local check failed; inspect saved executed notebook')
