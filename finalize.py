"""Select completed neural candidates on validation, then evaluate and audit artifacts."""
import argparse
import json
import os
from pathlib import Path
import pandas as pd
import torch
from modules.diagnostics import run_diagnostics
from modules.experiment import prepare, evaluate, write_json

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--quick',action='store_true')
    p.add_argument('--out',type=Path)
    p.add_argument('--warm-epochs',type=int,default=5)
    p.add_argument('--batch-size',type=int,default=32)
    a=p.parse_args()
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    root=a.out or Path('.smoke' if a.quick else '.')
    model_root=Path('models')/('quick' if a.quick else 'full')
    corpus=prepare(root,a.quick)
    initial_head=root/'models/bge_logreg.joblib'
    if not a.quick and initial_head.exists():
        from modules.finetune import train_candidate
        train_candidate(corpus,model_root/'bge-small-warm_lr1e-05','BAAI/bge-small-en-v1.5',
                        1e-5,epochs=a.warm_epochs,batch_size=a.batch_size,initial_head=initial_head)
    candidates=[]
    for path in sorted(model_root.glob('*/selection.json')):
        info=json.loads(path.read_text())
        fingerprint=info.get('data_fingerprint')
        marker=path.parent/'data_fingerprint.json'
        if fingerprint is None and marker.exists():
            fingerprint=json.loads(marker.read_text())['sha256']
        if fingerprint!=corpus.training_fingerprint():
            print('Skipping a checkpoint from different fit/validation data:',path,flush=True)
            continue
        candidates.append(dict(directory=path.parent.as_posix(),**info))
    if not candidates:
        raise RuntimeError('Train a neural candidate before finalizing')
    winner=max(candidates,key=lambda c:(c['validation_accuracy'],c['validation_f1']))
    model_directory=Path(winner['directory']).resolve()
    selection=dict(winner,directory=Path(os.path.relpath(model_directory,root.resolve())).as_posix())
    write_json(root/'reports/results/neural_selection.json',selection)
    pd.DataFrame([dict(directory=c['directory'],model=c['settings']['model_id'],lr=c['settings']['lr'],
                       best_epoch=c['best_epoch'],validation_accuracy=c['validation_accuracy'],
                       validation_f1=c['validation_f1'],seconds=c['seconds'],
                       max_epochs=c['settings']['epochs'],batch_size=c['settings']['batch_size'],
                       initialisation='fit-trained Logistic Regression' if c['settings'].get('initial_head') else 'random head') for c in candidates]).to_csv(
                       root/'reports/results/neural_candidates.csv',index=False)
    evaluate(corpus,root,model_directory)
    checkpoint_check=json.loads((model_directory/'checkpoint_check.json').read_text())
    write_json(root/'reports/results/neural_checkpoint_check.json',checkpoint_check)
    if all((root/'features'/f'bge_{s}.npy').exists() for s in ('fit','val','test')):
        run_diagnostics(corpus,root)

if __name__=='__main__':
    main()
