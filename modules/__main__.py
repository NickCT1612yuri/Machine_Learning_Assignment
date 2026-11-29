"""Banking77 experiment command line:  python -m modules <command> [options]

  search         EDA, TF-IDF and frozen-BGE search on validation; saves features/ and models/
  evaluate       score the selected classical models on the test split
  finetune       fine-tune one BGE-small candidate with a random head
  finalize       warm-start candidate, neural selection on validation, test evaluation, diagnostics
  cross-dataset  repeat the comparison on AG News and Rotten Tomatoes
  measure        supplementary dataset profiles and CPU inference timings
  verify         recompute every reported metric from the saved predictions and check the artifacts
"""
import argparse
import json
import os
import sys
from pathlib import Path


def search(argv):
    p = argparse.ArgumentParser(prog='python -m modules search')
    p.add_argument('--quick', action='store_true')
    p.add_argument('--out', type=Path)
    p.add_argument('--padding', choices=['dynamic', 'fixed'], default='dynamic')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--families', nargs='+', choices=['tfidf', 'bge'], default=['tfidf', 'bge'])
    p.add_argument('--representations', nargs='+', choices=['word', 'char', 'word_char'],
                   default=['word', 'char', 'word_char'])
    a = p.parse_args(argv)
    if a.batch_size < 1:
        p.error('--batch-size must be positive')
    import torch
    from .experiment import baseline_search, prepare

    torch.set_num_threads(min(2, os.cpu_count() or 1))
    output = a.out or Path('.smoke' if a.quick else '.')
    corpus = prepare(output, a.quick)
    representations = a.representations if 'tfidf' in a.families else []
    baseline_search(corpus, output, a.padding, a.batch_size, representations=representations,
                    use_bge='bge' in a.families)


def evaluate(argv):
    p = argparse.ArgumentParser(prog='python -m modules evaluate')
    p.add_argument('--quick', action='store_true')
    p.add_argument('--out', type=Path)
    p.add_argument('--neural', type=Path, help='checkpoint directory to include in the test evaluation')
    a = p.parse_args(argv)
    import torch
    from .experiment import evaluate as run_evaluation, prepare

    torch.set_num_threads(min(2, os.cpu_count() or 1))
    output = a.out or Path('.smoke' if a.quick else '.')
    run_evaluation(prepare(output, a.quick), output, a.neural)


def finetune(argv):
    p = argparse.ArgumentParser(prog='python -m modules finetune')
    p.add_argument('--model', default='BAAI/bge-small-en-v1.5')
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--quick', action='store_true')
    a = p.parse_args(argv)
    import torch
    from .data import load_corpus
    from .finetune import train_candidate

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    corpus = load_corpus('banking77', a.quick)
    root = Path('models') / ('quick' if a.quick else 'full')
    # As in the reported run, the random-head candidate trains for its full epoch budget (patience = epochs).
    train_candidate(corpus, root / (a.model.split('/')[-1] + f'_lr{a.lr:g}'), a.model, a.lr, a.epochs,
                    patience=a.epochs)


def finalize(argv):
    """Train the warm-start candidate, select the neural checkpoint on validation, evaluate on test."""
    p = argparse.ArgumentParser(prog='python -m modules finalize')
    p.add_argument('--quick', action='store_true')
    p.add_argument('--out', type=Path)
    p.add_argument('--warm-epochs', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=32)
    a = p.parse_args(argv)
    import pandas as pd
    import torch
    from .diagnostics import run_diagnostics
    from .experiment import evaluate as run_evaluation, prepare, write_json

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    root = a.out or Path('.smoke' if a.quick else '.')
    model_root = Path('models') / ('quick' if a.quick else 'full')
    corpus = prepare(root, a.quick)
    initial_head = root / 'models/bge_logreg.joblib'
    if not a.quick and initial_head.exists():
        from .finetune import train_candidate

        train_candidate(corpus, model_root / 'bge-small-warm_lr1e-05', 'BAAI/bge-small-en-v1.5', 1e-5,
                        epochs=a.warm_epochs, batch_size=a.batch_size, initial_head=initial_head)

    candidates = []
    for path in sorted(model_root.glob('*/selection.json')):
        info = json.loads(path.read_text())
        fingerprint = info.get('data_fingerprint')
        marker = path.parent / 'data_fingerprint.json'
        if fingerprint is None and marker.exists():
            fingerprint = json.loads(marker.read_text())['sha256']
        if fingerprint != corpus.training_fingerprint():
            print('Skipping a checkpoint from different fit/validation data:', path, flush=True)
            continue
        candidates.append(dict(directory=path.parent.as_posix(), **info))
    if not candidates:
        raise RuntimeError('Train a neural candidate before finalizing')

    winner = max(candidates, key=lambda c: (c['validation_accuracy'], c['validation_f1']))
    model_directory = Path(winner['directory']).resolve()
    selection = dict(winner, directory=Path(os.path.relpath(model_directory, root.resolve())).as_posix())
    write_json(root / 'reports/results/neural_selection.json', selection)
    pd.DataFrame([dict(directory=c['directory'], model=c['settings']['model_id'], lr=c['settings']['lr'],
                       best_epoch=c['best_epoch'], validation_accuracy=c['validation_accuracy'],
                       validation_f1=c['validation_f1'], seconds=c['seconds'],
                       max_epochs=c['settings']['epochs'], batch_size=c['settings']['batch_size'],
                       initialisation='fit-trained Logistic Regression' if c['settings'].get('initial_head')
                       else 'random head') for c in candidates]
                 ).to_csv(root / 'reports/results/neural_candidates.csv', index=False)
    run_evaluation(corpus, root, model_directory)
    if all((root / 'features' / f'bge_{s}.npy').exists() for s in ('fit', 'val', 'test')):
        run_diagnostics(corpus, root)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    commands = {'search': search, 'evaluate': evaluate, 'finetune': finetune, 'finalize': finalize}
    if argv and argv[0] in commands:
        return commands[argv[0]](argv[1:])
    if argv and argv[0] == 'cross-dataset':
        from .cross_dataset import main as run
    elif argv and argv[0] == 'measure':
        from .measure import main as run
    elif argv and argv[0] == 'verify':
        from .verify import main as run
    else:
        print(__doc__)
        sys.exit(0 if argv and argv[0] in ('-h', '--help') else 2)
    return run(argv[1:])


if __name__ == '__main__':
    main()
