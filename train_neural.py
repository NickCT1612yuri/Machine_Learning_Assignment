"""Train neural candidates using fit and validation only."""
import argparse
import os
from pathlib import Path
import torch
from modules.data import load_corpus
from modules.finetune import train_candidate

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='BAAI/bge-small-en-v1.5')
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--quick', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    corpus = load_corpus('banking77', a.quick)
    root = Path('models') / ('quick' if a.quick else 'full')
    name = a.model.split('/')[-1] + f'_lr{a.lr:g}'
    train_candidate(corpus, root/name, a.model, a.lr, a.epochs)
