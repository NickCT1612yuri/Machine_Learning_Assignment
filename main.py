"""Banking77 experiment command line."""
import argparse
import os
from pathlib import Path
import torch
from modules.experiment import prepare, baseline_search, evaluate

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--quick', action='store_true')
    p.add_argument('--stage', choices=['search','evaluate','all'], default='all')
    p.add_argument('--out', type=Path)
    p.add_argument('--padding', choices=['dynamic','fixed'], default='dynamic')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--neural', type=Path)
    p.add_argument('--families', nargs='+',choices=['tfidf','bge'],default=['tfidf','bge'])
    p.add_argument('--representations',nargs='+',choices=['word','char','word_char'],default=['word','char','word_char'])
    a = p.parse_args()
    if a.batch_size < 1:
        p.error('--batch-size must be positive')
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    output = a.out or Path('.smoke' if a.quick else '.')
    corpus = prepare(output, a.quick)
    if a.stage in ('search','all'):
        representations=a.representations if 'tfidf' in a.families else []
        baseline_search(corpus,output,a.padding,a.batch_size,representations=representations,use_bge='bge' in a.families)
    if a.stage in ('evaluate','all'):
        evaluate(corpus,output,a.neural)

if __name__ == '__main__':
    main()
