"""Build the report's booktabs tables and figures from stored measurements."""

import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / 'results'
GENERATED = HERE / 'generated'

FAMILY_LABELS = {
    'word_nb': 'Word TF-IDF + NB',
    'word_logreg': 'Word TF-IDF + LR',
    'word_svm': 'Word TF-IDF + SVM',
    'char_nb': 'Character TF-IDF + NB',
    'char_logreg': 'Character TF-IDF + LR',
    'char_svm': 'Character TF-IDF + SVM',
    'word_char_nb': 'Hybrid TF-IDF + NB',
    'word_char_logreg': 'Hybrid TF-IDF + LR',
    'word_char_svm': 'Hybrid TF-IDF + SVM',
    'bge_logreg': 'Frozen BGE + LR',
    'bge_svm': 'Frozen BGE + SVM',
    'finetuned_bge': 'Fine-tuned BGE',
}
METRICS = ('accuracy', 'precision_macro', 'recall_macro', 'f1_macro')


def read_csv(name):
    with (RESULTS / name).open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def escape(value):
    return ''.join({'_': r'\_', '%': r'\%', '&': r'\&', '#': r'\#'}.get(c, c) for c in str(value))


def write_table(name, caption, columns, headings, rows):
    lines = [r'\begin{table}[H]', r'\centering', r'\small',
             r'\caption{' + escape(caption) + '}', r'\label{tab:' + name + '}',
             r'\begin{tabular}{@{}' + columns + '@{}}', r'\toprule',
             ' & '.join(map(escape, headings)) + r'\\', r'\midrule']
    lines.extend(' & '.join(map(escape, row)) + r'\\' for row in rows)
    lines.extend([r'\bottomrule', r'\end{tabular}', r'\end{table}', ''])
    (GENERATED / f'{name}.tex').write_text('\n'.join(lines), encoding='utf-8')


def percent(value):
    return f'{100 * float(value):.2f}'


def save_chart(figure, name):
    figure.tight_layout()
    figure.savefig(GENERATED/f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
    plt.close(figure)


def make_figures(banking, ablations):
    root = HERE.parents[1]
    split_rows = read_csv('../../features/splits.csv')
    fit = [row for row in split_rows if row['split'] == 'fit']
    from collections import Counter
    import re

    counts = sorted(Counter(row['label'] for row in fit).values(), reverse=True)
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    ax.bar(range(1, len(counts)+1), counts, color='#35678a')
    ax.set(xlabel='Intent rank', ylabel='Fit queries', title='Class frequency')
    save_chart(fig, 'class_balance')

    words = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
    lengths = [len(words.findall(row['text'].lower())) for row in fit]
    eda = json.loads((RESULTS/'eda.json').read_text(encoding='utf-8'))
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.hist(lengths, bins=30, color='#35678a', edgecolor='white')
    ax.axvline(eda['length_p95'], color='#a13c32', linestyle='--', label='95th percentile')
    ax.set(xlabel='Words per query', ylabel='Fit queries', title='Query length')
    ax.legend()
    save_chart(fig, 'length')

    words, counts = zip(*eda['top_content_words'][:12][::-1])
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.barh(words, counts, color='#35678a')
    ax.set(xlabel='Occurrences in fit queries', title='Frequent content words')
    save_chart(fig, 'frequencies')

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1))
    for candidate in read_csv('neural_candidates.csv'):
        with (root/candidate['directory']/'history.csv').open(newline='', encoding='utf-8') as stream:
            history = list(csv.DictReader(stream))
        name = 'Random head' if candidate['initialisation'] == 'random head' else 'Warm head'
        epochs = [int(row['epoch']) for row in history]
        axes[0].plot(epochs, [float(row['train_loss']) for row in history], 'o-', ms=3, label=name)
        axes[1].plot(epochs, [100*float(row['accuracy']) for row in history], 'o-', ms=3, label=name)
    axes[0].set(xlabel='Epoch', ylabel='Fit cross-entropy')
    axes[1].set(xlabel='Epoch', ylabel='Validation accuracy (%)')
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    save_chart(fig, 'training')

    ordered = sorted(banking, key=lambda row: float(row['validation_accuracy']))
    f1 = [float(row['f1_macro'])*100 for row in ordered]
    low = [score-float(row['f1_ci_low'])*100 for score, row in zip(f1, ordered)]
    high = [float(row['f1_ci_high'])*100-score for score, row in zip(f1, ordered)]
    fig, ax = plt.subplots(figsize=(7.4, 3.7))
    ax.barh([FAMILY_LABELS[row['family']] for row in ordered], f1,
            color=['#9b4138' if row['family'] == 'finetuned_bge' else '#35678a' for row in ordered])
    ax.errorbar(f1, range(len(f1)), xerr=[low, high], fmt='none', color='black', capsize=2)
    ax.set(xlabel='Test macro-F1 (%) and 95% interval', xlim=(75, 100))
    save_chart(fig, 'comparison')

    fig, ax = plt.subplots(figsize=(7.4, 2.8))
    ax.barh([row['variant'].replace('_', ' ') for row in ablations[::-1]],
            [100*float(row['f1_macro']) for row in ablations[::-1]], color='#35678a')
    ax.set(xlabel='Validation macro-F1 (%)', xlim=(80, 92))
    save_chart(fig, 'ablation')

    for name in ('pipeline.png', 'confusion.png'):
        shutil.copy2(HERE.parent/'figures'/name, GENERATED/name)


def main():
    GENERATED.mkdir(exist_ok=True)
    selected = json.loads((RESULTS/'selected.json').read_text(encoding='utf-8'))
    rows = []
    for family, cfg in selected.items():
        representation = cfg['representation']
        tokenizer = cfg['tokenizer'] if representation in ('word','word_char') else '—'
        stop = ('Yes' if cfg['stop_words'] else 'No') if tokenizer != '—' else '—'
        word = f"1–{cfg['max_ngram']}" if tokenizer != '—' else '—'
        char = f"3–{cfg['char_max']}" if representation in ('char','word_char') else '—'
        rows.append([FAMILY_LABELS[family], tokenizer, stop, word, char,
                     f"{cfg['param']:g}", percent(cfg['accuracy'])])
    write_table('selected', 'Selected Banking77 configurations. Parameter is alpha for NB and C otherwise.',
                'lccccrr', ('Family', 'Tokenizer', 'Drop SW', 'Word', 'Char.', 'Param.', 'Val. Acc.'),
                rows)

    banking = read_csv('test_results.csv')
    write_table('banking_test', 'Banking77 held-out results in percent on the 3,076 official test queries.',
                'lrrrr', ('Family', 'Accuracy', 'Macro P', 'Macro R', 'Macro F1'),
                [[FAMILY_LABELS[row['family']], *(percent(row[k]) for k in METRICS)] for row in banking])

    cross = read_csv('cross_dataset/comparison.csv')
    dataset_titles = {'ag_news': 'AG News', 'rotten_tomatoes': 'Rotten Tomatoes'}
    comparable = {row['family'] for row in cross}
    rows = [['Banking77', FAMILY_LABELS[row['family']], *(percent(row[k]) for k in METRICS)]
            for row in banking if row['family'] in comparable]
    rows.extend([dataset_titles[row['dataset']], FAMILY_LABELS[row['family']],
                 *(percent(row[k]) for k in METRICS)] for row in cross)
    write_table('cross_dataset', 'Test comparison in percent. Banking77 uses 8,488 fit examples. '
                'AG News and Rotten Tomatoes use 2,000 fit examples each and official test splits '
                'of 7,600 and 1,066 examples.',
                'llrrrr', ('Dataset', 'Family', 'Accuracy', 'Macro P', 'Macro R', 'Macro F1'), rows)

    ablations = read_csv('ablation.csv')
    anchor_f1 = float(ablations[0]['f1_macro'])
    write_table('ablations', 'Controlled hybrid-SVM ablations on Banking77 validation.',
                'lrrr', ('Change from anchor', 'Accuracy (%)', 'Macro F1 (%)', 'F1 gap (pp)'),
                [[row['variant'].replace('_', ' ').capitalize(), percent(row['accuracy']),
                  percent(row['f1_macro']), f"{100*(float(row['f1_macro'])-anchor_f1):+.2f}"]
                 for row in ablations])
    confusions = read_csv('top_confusions.csv')[:6]
    write_table('confusions', 'Six frequent off-diagonal errors of the selected Banking77 model.',
                r'P{.46\linewidth}P{.35\linewidth}r', ('True intent', 'Predicted intent', 'Count'),
                [[row['true'].replace('_', ' '), row['predicted'].replace('_', ' '), row['count']]
                 for row in confusions])
    make_figures(banking, ablations)


if __name__ == '__main__':
    main()
