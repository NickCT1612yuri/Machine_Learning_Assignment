"""Build the report's booktabs tables and figures from stored measurements."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import confusion_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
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


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


class Tex(str):
    """Literal TeX generated from controlled values, never from query text."""


def escape(value):
    if isinstance(value, Tex):
        return value
    replacements = {'_': r'\_', '%': r'\%', '&': r'\&', '#': r'\#',
                    '$': r'\$', '{': r'\{', '}': r'\}', '\\': r'\textbackslash{}',
                    '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
    return ''.join(replacements.get(c, c) for c in str(value))


def write_table(name, caption, columns, headings, rows, *, placement='htbp', numbered=True):
    title = (r'\caption{' + escape(caption) + '}', r'\label{tab:' + name + '}') if numbered else (
        r'\caption*{' + escape(caption) + '}',)
    lines = [rf'\begin{{table}}[{placement}]', r'\centering', r'\small',
             *title,
             r'\begin{tabular}{@{}' + columns + '@{}}', r'\toprule',
             ' & '.join(r'\textbf{' + escape(heading) + '}' for heading in headings) + r'\\',
             r'\midrule']
    lines.extend(r'\addlinespace' if row is None else ' & '.join(map(escape, row)) + r'\\'
                 for row in rows)
    lines.extend([r'\bottomrule', r'\end{tabular}', r'\end{table}', ''])
    (GENERATED / f'{name}.tex').write_text('\n'.join(lines), encoding='utf-8')


def percent(value):
    return f'{100 * float(value):.2f}'


def save_chart(figure, name):
    figure.tight_layout()
    figure.savefig(GENERATED/f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
    plt.close(figure)


def make_figures(banking):
    split_rows = read_csv(ROOT / 'features/splits.csv')
    fit = [row for row in split_rows if row['split'] == 'fit']
    import re

    counts = sorted(Counter(row['label'] for row in fit).values(), reverse=True)
    fig, ax = plt.subplots(figsize=(6.3, 2.2))
    ax.bar(range(1, len(counts)+1), counts, color='#35678a')
    ax.set(xlabel='Intent rank', ylabel='Fit queries')
    save_chart(fig, 'class_balance')

    words = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
    lengths = [len(words.findall(row['text'].lower())) for row in fit]
    eda = json.loads((RESULTS/'eda.json').read_text(encoding='utf-8'))
    fig, (length_ax, word_ax) = plt.subplots(1, 2, figsize=(6.3, 2.5))
    length_ax.hist(lengths, bins=27, color='#35678a', edgecolor='white')
    length_ax.axvline(eda['length_p95'], color='#a13c32', linestyle='--', label='95th percentile')
    length_ax.set(xlabel='Words per query', ylabel='Fit queries')
    length_ax.legend(fontsize=8)
    words, counts = zip(*eda['top_content_words'][:8][::-1])
    word_ax.barh(words, counts, color='#35678a')
    word_ax.set(xlabel='Occurrences in fit queries')
    save_chart(fig, 'eda_summary')

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.65))
    for candidate in read_csv(RESULTS / 'neural_candidates.csv'):
        history = read_csv(ROOT / candidate['directory'] / 'history.csv')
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
    fig, ax = plt.subplots(figsize=(6.3, 3.55))
    ax.barh([FAMILY_LABELS[row['family']] for row in ordered], f1,
            color=['#9b4138' if row['family'] == 'finetuned_bge' else '#35678a' for row in ordered])
    ax.errorbar(f1, range(len(f1)), xerr=[low, high], fmt='none', color='black', capsize=2)
    ax.set(xlabel='Test macro-F1 (%) and 95% interval', xlim=(75, 100))
    save_chart(fig, 'comparison')

    predictions = read_csv(RESULTS / 'predictions.csv')
    labels = json.loads((ROOT / 'features/labels.json').read_text(encoding='utf-8'))
    matrix = confusion_matrix(
        [row['true'] for row in predictions],
        [row['finetuned_bge'] for row in predictions],
        labels=labels,
    )
    np.fill_diagonal(matrix, 0)
    fig, ax = plt.subplots(figsize=(4.9, 3.55))
    cells = ax.imshow(matrix, cmap='Blues', interpolation='nearest')
    ax.set(xlabel='Predicted intent ID', ylabel='True intent ID')
    scale = fig.colorbar(cells, ax=ax, label='Misclassified queries', shrink=.92)
    scale.locator = MaxNLocator(integer=True)
    scale.update_ticks()
    save_chart(fig, 'confusion_errors')

    groups = [
        ('Transfers', ('pending_transfer', 'transfer_timing', 'transfer_not_received_by_recipient',
                       'balance_not_updated_after_bank_transfer', 'declined_transfer')),
        ('Cards', ('card_arrival', 'card_delivery_estimate', 'lost_or_stolen_card',
                   'declined_card_payment', 'card_not_working')),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9))
    for ax, (group, names) in zip(axes, groups):
        indices = [labels.index(name) for name in names]
        region = matrix[np.ix_(indices, indices)]
        tick_labels = [name.replace('_', ' ') for name in names]
        ax.imshow(region, cmap='Blues', vmin=0, vmax=matrix.max())
        ax.set(title=group, xlabel='Predicted intent')
        ax.set_xticks(range(len(names)), tick_labels, rotation=63, ha='right', fontsize=7)
        ax.set_yticks(range(len(names)), tick_labels, fontsize=7)
        for i, j in zip(*np.nonzero(region)):
            ax.text(j, i, region[i, j], ha='center', va='center',
                    color='white' if region[i, j] >= matrix.max() / 2 else 'black', fontsize=8)
    save_chart(fig, 'confusion_detail')


def write_eda_and_error_tables():
    datasets = json.loads((RESULTS / 'dataset_eda.json').read_text(encoding='utf-8'))
    rows = []
    for name, values in datasets.items():
        splits = values['splits']
        smallest, largest = values['fit_per_class']
        support = str(smallest) if smallest == largest else f'{smallest}–{largest}'
        rows.append([name, values['labels'],
                     '/'.join(f'{count:,}' for count in splits.values()),
                     support,
                     '/'.join(f'{x:g}' for x in values['test_words']),
                     '/'.join(f'{x:g}' for x in values['test_bge_tokens']),
                     f"{100*values['test_over_budget']/splits['test']:.2f}"])
    write_table('dataset_eda', 'Dataset profiles. Lengths are test medians/P95; truncation is the '
                'percentage of the test set above 64 BGE tokens.', 'lrrrrrr',
                ('Dataset','Classes','Fit/val/test','Fit/class','Words','BGE tokens','Trunc. (%)'),
                rows, placement='H', numbered=False)
    examples = json.loads((RESULTS / 'eda_examples.json').read_text(encoding='utf-8'))
    write_table('eda_examples', 'Banking77 examples after text cleaning.',
                r'P{.24\linewidth}P{.71\linewidth}', ('Case', 'Query'), examples.items(),
                placement='H', numbered=False)
    counts = Counter(row['label'] for row in read_csv(ROOT / 'features/splits.csv') if row['split'] == 'fit')
    labels = json.loads((ROOT / 'features/labels.json').read_text(encoding='utf-8'))
    recalls = {row['']: row['recall'] for row in read_csv(RESULTS / 'finetuned_bge_classes.csv')}
    ordered = sorted(counts, key=lambda label: (counts[label], int(label)))

    def describe(indices):
        return ', '.join(
            rf"\emph{{{escape(labels[int(i)].replace('_', ' '))}}} ({counts[i]} fit, {percent(recalls[labels[int(i)]])}\% test recall)"
            for i in indices)

    (GENERATED/'class_examples.tex').write_text(
        'The two smallest fit classes are ' + describe(ordered[:2]) +
        '. Two classes at the upper end are ' + describe(ordered[-2:]) +
        '. Test recall varies even among classes with similar fit support.\n', encoding='utf-8')

    predictions = read_csv(RESULTS / 'predictions.csv')
    rows = []
    for correct, incorrect, limit in (('finetuned_bge', 'word_char_svm', 4), ('word_char_svm', 'finetuned_bge', 1)):
        matches = [row for row in predictions if row[correct] == row['true'] != row[incorrect]]
        seen = set()
        for row in sorted(matches, key=lambda row: abs(len(row['text']) - 55)):
            if row['true'] in seen:
                continue
            rows.append([row['text'], *(row[key].replace('_', ' ') for key in ('true', 'word_char_svm', 'finetuned_bge'))])
            seen.add(row['true'])
            if len(seen) == limit:
                break
    write_table('contrasting_errors', 'Banking77 test examples with exactly one correct prediction.',
                r'P{.34\linewidth}P{.17\linewidth}P{.19\linewidth}P{.22\linewidth}',
                ('Query', 'Gold intent', 'Hybrid SVM', 'Fine-tuned BGE'), rows, placement='H')

    latency = json.loads((RESULTS / 'cpu_latency.json').read_text(encoding='utf-8'))
    write_table('cpu_latency', f"Local CPU timing for {latency['n_test']:,} cleaned Banking77 test queries. "
                f"One pass after warm-up, {latency['threads']} threads and neural batch size "
                f"{latency['batch_size']}. Time is in seconds.", 'lrrr',
                ('Pipeline', 'Representation', 'Prediction', 'Total'),
                [[row['model'], *(f"{row[key]:.3f}" for key in ('representation_s', 'prediction_s', 'total_s'))]
                 for row in latency['runs']], placement='H')


def write_cross_dataset(banking):
    cross = read_csv(RESULTS / 'cross_dataset_full/comparison.csv')
    dataset_titles = {'ag_news': 'AG News', 'rotten_tomatoes': 'Rotten Tomatoes'}
    families = {'word_char_nb', 'word_char_logreg', 'word_char_svm',
                'bge_logreg', 'bge_svm', 'finetuned_bge'}
    if {(row['dataset'], row['family']) for row in cross} != {
        (dataset, family) for dataset in dataset_titles for family in families
    } or len(cross) != len(dataset_titles) * len(families):
        raise ValueError('Cross-dataset comparison must contain one row per dataset and family')

    banking_records = [row for row in banking if row['family'] in families]
    if {row['family'] for row in banking_records} != families:
        raise ValueError('Cross-dataset families must also have Banking77 results')
    ordered_families = [row['family'] for row in banking_records]
    groups = [('Banking77', banking_records)]
    for dataset, title in dataset_titles.items():
        records = {row['family']: row for row in cross if row['dataset'] == dataset}
        groups.append((title, [records[family] for family in ordered_families]))

    counts = {
        dataset: {(int(row['n_fit']), int(row['n_test'])) for row in cross if row['dataset'] == dataset}
        for dataset in dataset_titles
    }
    if any(len(pairs) != 1 for pairs in counts.values()):
        raise ValueError('Cross-dataset comparison rows must agree on dataset sizes')
    (ag_fit, ag_test), = counts['ag_news']
    (rt_fit, rt_test), = counts['rotten_tomatoes']
    rows = []
    for title, records in groups:
        if rows:
            rows.append(None)
        for index, row in enumerate(records):
            rows.append([title if index == 0 else '', FAMILY_LABELS[row['family']],
                         *(percent(row[key]) for key in METRICS)])
    write_table('cross_dataset',
                'Official test comparison (percent). Banking77 uses the Colab T4 run '
                '(8,488/3,076 fit/test). AG News and Rotten Tomatoes use earlier local CPU runs '
                f'({ag_fit:,}/{ag_test:,} and {rt_fit:,}/{rt_test:,} fit/test).',
                'llrrrr', ('Dataset', 'Family', 'Accuracy', 'Macro P', 'Macro R', 'Macro F1'),
                rows, placement='H')
    fig, ax = plt.subplots(figsize=(6.5, 2.9))
    methods = [
        ('Best hybrid TF-IDF', lambda name: name.startswith('word_char')),
        ('Best frozen BGE', lambda name: name.startswith('bge_')),
        ('Fine-tuned BGE', lambda name: name == 'finetuned_bge'),
    ]
    positions = np.arange(len(groups))
    for i, ((label, accepts), color) in enumerate(zip(methods, ('#587a96', '#357869', '#a7483c'))):
        scores = [max(100 * float(row['f1_macro']) for row in records if accepts(row['family']))
                  for _, records in groups]
        bars = ax.bar(positions + (i - 1) * .24, scores, .24, label=label, color=color)
        ax.bar_label(bars, fmt='%.2f', fontsize=8, padding=2)
    ax.set_xticks(positions, [title for title, _ in groups])
    ax.set(ylabel='Test macro-F1 (%)', ylim=(0, 104))
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=3, fontsize=8, frameon=False)
    save_chart(fig, 'cross_dataset')


def write_validation_tables():
    lexical = defaultdict(dict)
    frozen = []
    for row in read_csv(RESULTS / 'validation.csv'):
        representation = row['representation']
        classifier = row['classifier']
        if representation == 'bge':
            frozen.append([
                {'logreg': 'LR', 'svm': 'SVM'}[classifier],
                'Yes' if row['scale'] == 'True' else 'No',
                f"{float(row['param']):g}", *(percent(row[k]) for k in METRICS),
                f"{float(row['fit_seconds']):.2f}",
            ])
            continue
        key = (representation, row['tokenizer'], row['stop_words'],
               int(float(row['max_ngram'])), int(float(row['char_max'])))
        score = (float(row['accuracy']), float(row['f1_macro']))
        classifier_scores = lexical[key]
        if classifier not in classifier_scores or score > classifier_scores[classifier]:
            classifier_scores[classifier] = score

    rows = []
    for (kind, tokenizer, stop, word, char), scores in lexical.items():
        rows.append([
            {'word': 'Word', 'char': 'Character', 'word_char': 'Hybrid'}[kind],
            tokenizer if kind != 'char' else '—',
            ('Drop' if stop == 'True' else 'Keep') if kind != 'char' else '—',
            ('1' if word == 1 else f'1–{word}') if kind != 'char' else '—',
            f'3–{char}' if kind != 'word' else '—',
            *(' / '.join(map(percent, scores[clf])) for clf in ('nb', 'logreg', 'svm')),
        ])
    write_table('lexical_grid', 'Best validation accuracy / macro-F1 within each lexical '
                'preprocessing setting (percent).', 'lccccrrr',
                ('Features', 'Tokenizer', 'Stop words', 'Word', 'Char.', 'NB', 'LR', 'SVM'),
                rows, placement='H')
    write_table('frozen_grid', 'All frozen BGE validation configurations. Scores are in percent.',
                'lcrrrrrr',
                ('Head', 'Scaled', 'C', 'Accuracy', 'Macro P', 'Macro R', 'Macro F1', 'Fit (s)'),
                frozen, placement='H')


def write_training_tables():
    summary = []
    rows = []
    for candidate in read_csv(RESULTS / 'neural_candidates.csv'):
        head = 'Random' if candidate['initialisation'] == 'random head' else 'Warm LR'
        history = read_csv(ROOT / candidate['directory'] / 'history.csv')
        coefficient, power = f"{float(candidate['lr']):.0e}".split('e')
        learning_rate = Tex(rf'\({coefficient}\times10^{{{int(power)}}}\)')
        summary.append([
            head, learning_rate, f"{len(history)}/{candidate['max_epochs']}",
            candidate['best_epoch'], percent(candidate['validation_accuracy']),
            percent(candidate['validation_f1']),
        ])
        for epoch in history:
            rows.append([
                head, epoch['epoch'], f"{float(epoch['train_loss']):.5f}",
                *(percent(epoch[k]) for k in METRICS), f"{float(epoch['seconds'])/60:.2f}",
            ])
    write_table('neural_summary', 'Banking77 neural checkpoint selection on Colab. '
                'Validation metrics are in percent.', 'lcrrrr',
                ('Head', 'Encoder LR', 'Epochs run', 'Best epoch', 'Accuracy', 'Macro F1'), summary)
    write_table('epochs', 'Banking77 neural training history. Validation scores are in percent. '
                'Elapsed time is cumulative within each run.', 'lrrrrrrr',
                ('Head', 'Epoch', 'Fit loss', 'Accuracy', 'Macro P', 'Macro R', 'Macro F1', 'Min.'),
                rows, placement='H')

    dimensions = json.loads((RESULTS / 'integrity.json').read_text(encoding='utf-8'))['sparse']
    manifest = json.loads((ROOT / 'features/manifest.json').read_text(encoding='utf-8'))
    files = [(f"{item['artifact']}.h5", item['dimensions']) for item in dimensions]
    files.extend((f'bge_{split}.npy', 384) for split in ('fit', 'val', 'test'))
    write_table('feature_files', 'Dimensions and sizes of the saved Banking77 feature matrices.',
                'lrr', ('Feature file', 'Columns', 'MiB'),
                [[Tex(r'\texttt{' + escape(name) + '}'), f'{columns:,}', f"{manifest[name]['bytes']/1024**2:.2f}"]
                 for name, columns in files], placement='H')


def write_test_diagnostics(banking):
    def calibration(value):
        return f'{float(value):.5f}' if value else '—'

    write_table('test_diagnostics',
                'Banking77 test macro-F1 intervals, probability metrics and prediction time.',
                'lrrrrr', ('Family', 'Macro F1 (%)', '95% interval (%)', 'Brier', 'ECE', 'Time (ms)'),
                [[FAMILY_LABELS[row['family']], percent(row['f1_macro']),
                  f"[{percent(row['f1_ci_low'])}, {percent(row['f1_ci_high'])}]",
                  calibration(row['brier']), calibration(row['ece']),
                  f"{1000*float(row['test_prediction_seconds']):,.2f}"]
                 for row in banking], placement='H')

    def signed_points(value):
        return f'{100 * float(value):+.2f}'

    paired = {
        row['other']: [FAMILY_LABELS[row['other']], signed_points(row['delta_mean']),
                       f"[{signed_points(row['ci_low'])}, {signed_points(row['ci_high'])}]"]
        for row in read_csv(RESULTS / 'paired.csv')
    }
    paired_caption = 'Paired Banking77 test macro-F1 gains for fine-tuned BGE in percentage points.'
    paired_headings = ('Compared with', 'Mean gain', '95% paired interval')
    write_table('paired_summary', paired_caption, 'lrr', paired_headings,
                [paired[name] for name in ('word_char_svm', 'bge_logreg', 'bge_svm')], placement='H')
    write_table('paired_full', paired_caption, 'lrr', paired_headings, paired.values(), placement='H')

    labels = json.loads((ROOT / 'features/labels.json').read_text(encoding='utf-8'))
    intent_rows = {row['']: row for row in read_csv(RESULTS / 'finetuned_bge_classes.csv')}
    intents = [
        [label.replace('_', ' '),
         *(percent(intent_rows[label][key]) for key in ('precision', 'recall', 'f1-score')),
         int(float(intent_rows[label]['support']))]
        for label in labels
    ]
    for part, rows in enumerate((intents[:39], intents[39:]), start=1):
        write_table(f'intents_{part}', f'Banking77 fine-tuned BGE test performance by intent '
                    f'(part {part} of 2). Scores are in percent.', r'P{.54\linewidth}rrrr',
                    ('Intent', 'Precision', 'Recall', 'F1', 'Support'), rows, placement='H')


def main():
    GENERATED.mkdir(exist_ok=True)
    selected = json.loads((RESULTS/'selected.json').read_text(encoding='utf-8'))
    rows = []
    for family, cfg in selected.items():
        representation = cfg['representation']
        tokenizer = cfg['tokenizer'] if representation in ('word','word_char') else '—'
        stop = ('Drop' if cfg['stop_words'] else 'Keep') if tokenizer != '—' else '—'
        word = ('1' if cfg['max_ngram'] == 1 else f"1–{cfg['max_ngram']}") if tokenizer != '—' else '—'
        char = f"3–{cfg['char_max']}" if representation in ('char','word_char') else '—'
        rows.append([FAMILY_LABELS[family], tokenizer, stop, word, char,
                     f"{cfg['param']:g}", percent(cfg['accuracy']), percent(cfg['f1_macro'])])
    write_table('selected', 'Banking77 validation winners. Parameter is alpha for NB and C otherwise.',
                'lccccrrr', ('Family', 'Tokenizer', 'Stop words', 'Word', 'Char.', 'Param.', 'Val. Acc.', 'Val. F1'),
                rows)

    banking = read_csv(RESULTS / 'test_results.csv')
    write_table('banking_test', 'Banking77 held-out results in percent on the 3,076 official test queries.',
                'lrrrr', ('Family', 'Accuracy', 'Macro P', 'Macro R', 'Macro F1'),
                [[FAMILY_LABELS[row['family']], *(percent(row[k]) for k in METRICS)] for row in banking],
                placement='H')

    write_cross_dataset(banking)

    ablations = read_csv(RESULTS / 'ablation.csv')
    anchor_f1 = float(ablations[0]['f1_macro'])
    write_table('ablations', 'Controlled hybrid-SVM ablations on Banking77 validation. Scores are in percent.',
                'lrrrrr', ('Change from anchor', 'Accuracy', 'Macro P', 'Macro R', 'Macro F1', 'F1 gap (pp)'),
                [[row['variant'].replace('_', ' ').capitalize(), *(percent(row[k]) for k in METRICS),
                  f"{100*(float(row['f1_macro'])-anchor_f1):+.2f}"]
                 for row in ablations], placement='H')
    confusions = read_csv(RESULTS / 'top_confusions.csv')[:6]
    write_table('confusions', 'Six frequent off-diagonal errors of the selected Banking77 model.',
                r'P{.46\linewidth}P{.35\linewidth}r', ('True intent', 'Predicted intent', 'Count'),
                [[row['true'].replace('_', ' '), row['predicted'].replace('_', ' '), row['count']]
                 for row in confusions], placement='H')
    write_validation_tables()
    write_training_tables()
    write_test_diagnostics(banking)
    write_eda_and_error_tables()
    make_figures(banking)


if __name__ == '__main__':
    main()
