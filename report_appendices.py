"""Detailed methods, execution contracts and complete numerical appendices."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def append_details(report, root):
    root=Path(root)
    results=root/'reports/results'
    eda=json.loads((results/'eda.json').read_text())
    report.page('Appendix A. Additional corpus statistics')
    values=[
        ['Source training rows before overlap filtering',eda['n_fit']+eda['n_val']+eda['removed_from_fit']+eda['removed_from_val']],
        ['Source test rows',eda['n_test']],
        ['Exact duplicates within source train / test',f'{eda["train_duplicates"]} / {eda["test_duplicates"]}'],
        ['Maximum fit word count',eda['length_max']],
        ['Share of vocabulary occurring once',f'{100*eda["hapax_share"]:.2f}%'],
        ['Fit queries containing detected negation',f'{100*eda["negation_share"]:.2f}%'],
    ]
    report.table(pd.DataFrame(values,columns=['Statistic','Value']),[.72,.28],font=9)
    report.text('The pinned MTEB snapshot is used throughout. Long queries are retained; length is handled by documented truncation rather than deleting them as outliers. Vocabulary singleton share is descriptive: TF-IDF subsequently applies min_df=2. Negation detection is a regex audit and is not treated as an additional classifier feature.')
    frequencies=pd.DataFrame([(word,count) for word,count in eda['top_words']],columns=['Frequent word','Fit occurrences'])
    report.table(frequencies,[.60,.40],font=8)
    report.text('Counts include stop words and repeated occurrences within a query. The main EDA figure instead shows content-word frequencies after excluding the standard English stop-word list for display. Both views derive from fit data; neither uses test labels to choose vocabulary.')
    report.page('Appendix A. Processing flow in detail')
    steps=[
        ('A1. Acquire and identify the corpus',
         'load_corpus downloads the pinned mteb/banking77 revision. Each example supplies text and an integer label. The label mapping is recovered from the dataset metadata or label_text column, ordered by integer ID. Missing text and cleaned blank strings are excluded and counted. No synthetic examples or external training labels are added.'),
        ('A2. Clean and audit',
         'clean_text repairs HTML entities, strips markup, replaces backslashes with spaces and collapses whitespace. It does not stem or lemmatise words. Original casing is retained for the pretrained tokenizer. Classical word vectorizers apply lowercase during their own transformation. Exact text equality is audited after cleaning; this does not establish semantic deduplication.'),
        ('A3. Construct development partitions',
         'The source training rows are stratified by label into fit and validation with test_size=0.15 and random_state=42. Development texts matching a test text are excluded without using test labels. Fit rows matching retained validation texts are then excluded. The official test partition remains in its original order. The same final partitions feed every model.'),
        ('A4. Freeze row identity and labels',
         'prepare writes features/splits.csv with split, row index, cleaned text, label and text SHA-256; labels.json defines class names. y_fit.npy, y_val.npy and y_test.npy store aligned labels. A training fingerprint hashes fit/validation texts, labels and label mapping. Test labels are excluded from this checkpoint-cache identity.'),
        ('A5. Explore fit data',
         'run_eda counts regex word tokens, examples per label, vocabulary, singleton words, negation occurrences and frequent terms. It reports length mean, median, 95th percentile and maximum. Plots show sorted class counts, the word-length histogram and frequent content words. The stop-word-filtered frequency plot is descriptive and does not change the training preprocessing choice.'),
        ('A6. Build classical representations',
         'For each configured representation, the vectorizer is fitted once on fit texts and transforms validation. Word and hybrid configurations vary regex/whitespace tokenization, stop-word removal and word n-grams. Character features use boundary-aware char_wb n-grams. NB smoothing or linear-model C is varied while holding the current feature matrix fixed.'),
        ('A7. Save and read features',
         'For each selected lexical family, the fit-trained vectorizer transforms fit, validation and test. save_sparse writes compressed CSR data, indices, indptr, shape and labels to HDF5. load_sparse reconstructs CSR matrices; the final classifier is fitted to that read-back matrix. Frozen BGE vectors are similarly saved to .npy and reloaded before linear-head training.'),
        ('A8. Train modern feature heads',
         'Frozen BGE runs in inference mode, uses the final CLS token and normalises its 384-dimensional vector. Token truncation is fixed at 64. Attention masks hide dynamic or fixed padding. Logistic Regression and Linear SVM operate on the read-back arrays, with optional StandardScaler fitted only on fit vectors.'),
        ('A9. Adapt the neural model',
         'Random-head candidates and a fit-trained-logistic-head candidate jointly update the encoder and classifier. A seeded permutation defines each epoch. Each batch performs forward pass, cross-entropy, zeroing of previous gradients, backpropagation, gradient clipping, AdamW update and schedule update. Evaluation mode disables dropout for validation. Checkpoint selection never uses per-epoch test scores.'),
        ('A10. Select, evaluate and analyse',
         'Within each family, validation Accuracy is maximised, breaking ties by macro-F1. The same rule selects the neural candidate and deployment family. The selected models predict the common test rows. Evaluation writes aggregate and per-class metrics, predictions, probabilities where available, shared bootstrap resamples, paired differences, confusion counts and misclassified texts.'),
        ('A11. Verify and reproduce',
         'Diagnostics compare saved models with their selected validation records, inspect convergence, check feature shapes and norms, and audit padding. The submission verifier recomputes test metrics from saved predictions, checks hashes and exact split separation, runs regression tests and checks notebook/source equality. Unknown administrative facts and hosted-runtime checks remain explicitly separate from numerical verification.'),
    ]
    for title,text in steps:
        report.text(title,True)
        report.text(text)

    report.page('Appendix B. Model objectives and updates')
    selection=json.loads((results/'neural_selection.json').read_text())
    config=json.loads((root/selection['directory']/'encoder_config/config.json').read_text())
    report.table(pd.DataFrame([
        ['Transformer layers',config['num_hidden_layers']],
        ['Hidden dimensions / attention heads',f'{config["hidden_size"]} / {config["num_attention_heads"]}'],
        ['Feed-forward intermediate dimensions',config['intermediate_size']],
        ['Tokenizer vocabulary size',config['vocab_size']],
        ['Experiment token budget / label count','64 / 77'],
    ],columns=['Encoder architecture property','Value']),[.72,.28],font=9)
    report.text('Architecture values are read from the selected checkpoint\'s saved encoder configuration. The experiment truncates at 64 tokens even if the underlying encoder supports a longer positional range. The task head maps the final CLS representation to 77 scores; the warm-start variant first applies L2 normalisation.')
    report.text('Multinomial Naive Bayes',True)
    report.text('For class k and nonnegative feature vector x, the predicted class maximises log P(k) + sum_j x_j log theta_kj. Additive smoothing estimates theta_kj from fit feature mass with alpha added to every feature. On TF-IDF, the inputs are fractional feature weights rather than literal token counts; the method remains a useful empirical baseline, while its count-generating interpretation is approximate.')
    report.text('Multinomial Logistic Regression',True)
    report.text('A class score is z_k=w_k^T x+b_k. Softmax gives p_k=exp(z_k)/sum_c exp(z_c). Optimisation minimises cross-entropy with L2 regularisation controlled by inverse strength C. All 77 classes are fitted jointly. Increasing C reduces regularisation; a larger C does not guarantee better validation accuracy. The probability vector sums to one, but this property alone does not establish calibration.')
    report.text('Linear Support Vector Machine',True)
    report.text('LinearSVC uses one-versus-rest binary objectives by default. For each binary target y in {-1,+1}, squared hinge loss is max(0,1-y(w^T x+b)) squared, together with L2 regularisation. The predicted class has the largest decision score. LinearSVC does not supply calibrated probabilities, so the implementation does not invent probabilities or report probability-based calibration scores for it.')
    report.text('Supervised Transformer adaptation',True)
    report.text('Let h_theta(t) be the last-layer CLS state of tokenised query t. A random-head candidate computes z=W*dropout(h_theta(t))+b. The warm-start candidate applies L2 normalisation to h before dropout. Its initial W,b come from fit-trained frozen-feature Logistic Regression. Cross-entropy -log p_y updates both theta and W,b. This differs from frozen extraction, in which theta is never updated.')
    report.text('AdamW, gradient clipping and scheduling',True)
    report.text('AdamW maintains exponential first and second gradient moments and applies a decoupled weight-decay term. Gradient norm clipping at 1 limits unusually large updates. Linear warm-up increases the learning rate during the first 10% of planned steps; linear decay then reduces it towards zero. The plan uses the epoch cap, even if patience stops training earlier. Validation is evaluated once per completed epoch. The best checkpoint is saved atomically and reloaded for final evaluation.')
    report.text('Warm-start scale absorption',True)
    report.text('If a linear head was trained on StandardScaler output (x-mu)/s, its logits can be reproduced without a separate scaler by W_new=W/s and b_new=b-W_new*mu. The implementation applies this algebra when needed. If no scaler was selected, the original coefficients and intercept are copied directly. The stored initial validation score documents the starting point before any neural updates.')

    report.page('Appendix C. Module input/output contracts')
    contracts=[
        ['data.load_corpus','Dataset name and quick/full mode','Corpus: text/y by split, labels, length budget and quality counts'],
        ['data.run_eda','Corpus and figure directory','EDA statistics and saved descriptive figure'],
        ['experiment.vectorizer','Representation, tokenizer, stop words and n-grams','Fit-capable word, character or hybrid transformer'],
        ['features.save/load_sparse','Sparse matrices, labels and HDF5 path','Compressed feature file / restored CSR matrices'],
        ['features.encode_bge','Texts, token length, padding and batch size','Frozen normalised float32 arrays by split'],
        ['models.make_classifier','Classifier name, alpha/C, optional scaling','An unfitted NB, LR or Linear SVM pipeline'],
        ['experiment.baseline_search','Corpus and configurable search options','Validation grid, selected family records, saved features/models'],
        ['finetune.train_candidate','Corpus, encoder, LR, epoch cap and optional head','History, best checkpoint, tokenizer and selection metadata'],
        ['finetune.evaluate_candidate','Corpus and selected checkpoint directory','Restoration check and test probabilities'],
        ['experiment.evaluate','Selected family files and optional neural directory','Test metrics, predictions, intervals, class reports and errors'],
        ['diagnostics.run_diagnostics','Corpus and saved artifact directory','Integrity, convergence, lengths, padding and ablation records'],
        ['verify_submission.verify','Completed output directory','Numerical/source checks and separate readiness declarations'],
    ]
    for start in range(0,len(contracts),6):
        if start:report.page('Module contracts continued')
        report.table(pd.DataFrame(contracts[start:start+6],columns=['Function','Input','Output']),[.30,.30,.40],font=8)

    report.page('Appendix D. Extracted feature inventory')
    manifest=json.loads((root/'features/manifest.json').read_text())
    selected=json.loads((results/'selected.json').read_text())
    rows=[]
    for name,cfg in selected.items():
        if name.startswith('bge_'):continue
        filename=name+'.h5'
        rows.append([filename,str(cfg['dimensions']),f'{manifest[filename]["bytes"]/1048576:.2f}'])
    for split in ('fit','val','test'):
        filename=f'bge_{split}.npy'
        rows.append([filename,'384',f'{manifest[filename]["bytes"]/1048576:.2f}'])
    report.table(pd.DataFrame(rows,columns=['Saved representation','Columns','MiB']),[.58,.20,.22],font=8)
    report.text('HDF5 files contain fit, validation and test groups, each with its label array. NumPy vector files store one split per file. labels.json and y_*.npy preserve the label interpretation. manifest.json records the exact SHA-256 and byte size of each feature artifact. Files are attached locally; repository source can reproduce them from the pinned public data and encoder.')

    validation=pd.read_csv(results/'validation.csv')
    for family,frame in validation.groupby('family',sort=False):
        for start in range(0,len(frame),24):
            report.page('Appendix E. Search: '+family)
            part=frame.iloc[start:start+24]
            records=[]
            for _,r in part.iterrows():
                if r.representation=='bge':
                    preprocessing='scaled' if str(r.scale).lower()=='true' else 'unscaled'
                elif r.representation=='char':
                    preprocessing=f'char 3-{int(r.char_max)}'
                else:
                    preprocessing=f'{r.tokenizer}; SW={r.stop_words}; word 1-{int(r.max_ngram)}'
                records.append([preprocessing,f'{r.param:g}',f'{100*r.accuracy:.2f}',f'{100*r.f1_macro:.2f}',f'{r.fit_seconds:.2f}'])
            report.table(pd.DataFrame(records,columns=['Preprocessing','alpha / C','Val Acc %','Val F1 %','Fit s']),[.42,.14,.15,.15,.14],font=8)
            report.text(f'Rows {start+1}-{start+len(part)} of {len(frame)} for this family. Selection maximises validation Accuracy, then macro-F1. Fit times cover the classifier solve on the current representation, excluding feature extraction. Complete unrounded records are in reports/results/validation.csv.')

    candidates=pd.read_csv(results/'neural_candidates.csv')
    for _,candidate in candidates.iterrows():
        report.page('Appendix F. Neural epoch history')
        report.text(f'Candidate: {candidate.directory}. Initial head: {candidate.initialisation}. Encoder learning rate: {candidate.lr:g}. Epoch cap: {int(candidate.max_epochs)}; batch size: {int(candidate.batch_size)}. Selected epoch: {int(candidate.best_epoch)}.')
        history=pd.read_csv(root/candidate.directory/'history.csv')
        view=history[['epoch','train_loss','accuracy','f1_macro','seconds']].copy()
        view['epoch']=view.epoch.astype(int)
        for col in ('accuracy','f1_macro'):view[col]=view[col].map(lambda v:f'{100*v:.2f}')
        view['train_loss']=view.train_loss.map(lambda v:f'{v:.5f}')
        view['seconds']=view.seconds.map(lambda v:f'{v/60:.2f}')
        view.columns=['Epoch','Fit loss','Val Acc %','Val F1 %','Elapsed min']
        report.table(view,[.14,.22,.21,.21,.22],font=8)
        report.text('Elapsed time is cumulative within this training/validation loop. The selected checkpoint can precede the final epoch. Its restored validation probabilities are independently compared with the probabilities saved at selection time before scoring test.')

    deployment=json.loads((results/'deployment_selection.json').read_text())['family']
    report.page('Appendix G. Probabilities and calibration')
    metrics=pd.read_csv(results/'test_results.csv')
    view=metrics[metrics.brier.notna()][['family','brier','ece']].copy()
    for col in ('brier','ece'):view[col]=view[col].map(lambda v:f'{v:.5f}')
    view.columns=['Probability model','Brier','ECE (15 bins)']
    report.table(view,[.50,.25,.25],font=8)
    report.text('The multiclass Brier score is the mean over test queries of the sum over classes of (predicted probability minus one-hot target) squared. ECE groups the maximum class probability into 15 equal-width bins; it averages the absolute difference between bin accuracy and bin mean confidence, weighted by bin frequency. Lower values indicate better probability agreement under these definitions. Neither metric is used for model selection here.')
    report.text('Only NB, Logistic Regression and the neural softmax produce probabilities. Linear SVM rows are omitted because decision scores are not calibrated probabilities. No test-fitted calibration transform is applied. These observations are conditional on this benchmark distribution and do not establish calibration on new traffic.')
    probability=results/'finetuned_bge_proba.npy'
    if probability.exists():
        p=np.load(probability)
        y=np.load(root/'features/y_test.npy')
        confidence=p.max(1)
        correct=p.argmax(1)==y
        bins=np.minimum((confidence*15).astype(int),14)
        means=[(float(confidence[bins==b].mean()),float(correct[bins==b].mean()),int((bins==b).sum())) for b in np.unique(bins)]
        fig,ax=plt.subplots(figsize=(7,4))
        ax.plot([0,1],[0,1],color='.6',linestyle='--',label='Perfect agreement')
        ax.scatter([v[0] for v in means],[v[1] for v in means],s=[max(12,v[2]/6) for v in means],color='black')
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean maximum probability',ylabel='Empirical accuracy',title='Fine-tuned BGE: test reliability by confidence bin')
        ax.legend()
        ax.grid(alpha=.2)
        fig.tight_layout()
        path=root/'reports/figures/reliability.png'
        fig.savefig(path,dpi=180)
        plt.close(fig)
        report.image(path,.30)
        report.text('Each point is a nonempty confidence bin; its size reflects the number of queries in that bin. Sparse bins can have unstable empirical accuracies. The neural model shown is the validation-selected neural candidate, regardless of the overall deployment-family choice.')
    classes=pd.read_csv(results/f'{deployment}_classes.csv',index_col=0).iloc[:77]
    for start in range(0,len(classes),26):
        report.page('Appendix H. All intent-level test results')
        view=classes.iloc[start:start+26][['precision','recall','f1-score','support']].reset_index()
        for col in ('precision','recall','f1-score'):view[col]=view[col].map(lambda v:f'{100*v:.2f}')
        view['support']=view.support.astype(int)
        view.columns=['Intent','P %','R %','F1 %','N']
        report.table(view,[.48,.13,.13,.13,.13],font=8)
        report.text('Validation-selected deployment family: '+deployment+'. N is the actual number of test examples with the given true label. These rows follow label-ID order; complete reports for the other fitted families are supplied as separate CSV files.')
