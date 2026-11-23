"""One content model: compact academic PDF preview and editable XeLaTeX source.

The PDF uses a local renderer; compiling main.tex is a separate explicit step.
No training, remote services or telemetry are used by this script.
"""
import json
import shutil
import textwrap
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reports/report'
FIG=OUT/'figures'
SEC=OUT/'sections'
for p in (OUT,FIG,SEC):p.mkdir(parents=True,exist_ok=True)
R=ROOT/'reports/results'
load=lambda name:json.loads((R/name).read_text(encoding='utf-8'))
eda=load('eda.json'); selected=load('selected.json')
test=pd.read_csv(R/'test_results.csv')
neural=pd.read_csv(R/'neural_candidates.csv')
ablation=pd.read_csv(R/'ablation.csv')
paired=pd.read_csv(R/'paired.csv')
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':11})
fmt=lambda x:f'{100*float(x):.2f}'

def chart(name,make,size=(7.2,3.8)):
    fig,ax=plt.subplots(figsize=size)
    make(ax)
    fig.tight_layout()
    fig.savefig(FIG/(name+'.png'),dpi=180)
    fig.savefig(FIG/(name+'.pdf'))
    plt.close(fig)

splits=pd.read_csv(ROOT/'features/splits.csv')
fit=splits[splits.split=='fit']
def eda_plot(ax):
    counts=fit.label.value_counts().sort_values(ascending=False)
    ax.bar(range(77),counts.values,color='#35678a')
    ax.set(xlabel='Intent rank',ylabel='Fit queries',title='Fit-set class distribution')
chart('class_balance',eda_plot,(7.2,2.8))
from modules.data import tokenize
lengths=fit.text.map(lambda t:len(tokenize(t)))
def length_plot(ax):
    ax.hist(lengths,bins=30,color='#35678a',edgecolor='white')
    ax.axvline(29,color='#a13c32',ls='--',label='95th percentile = 29 words')
    ax.set(xlabel='Words per query',ylabel='Queries',title='Query length distribution');ax.legend(fontsize=9)
chart('length',length_plot,(7.2,2.8))
def words_plot(ax):
    words,counts=zip(*eda['top_content_words'][:12])
    ax.barh(words[::-1],counts[::-1],color='#35678a')
    ax.set(xlabel='Occurrences in fit data',title='Frequent content words')
chart('frequencies',words_plot)
def result_plot(ax):
    t=test.sort_values('validation_accuracy')
    ax.barh(t.family,t.f1_macro*100,color=['#a13c32' if n=='finetuned_bge' else '#35678a' for n in t.family])
    ax.errorbar(t.f1_macro*100,np.arange(len(t)),xerr=np.array([t.f1_macro-t.f1_ci_low,t.f1_ci_high-t.f1_macro])*100,fmt='none',ecolor='black',capsize=2)
    ax.set(xlabel='Test macro-F1 (%) with 95% bootstrap interval',xlim=(75,100),title='Order determined by validation ranking')
chart('comparison',result_plot,(7.2,4.4))
def ab_plot(ax):
    ax.barh(ablation.variant.iloc[::-1],ablation.f1_macro.iloc[::-1]*100,color='#35678a')
    ax.set(xlabel='Validation macro-F1 (%)',xlim=(80,92),title='Controlled Linear SVM ablations (C = 3)')
chart('ablation',ab_plot)
fig,axes=plt.subplots(1,2,figsize=(7.2,3.3))
for _,r in neural.iterrows():
    h=pd.read_csv(ROOT/r.directory/'history.csv')
    name='Warm head' if r.initialisation!='random head' else 'Random head'
    axes[0].plot(h.epoch,h.train_loss,'o-',ms=3,label=name)
    axes[1].plot(h.epoch,h.accuracy*100,'o-',ms=3,label=name)
axes[0].set(xlabel='Epoch',ylabel='Fit cross-entropy')
axes[1].set(xlabel='Epoch',ylabel='Validation Accuracy (%)')
for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(FIG/'training.png',dpi=180);fig.savefig(FIG/'training.pdf');plt.close(fig)
for name in ('pipeline','confusion'):
    shutil.copy2(ROOT/'reports/figures'/f'{name}.png',FIG/f'{name}.png')

# Each page is an intentional unit of explanation, rather than a raw result dump.
pages=[]
def page(title,*blocks):pages.append((title,list(blocks)))
def p(s):return ('p',s)
def table(headers,rows,widths=None):return ('table',(headers,rows,widths))
def image(name,caption,height=.29):return ('image',(name,caption,height))
def math(s):return ('math',s)
def blank(label,height=.18):return ('blank',(label,height))

page('MACHINE LEARNING',p('Ho Chi Minh City University of Technology, VNU-HCM\nFaculty of Computer Science and Engineering\nSemester I, academic year 2026-2027'),
     p('ASSIGNMENT REPORT — TASK 2: TEXT DATA'),p('Banking77 Intent Classification\nTF-IDF, frozen BGE-small and supervised Transformer fine-tuning'),
     table(['Course code','Instructor','Group'],[['CO3117','','']],[.22,.40,.38]),
     table(['Student name','Student ID','Email'],[['','',''],['','','']],[.38,.22,.40]),
     p('Submitted by: _______________________________________\nDate: ______________________________________________'))
page('Contents and abstract',table(['Part','Topic','Page'],[
['1','Problem and assignment coverage','3'],['2','Background and model objectives','4'],['3','Dataset and exploratory analysis','5–6'],
['4','Preprocessing and pipeline','7–8'],['5','TF-IDF and frozen embeddings','9–10'],['6','Deep learning and training','11–12'],
['7','Experimental protocol and results','13–15'],['8','Error analysis','16–17'],['9','Computation and reproducibility','18–19'],
['10','Conclusions and limitations','20'],['11','Group work and evidence','21'],['','References','22']],[.12,.73,.15]),
     p('Abstract. This study compares lexical and semantic representations for 77-class English banking intent classification. Word, character and hybrid TF-IDF are evaluated with Multinomial Naive Bayes, Logistic Regression and Linear SVM. Frozen BGE-small vectors are saved as NumPy arrays and read back by linear classifiers. A supervised Transformer extension jointly adapts the encoder and a classification head. The study uses 8,488 fit, 1,498 validation and 3,076 test queries, with exact cross-split overlaps removed from development. Across 269 classical configurations and two neural candidates, validation Accuracy selects the models, with macro-F1 breaking ties. The selected fine-tuned BGE reaches 93.79% test Accuracy and 93.78% macro-F1. Saved features, configurations and predictions support reproduction.'))
page('1. Problem and assignment coverage',p('Given a customer query, predict one of 77 known banking intents. This is single-label, closed-set classification. Several intents concern the same service but differ in status, direction or timing, making Banking77 more demanding than broad topic recognition [1,2].'),
     table(['Brief requirement','Implementation'],[
['Diverse text dataset','Banking77; 77 intent classes and over 13,000 source queries'],['EDA','Class counts, word lengths, vocabulary and frequent words'],
['Traditional representation','Word/character TF-IDF and their concatenation'],['Modern representation','384-dimensional frozen BGE-small CLS embeddings'],
['Save and reuse features','Sparse HDF5 and dense NumPy files, loaded before fitting'],['Configurable pipeline','Tokenization, stop words, n-grams, padding and classifiers'],
['Comparison and analysis','Validation search, held-out metrics, ablations and errors'],['Deep-learning extension','Joint encoder/head fine-tuning with validation selection'],
['Deliverables','Colab notebook, modules, PDF, features and result files']],[.35,.65]),
     p('Research questions: Do character features improve a word baseline? Do frozen semantic vectors improve lexical features? Does supervised adaptation justify its additional computation? The report prioritizes these questions; exhaustive grids and all class reports remain in the supplied CSV files.'),
     p('The brief allocates 40% to the traditional pipeline, 25% to experiments and analysis, 20% to reporting, 10% to deliverables and 5% to collaboration. Deep learning and GitHub publication offer separate bonuses. No minimum Accuracy is specified [7].'))
page('2. Background and model objectives',p('TF-IDF assigns greater weight to terms that are frequent in one query but less common across fit documents. With sublinear term frequency and smoothed inverse document frequency [3],'),
     math(r'w_{t,d}=(1+\log \mathrm{tf}_{t,d})\left[\log\frac{1+N}{1+\mathrm{df}_t}+1\right]'),
     p('Each word or character block is L2-normalized. Terms observed in fewer than two fit documents are removed. A hybrid vector concatenates two independently normalized blocks; its norm is sqrt(2) when both blocks are nonzero.'),
     p('Multinomial NB predicts the class maximizing log P(k) plus the weighted log feature likelihoods. Additive smoothing alpha prevents zero likelihoods. TF-IDF supplies fractional feature weights, so NB is an empirical baseline rather than a literal count-generating model.'),
     p('Logistic Regression learns 77 linear class scores and minimizes regularized multinomial cross-entropy. Softmax converts the scores to probabilities. Linear SVM instead fits one-versus-rest squared-hinge objectives and predicts the largest class score. Larger C weakens regularization. Linear SVM does not produce calibrated probabilities.'),
     math(r'p(y=k\mid x)=\frac{\exp(w_k^T x+b_k)}{\sum_c\exp(w_c^T x+b_c)}'),
     p('Frozen embeddings reuse a pretrained encoder without gradient updates. Fine-tuning uses task labels to adapt both its representations and the classification head. These approaches are compared under the same data split, rather than assuming a neural model must be better.'))
page('3. Dataset and quality control',table(['Property','Observed value'],[
['Pinned source','mteb/banking77 on Hugging Face'],['Source train / test rows','9,993 / 3,076'],['Final fit / validation / test','8,488 / 1,498 / 3,076'],
['Labels','77'],['Fit examples per label','30–159'],['Missing or blank train / test','0 / 0'],['Within-source exact duplicates','0 in train; 0 in test'],['Cross-split exclusions','6 fit rows; 1 validation row']],[.52,.48]),
     image('class_balance','Fit class counts, sorted by frequency. The imbalance is retained rather than corrected using test information.',.26),
     p('The exact MTEB snapshot differs from some original Banking77 releases. Counts and scores should not be compared as if all releases use the same rows. Development rows are split 85/15 with stratification and seed 42. Exact cleaned-text matches against test are removed from development, then fit matches against validation are removed. Test order and membership remain unchanged.'),
     p('Overlap filtering uses text equality, not test labels. It does not eliminate semantic duplicates or establish that the public encoder never encountered benchmark content.'))
page('3.1 Exploratory analysis',image('length','Most queries are short; a small tail contains longer requests.',.24),
     image('frequencies','Frequent content words after removing standard English stop words for display only.',.28),
     p(f'The fit corpus has {eda["vocabulary"]:,} regex word types. Mean query length is {eda["length_mean"]:.2f} words, median 10, 95th percentile 29 and maximum 79. Singleton words account for {100*eda["hapax_share"]:.2f}% of the vocabulary; {100*eda["negation_share"]:.2f}% of fit queries contain detected negation.'),
     p('Card, account, money and transfer occur across many labels. Useful distinctions therefore depend on context and combinations rather than one frequent noun. Word bigrams preserve local phrases, while character fragments can share evidence across word forms. Stop-word removal is tested because short function words and negation may matter for intent.'))
page('4. Preprocessing and split integrity',p('Cleaning repairs HTML entities, removes markup and backslashes, and collapses whitespace. Missing or empty cleaned text is excluded and counted. Text casing is retained for the pretrained tokenizer; classical vectorizers apply lowercase internally. Stemming and lemmatization are not applied.'),
     table(['Setting','Options or rule'],[['Word tokenizer','Regex tokens retaining contractions; whitespace split'],['Stop words','Retain or remove scikit-learn English stop words'],['Word n-grams','Unigrams or unigrams+bigrams'],['Character n-grams','char_wb 3–5; pure-character alternative 3–6'],['Document frequency','min_df = 2; fitted only on fit data'],['BGE tokenization','Pinned pretrained tokenizer; truncation at 64 tokens'],['Padding','Dynamic or fixed; attention masks retained']],[.32,.68]),
     p('A subword audit found mean length 16.19 tokens, P95 36 and maximum 98, including special tokens. Only 24 fit queries (0.28%) exceed the 64-token budget. A measured dynamic/fixed-padding check verifies numerical agreement on the same sampled texts.'),
     p('Vocabulary, IDF values and optional StandardScaler parameters are learned exclusively from fit rows. Validation is used to select configurations and checkpoints. The test labels are used for the final comparison, not epoch-by-epoch selection.'),
     p('features/splits.csv records row order, cleaned text, labels and text SHA-256. A separate training fingerprint covers fit/validation texts, labels and the label mapping. Feature-file hashes support integrity checks after serialization.'))
page('4.1 Pipeline and saved representations',image('pipeline','Three experimental branches share cleaned data and fixed partitions. Learning uses fit data; validation selects; test evaluates.',.36),
     p('For each lexical family, the chosen fit-trained vectorizer transforms all three partitions. The resulting CSR matrices are stored in HDF5 groups containing data, indices, indptr, shape and labels. The final classifier is fitted to the matrices read back from those files.'),
     p('Frozen BGE embeddings are written as float32 .npy arrays and reloaded for Logistic Regression and Linear SVM. Their rows remain aligned with y_fit.npy, y_val.npy and y_test.npy. The neural branch instead saves a selected model checkpoint, local encoder configuration and tokenizer.'),
     table(['Representation','Storage and output'],[['Selected lexical features','9 .h5 files; fit/validation/test CSR matrices'],['Frozen BGE','bge_fit.npy, bge_val.npy, bge_test.npy; 384 columns'],['Labels and identity','labels.json, y_*.npy, splits.csv, manifest.json'],['Reusable models','Vectorizers/classifiers plus neural weights and tokenizer']],[.32,.68]))
lex=[]
for n,c in selected.items():
    if n.startswith('bge_'):continue
    lex.append([n,c['tokenizer'] if c['representation']!='char' else '—',str(c['stop_words']) if c['representation']!='char' else '—',str(c['param']),fmt(c['accuracy'])])
page('5. Traditional feature and classifier search',p('The search evaluates word-only, character-only and hybrid TF-IDF. Word and hybrid branches each use 2 tokenizers × 2 stop-word options × 2 word n-gram ranges. The character branch compares maximum character n-gram lengths 5 and 6.'),
     table(['Classifier','Searched hyperparameters'],[['Multinomial NB','alpha: 0.01, 0.03, 0.1, 0.3, 1, 3'],['Logistic Regression','C: 1, 4, 16, 64; max_iter: 2000'],['Linear SVM','C: 0.1, 0.3, 1, 3; max_iter: 5000']],[.33,.67]),
     table(['Selected family','Tokenizer','Remove SW','alpha/C','Val Acc %'],lex,[.32,.20,.18,.14,.16]),
     p('The lexical grid contains 252 configurations. Each representation/classifier family keeps its highest validation Accuracy, with macro-F1 breaking ties. The saved selected.json file identifies the exact n-gram settings and dimensions for every row. Pure character models ignore word-tokenizer and stop-word settings.'),
     p('These are validation-selected representatives, not the configurations with the highest observed test scores. The complete unrounded search remains in validation.csv.'))
page('5.1 Frozen BGE-small embeddings',p('BAAI/bge-small-en-v1.5 is a pretrained English sentence encoder [4]. It has a 384-dimensional hidden representation, 12 Transformer layers and 12 attention heads. The experiment uses the final CLS state followed by L2 normalization. The encoder runs in evaluation/inference mode with fixed parameters.'),
     math(r'x=\frac{h_{\mathrm{CLS}}}{\|h_{\mathrm{CLS}}\|_2},\qquad x\in\mathbb{R}^{384}'),
     table(['Linear head','Scale-aware C search'],[['Unscaled LR and SVM','0.003, 0.03, 0.3, 3, 30'],['StandardScaler + LR','0.0003, 0.003, 0.03, 0.3'],['StandardScaler + SVM','0.0003, 0.003, 0.03']],[.38,.62]),
     p('Seventeen configurations are tested. The smaller standardized-feature ranges account for a change in geometry and avoid impractical SVM solve times under weak regularization. Any scaler is fitted to fit vectors only. NB is excluded because dense BGE features can be negative.'),
     table(['Selected head','Scaling','C','Val Acc %','Val F1 %'],[[n,'Yes' if c.get('scale') else 'No',str(c['param']),fmt(c['accuracy']),fmt(c['f1_macro'])] for n,c in selected.items() if n.startswith('bge_')],[.27,.16,.15,.21,.21]),
     p('The frozen vectors are saved and read back before head fitting, satisfying the feature-persistence requirement independently of the deep-learning extension. Training and inference can reuse one encoder extraction across several small heads.'))
page('6. End-to-end deep learning',p('The supervised extension attaches dropout (0.1) and a 77-way linear head to BGE-small. Both the encoder and head receive gradients from the same cross-entropy objective. This is task adaptation rather than another frozen-feature classifier [5].'),
     math(r'z=W\operatorname{Dropout}(h_\theta(t))+b,\qquad\mathcal{L}=-\log p(y\mid t)'),
     table(['Training component','Configuration'],[['Optimizer','AdamW; weight decay 0.01'],['Encoder learning rate','2e-5 for random head; 1e-5 for warm head'],['Head learning rate','Five times the encoder learning rate'],['Schedule','10% linear warm-up, then linear decay'],['Batch / maximum length','32 queries / 64 tokens'],['Gradient clipping','Global norm 1.0'],['Checkpoint / patience','Validation Accuracy, then macro-F1 / 3 epochs'],['Seed / local device','42 / CPU']],[.39,.61]),
     p('The warm candidate uses normalized CLS and initializes its head from the fit-trained frozen-BGE Logistic Regression. If a scaler is present, it is absorbed into the head using W_new = W/s and b_new = b − W_new*mu. Its initial validation Accuracy is 91.79%, matching the frozen LR. Encoder and head are subsequently updated jointly.'),
     p('The two candidates differ in initialization, normalization and learning rate, so their comparison does not isolate one causal factor or prove a globally optimal architecture.'))
page('6.1 Neural training and checkpoint choice',table(['Initialization','Encoder LR','Cap','Best epoch','Val Acc %','Val F1 %'],[[('Warm LR head' if r.initialisation!='random head' else 'Random head'),f'{r.lr:g}',str(int(r.max_epochs)),str(int(r.best_epoch)),fmt(r.validation_accuracy),fmt(r.validation_f1)] for _,r in neural.iterrows()],[.27,.16,.10,.13,.17,.17]),
     image('training','Fit loss and validation Accuracy across completed epochs.',.29),
     p('The warm model peaks at epoch 4: 92.59% validation Accuracy and 92.40% macro-F1. Its epoch-5 Accuracy drops to 92.32%; the earlier checkpoint is therefore restored. This illustrates why the final epoch is not automatically the best model.'),
     p('The random-head run was interrupted during epoch 10. Nine fully evaluated epochs are available; the best saved checkpoint is epoch 8. No metric is reported for the unfinished epoch. The warm run completed all five planned epochs.'),
     p('Before held-out evaluation, the selected checkpoint is loaded from disk and its validation probabilities are compared with the saved selection-time probabilities. The measured maximum absolute difference is 0.0 on this CPU run. Test evaluation occurs only after neural selection.'))
page('7. Experimental protocol and metrics',p('A total of 269 classical configurations (252 lexical and 17 frozen-feature heads) and two neural candidates were examined. The same fit/validation/test partitions are used throughout. Configuration selection and deployment-family selection maximize validation Accuracy, breaking ties with macro-F1.'),
     math(r'\mathrm{Accuracy}=\frac{\#\mathrm{correct}}{N},\qquad F_{1,k}=\frac{2P_kR_k}{P_k+R_k}'),
     math(r'\mathrm{Macro\mbox{-}F1}=\frac{1}{77}\sum_{k=1}^{77}F_{1,k}'),
     p('Precision, recall and F1 are averaged over intent classes. Undefined divisions use zero. Macro-F1 averages class-level F1 values, not the harmonic mean of macro precision and macro recall. It complements Accuracy when class sizes differ.'),
     p('For uncertainty, 1,000 shared test bootstrap resamples are generated with seed 42. Percentile intervals describe test-sampling variation conditional on the fitted models. Paired differences use the same resamples for both models. These intervals exclude variation from training seeds, model search and pretraining.'),
     p('Earlier project iterations inspected this public test set. The final comparison follows validation-based selection, but the test is not an untouched confirmatory sample across the entire project history. No subsequent model selection is made from the errors shown below.'),
     table(['Audit','Recorded check'],[['Selection','Saved configurations match restored validation scores'],['Persistence','Feature shapes, finite values, CSR labels and dense unit norms'],['Convergence','Selected iterative solvers checked against iteration limits'],['Inference','Checkpoint restoration and saved predictions verified']],[.30,.70]))
page('7.1 Held-out comparison',table(['Family','Acc %','Macro P %','Macro R %','Macro F1 %'],[[r.family,fmt(r.accuracy),fmt(r.precision_macro),fmt(r.recall_macro),fmt(r.f1_macro)] for _,r in test.iterrows()],[.36,.16,.16,.16,.16]),
     image('comparison','Test macro-F1 and bootstrap intervals. The plotting order follows validation, not test ranking.',.25),
     p('Fine-tuned BGE is selected by validation and reaches 93.79% test Accuracy and 93.78% macro-F1. The validation-selected lexical family is hybrid TF-IDF + SVM (90.96% Accuracy); the selected frozen family is BGE + SVM (93.34%). Frozen BGE + LR reaches 93.47% test Accuracy, but its lower validation ranking is retained in the selection record.'))
page('7.2 Controlled ablations and uncertainty',image('ablation','Each variant changes one preprocessing setting from a fixed hybrid SVM anchor.',.28),
     table(['Variant','Val Acc %','Val F1 %'],[[r.variant,fmt(r.accuracy),fmt(r.f1_macro)] for _,r in ablation.iterrows()],[.54,.23,.23]),
     p('The anchor uses regex tokenization, retained stop words, word 1–2 grams, character 3–5 grams and C=3. Removing stop words reduces macro-F1 by 2.66 percentage points; changing to unigrams reduces it by 2.36 points. These are controlled observations on one split. Removing the character block changes both information and feature norm, so it is not a geometry-independent causal test.'),
     table(['Neural minus baseline','Mean F1 gap (pp)','95% paired interval (pp)'],[[r.other,f'{100*r.delta_mean:+.2f}',f'[{100*r.ci_low:+.2f}, {100*r.ci_high:+.2f}]'] for _,r in paired[paired.other.isin(['word_char_svm','bge_svm','bge_logreg'])].iterrows()],[.38,.25,.37]),
     p('The neural improvement over frozen BGE is small, and both paired intervals include zero. The observed ordering is therefore not a strong claim of superiority under test resampling. The lexical-to-semantic difference is more pronounced.'))
page('8. Confusion analysis',image('confusion','Confusion matrix of the validation-selected model; axes are the stored intent IDs.',.37),
     table(['True intent','Predicted intent','Count'],pd.read_csv(R/'top_confusions.csv').head(6).values.tolist(),[.44,.44,.12]),
     p('Several frequent mistakes concern adjacent states of the same service: pending transfer versus transfer timing, reverted versus failed top-up, or card arrival versus delivery estimate. The model often recognizes the banking topic while missing a narrower status distinction.'),
     p('The complete 77-class report and all misclassified queries are supplied separately. The matrix supports aggregate inspection; the next page examines concrete labels and utterances.'))
classes=pd.read_csv(R/'finetuned_bge_classes.csv',index_col=0).iloc[:77].sort_values('f1-score').head(6)
page('8.1 Per-intent results and error examples',table(['Intent','Precision %','Recall %','F1 %','N'],[[i,fmt(r.precision),fmt(r.recall),fmt(r['f1-score']),str(int(r.support))] for i,r in classes.iterrows()],[.48,.13,.13,.13,.13]),
     p('Example 1: “How do I locate my card?”\nTrue: card_arrival. Predicted: lost_or_stolen_card.\nThe location request can mean tracking an undelivered card or finding a card already possessed by its owner. Delivery/possession context is implicit, while the annotation selects arrival.'),
     p('Example 2: “When will I get my card?”\nTrue: card_arrival. Predicted: card_delivery_estimate.\nArrival and estimated delivery share timing language. The wrong label is close to the intended service, but the fine-grained distinction is still an evaluation error.'),
     p('Example 3: “How long does a card delivery take?”\nTrue: card_arrival. Predicted: card_delivery_estimate.\nThe same boundary appears in another phrasing. More explicit status context or annotation guidance may help, but the shown test errors must not become a new tuning set.'),
     p('Examples are taken in test-file order, not selected to support an improvement claim. High aggregate performance can hide weaker recall for balance updates and pending transfers. Any follow-up improvement needs a fresh evaluation sample.'))
page('9. Computation and practical trade-offs',table(['Approach','Strength','Cost or limitation'],[['TF-IDF','Fast sparse classifiers; interpretable lexical features','Limited semantic transfer; large sparse vocabularies'],['Frozen BGE','Reusable dense vectors; strong small heads','Encoder extraction and pretrained-weight dependency'],['Fine-tuned BGE','Task-adapted representations; best validation ranking','CPU training and checkpoint storage; small gain over frozen']],[.22,.38,.40]),
     p('The selected warm candidate required 82.36 minutes for its training/validation loop on CPU. This timer excludes model loading and data preparation. The raw candidate has 120.35 minutes through its last completed validation epoch. These are local measurements, not predictions for a Colab GPU.'),
     p('Neural test forward time is 66.53 seconds for 3,076 queries. Classical prediction times are measured on already extracted features and are around hundredths of a second. They omit encoder/vectorizer extraction and therefore are not directly comparable end-to-end latency figures. timing_scope records the distinction.'),
     p('The neural probability estimates have test Brier score 0.09686 and 15-bin ECE 0.01737. Frozen BGE + LR has Brier 0.11124 and ECE 0.05751. These are descriptive probability-quality measures; they do not alter model selection. No probabilities or calibration scores are invented for Linear SVM.'),
     p('A practical choice depends on the value of the modest neural gain relative to training, inference and storage costs. Frozen BGE + a linear head is a strong alternative when repeated encoder training is inconvenient.'))
page('9.1 Reproducibility and deliverables',table(['Location','Contents'],[['notebooks/Banking77_Colab.ipynb','Frontend: installations, configuration, public downloads and execution'],['modules/','Data, feature extraction, classifiers, fine-tuning and evaluation'],['features/','Saved .h5/.npy features, labels, split manifest and checksums'],['models/','Fitted classifiers; selected neural weights, configuration and tokenizer'],['reports/results/','Validation grid, selections, predictions, intervals and error reports'],['reports/report/','Editable LaTeX source and report figures']],[.43,.57]),
     p('Colab workflow: open the supplied notebook, select a GPU if available and choose Runtime → Run all. The notebook installs dependencies and downloads the pinned public dataset and encoder. It does not mount a personal Drive. QUICK=True provides a reduced execution check; the benchmark uses QUICK=False.'),
     p('Local execution uses main.py --stage search, train_neural.py --lr 2e-5 --epochs 10, and finalize.py. finalize.py trains the warm candidate and selects the neural model before evaluation. predict.py accepts a new query and uses the validation-selected deployment family.'),
     p('Ten unit tests, numerical prediction checks and a local quick-mode execution of notebook cells passed. Installation was skipped in that local check because dependencies were already installed. Hosted Colab Run all remains unverified; local execution is not presented as a hosted test.'),
     p('Dataset revision: 18072d2685ea682290f7b8924d94c62acc19c0b2.\nEncoder revision: 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a.\nRecorded runtime: Python 3.13.5, scikit-learn 1.7.0, PyTorch 2.10.0 and Transformers 5.17.0. Full versions are stored in run.json.'))
page('10. Conclusions and limitations',p('The study implements all technical stages of Task 2: text EDA, configurable preprocessing, traditional and modern feature extraction, serialized feature reuse, model selection and comparative evaluation. It also supplies a jointly trained Transformer extension.'),
     p('Character features improve the selected lexical baseline on validation. Frozen BGE vectors provide a larger improvement over lexical features. Warm-start fine-tuning raises the selected neural validation Accuracy to 92.59% and achieves 93.79% test Accuracy with 93.78% macro-F1. Its advantage over frozen BGE is modest and is not statistically decisive under the paired bootstrap intervals.'),
     p('Limitations: one splitting/training seed; finite search ranges; an interrupted raw-head run; unknown encoder pretraining exposure; exact-match rather than semantic deduplication; and project-wide prior inspection of the public test set. Bootstrap intervals measure test resampling only. The system does not model unknown intents or establish performance on real banking traffic.'),
     p('Future work should use another held-out sample, repeat training across seeds and examine status-related annotation boundaries. Larger encoders, contrastive adaptation or calibrated decision policies are possible experiments, not demonstrated improvements in this report.'),
     p('Administrative completion remains separate from experimental correctness. Fill the blank identity and group-work fields, confirm dataset/group registration and the submission deadline on LMS, and attach genuine collaboration evidence before handing in the package. The brief requires notebooks/, modules/, reports/ and features/ in the submitted archive [7].'))
page('11. Group work and evidence',p('Instructor: ___________________________________________________\nGroup name: __________________________________________________\nClass / section: ________________________________________________'),
     table(['Name','Student ID','Email','Actual tasks','Contribution %'],[['','','','',''],['','','','','']],[.22,.16,.23,.25,.14]),
     blank('Insert group-work photo / meeting evidence here',.20),
     blank('Insert additional evidence / meeting notes here',.20),
     p('Evidence date / description: _____________________________________\n______________________________________________________________'))
page('References',p('[1] I. Casanueva et al. (2020). Efficient Intent Detection with Dual Sentence Encoders. Proceedings of NLP4ConvAI, pp. 38–45.\nhttps://aclanthology.org/2020.nlp4convai-1.5/'),
     p('[2] MTEB Banking77 dataset. Pinned snapshot used for these experiments.\nhttps://huggingface.co/datasets/mteb/banking77'),
     p('[3] Scikit-learn documentation. Text feature extraction, TF-IDF, character n-grams and linear classifiers.\nhttps://scikit-learn.org/stable/modules/feature_extraction.html'),
     p('[4] BAAI. BGE-small-en-v1.5 official model card.\nhttps://huggingface.co/BAAI/bge-small-en-v1.5'),
     p('[5] Hugging Face Transformers documentation. Fine-tuning pretrained models.\nhttps://huggingface.co/docs/transformers/training'),
     p('[6] HCMUT MyBK. Course mapping: CO3117, Machine Learning.\nhttps://mybk.hcmut.edu.vn/bksi/vi/blog/danh-muc-mon-trung'),
     p('[7] Course Assignment: Machine Learning. Semester I, academic year 2026-2027, HCMUT. Supplied brief: docs/Assignment.pdf.'),
     p('Project repository: https://github.com/NickCT1612yuri/Machine_Learning_Assignment\nWorking branch: feature/banking77-final. Publication status is separate from this local report.'),
     p('Detailed artifacts: validation.csv contains all 269 classical configurations; neural_candidates.csv and history.csv identify neural selection; test_results.csv, paired.csv and per-family class reports contain unrounded evaluation results. These files provide the detail omitted from the compact PDF.'))

assert len(pages)==22

def escape(s):
    return ''.join({'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}'}.get(c,c) for c in str(s))

style=r'''\usepackage{fontspec}
\IfFontExistsTF{Times New Roman}{\setmainfont{Times New Roman}}{\setmainfont{TeX Gyre Termes}}
\usepackage[a4paper,left=30mm,right=20mm,top=27mm,bottom=25mm]{geometry}
\usepackage{amsmath,amssymb,graphicx,booktabs,array,float,fancyhdr}
\usepackage[hidelinks]{hyperref}
\setlength{\parindent}{0pt}\setlength{\parskip}{0.6em}
\newcolumntype{P}[1]{>{\raggedright\arraybackslash}p{#1}}
\renewcommand{\arraystretch}{1.2}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small Ho Chi Minh City University of Technology}
\fancyhead[R]{\small Faculty of CSE}
\fancyfoot[L]{\footnotesize Machine Learning --- Task 2: Text Classification}
\fancyfoot[R]{\footnotesize Page \thepage}
\setlength{\headheight}{15pt}
\graphicspath{{figures/}}
'''
(OUT/'hcmut.sty').write_text(style,encoding='utf-8')
inputs=[]
for i,(title,blocks) in enumerate(pages,1):
    out=[r'\section*{'+escape(title)+'}']
    for kind,value in blocks:
        if kind=='p':out.append(escape(value).replace('\n',r'\\'+'\n')+'\n')
        elif kind=='math':out.append(r'\['+value+r'\]')
        elif kind=='table':
            headers,rows,widths=value;widths=widths or [1/len(headers)]*len(headers)
            spec=''.join('P{'+f'{v*.94:.3f}'+r'\linewidth}' for v in widths)
            out += [r'{\small\setlength{\tabcolsep}{3pt}\begin{tabular}{@{}'+spec+r'@{}}\toprule',
                    ' & '.join(r'\textbf{'+escape(h)+'}' for h in headers)+r'\\\midrule']
            out += [' & '.join(escape(v) for v in row)+r'\\' for row in rows]
            out += [r'\bottomrule\end{tabular}}\par']
        elif kind=='image':
            name,caption,height=value
            suffix='pdf' if (FIG/(name+'.pdf')).exists() else 'png'
            out += [r'\begin{figure}[H]\centering',r'\includegraphics[width=.98\linewidth,height='+str(height*1.25)+r'\textheight,keepaspectratio]{'+name+'.'+suffix+'}',r'\caption{'+escape(caption)+r'}\end{figure}']
        elif kind=='blank':
            label,height=value
            out += [r'\fbox{\parbox[c]['+str(height)+r'\textheight][c]{.95\linewidth}{\centering '+escape(label)+r'}}\par']
    name=f'{i:02}.tex';(SEC/name).write_text('\n'.join(out),encoding='utf-8')
    inputs.append(r'\input{sections/'+name+'}')
(OUT/'main.tex').write_text('\\documentclass[11pt,a4paper]{article}\n\\usepackage{hcmut}\n\\begin{document}\n'+ '\n\\clearpage\n'.join(inputs)+'\n\\end{document}\n',encoding='utf-8')

# Local, network-free preview. This is deliberately not labelled as TeX-compiled.
pdf=PdfPages(OUT/'Banking77_Report.pdf')
issues=[]
for number,(title,blocks) in enumerate(pages,1):
    fig=plt.figure(figsize=(8.27,11.69),facecolor='white')
    fig.text(.14,.955,'Ho Chi Minh City University of Technology',fontsize=9)
    fig.text(.92,.955,'Faculty of CSE',ha='right',fontsize=9)
    fig.add_artist(plt.Line2D([.14,.92],[.943,.943],color='black',lw=.6,transform=fig.transFigure))
    fig.text(.14,.895,title,fontsize=17,weight='bold')
    fig.text(.14,.045,'Machine Learning — Task 2: Text Classification',fontsize=8)
    fig.text(.92,.045,f'Page {number}',ha='right',fontsize=8)
    y=.85
    for kind,value in blocks:
        if kind=='p':
            for paragraph in value.split('\n'):
                for line in textwrap.wrap(paragraph,91,break_long_words=True,break_on_hyphens=False) or ['']:
                    fig.text(.14,y,line,va='top',fontsize=10.6);y-=.017
                y-=.008
        elif kind=='math':
            # Mathtext supports the same common equation subset, without shell escape.
            expression=value.replace(r'\mathrm{Macro\mbox{-}F1}',r'\mathrm{Macro-F1}')
            fig.text(.53,y-.016,'$'+expression+'$',ha='center',va='top',fontsize=12);y-=.078
        elif kind=='table':
            heads,rows,widths=value;widths=widths or [1/len(heads)]*len(heads)
            caps=[max(7,int(w*109)) for w in widths]
            data=[[textwrap.fill(str(v),caps[j],break_long_words=True) for j,v in enumerate(row)] for row in [heads]+rows]
            heights=[.012*max(v.count('\n')+1 for v in row)+.014 for row in data]
            height=sum(heights)
            ax=fig.add_axes([.14,y-height,.78,height]);ax.axis('off')
            t=ax.table(cellText=data[1:],colLabels=data[0],colWidths=widths,cellLoc='left',bbox=[0,0,1,1]);t.auto_set_font_size(False);t.set_fontsize(8.3)
            for (r,c),cell in t.get_celld().items():
                cell.set_height(heights[r]/height);cell.set_linewidth(.35);cell.set_edgecolor('.65')
                if r==0:cell.set_facecolor('.94');cell.set_text_props(weight='bold')
            y-=height+.023
        elif kind=='image':
            name,caption,height=value
            ax=fig.add_axes([.14,y-height,.78,height]);ax.imshow(plt.imread(FIG/(name+'.png')));ax.axis('off');y-=height+.012
            for line in textwrap.wrap(caption,101):fig.text(.14,y,line,fontsize=9,va='top');y-=.014
            y-=.009
        elif kind=='blank':
            label,height=value
            ax=fig.add_axes([.14,y-height,.78,height]);ax.set(xticks=[],yticks=[]);ax.text(.5,.5,label,ha='center',va='center',fontsize=10,color='.5');y-=height+.026
    if y<.075:issues.append({'page':number,'bottom':y})
    pdf.savefig(fig)
    fig.savefig(OUT/f'preview_{number:02}.png',dpi=80)
    plt.close(fig)
pdf.close()
primary=ROOT/'reports/Banking77_Report.pdf'
archive=ROOT/'reports/Banking77_Report_Detailed.pdf'
if primary.exists() and not archive.exists():shutil.copy2(primary,archive)
shutil.copy2(OUT/'Banking77_Report.pdf',primary)
(OUT/'preview_layout.json').write_text(json.dumps({'pages':len(pages),'overflow':issues,'renderer':'local preview, not TeX-compiled'},indent=2))
(OUT/'README.md').write_text('''# Compact report

`main.tex`, `hcmut.sty` and `sections/` are the editable XeLaTeX source. Compile `main.tex` with XeLaTeX (twice for stable references) or upload this folder to Overleaf and select XeLaTeX.

The supplied PDF is a local preview rendered from the same content model. It is not a TeX-compiled PDF. Local TeX compilation was blocked by automatic review because of unexpected Visual Studio Application Insights telemetry. No compiler telemetry connection was approved.

Identity fields and collaboration evidence are intentionally blank. Figures and tables use the saved experimental results, without retraining. Full numerical grids remain in `../results/`.
''',encoding='utf-8')
print('Generated 22-page content, XeLaTeX source and local PDF preview. Layout:',issues,flush=True)
