"""Build an editable scientific report and paginated PDF from verified experiment outputs."""
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
from matplotlib.text import Text
import pandas as pd
from report_appendices import append_details

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT/'reports/results'


class Report:
    def __init__(self, filename):
        self.pdf = PdfPages(filename)
        self.pdf.infodict().update(Title='Banking77 Intent Classification - CO3117',Subject='Machine Learning course assignment, HCMUT')
        self.number = 0
        self.fig = None
        self.markdown = []
        self.layout_issues = []

    def page(self, title):
        self.flush()
        self.number += 1
        self.fig = plt.figure(figsize=(8.27,11.69),facecolor='white')
        self.fig.text(.09,.95,'HCMUT | MACHINE LEARNING | BANKING77',fontsize=9,color='.3')
        self.fig.text(.09,.90,title,fontsize=17,weight='bold')
        self.fig.text(.90,.04,str(self.number),fontsize=9,ha='right')
        self.y = .85
        self.markdown.append('\n## '+title+'\n')

    def text(self, value, bold=False):
        self.markdown.append(value+'\n')
        for paragraph in value.split('\n'):
            lines=textwrap.wrap(paragraph,76 if bold else 92,break_long_words=False,break_on_hyphens=False) or ['']
            for line in lines:
                if self.y < .085:
                    self.page('Continued')
                self.fig.text(.09,self.y,line,fontsize=10.4,va='top',weight='bold' if bold else 'normal')
                self.y -= .0175
            self.y -= .0095

    def table(self, frame, widths=None, font=9):
        rows = [[str(v) for v in row] for row in frame.values.tolist()]
        headings=list(frame.columns)
        self.markdown.append('| '+' | '.join(headings)+' |\n| '+' | '.join(['---']*len(headings))+' |\n'+
                             '\n'.join('| '+' | '.join(row)+' |' for row in rows)+'\n')
        widths=widths or [1/len(headings)]*len(headings)
        caps=[max(8,int(w*115)) for w in widths]
        wrapped=[[textwrap.fill(v,caps[i],break_long_words=True) for i,v in enumerate(row)] for row in [headings]+rows]
        heights=[max(v.count('\n')+1 for v in row)*.012+.012 for row in wrapped]
        height=sum(heights)
        if self.y-height<.085:
            self.page('Tables continued')
        ax=self.fig.add_axes([.09,self.y-height,.82,height])
        ax.axis('off')
        t=ax.table(cellText=wrapped[1:],colLabels=wrapped[0],colWidths=widths,cellLoc='left',bbox=[0,0,1,1])
        t.auto_set_font_size(False)
        t.set_fontsize(font)
        for (i,j),cell in t.get_celld().items():
            cell.set_height(heights[i]/height)
            cell.set_edgecolor('.65')
            cell.set_linewidth(.4)
            cell.set_text_props(va='center')
            if i==0:
                cell.set_facecolor('.92')
                cell.set_text_props(weight='bold')
        self.y-=height+.025

    def image(self,path,height=.31):
        if self.y-height<.085:
            self.page('Figures continued')
        ax=self.fig.add_axes([.09,self.y-height,.82,height])
        ax.imshow(plt.imread(path))
        ax.axis('off')
        self.y-=height+.025
        self.markdown.append(f'![Figure]({Path(path).relative_to(ROOT/"reports").as_posix()})\n')

    def flush(self):
        if self.fig is not None:
            self.fig.canvas.draw()
            renderer=self.fig.canvas.get_renderer()
            bounds=self.fig.bbox
            for artist in self.fig.findobj(match=Text):
                if not artist.get_visible() or not artist.get_text():
                    continue
                box=artist.get_window_extent(renderer)
                if box.x0 < -1 or box.y0 < -1 or box.x1 > bounds.width+1 or box.y1 > bounds.height+1:
                    self.layout_issues.append(dict(page=self.number,text=artist.get_text(),bounds=list(box.bounds)))
            self.pdf.savefig(self.fig)
            self.fig.savefig(ROOT/'reports'/f'preview_page_{self.number:02}.png',dpi=90)
            plt.close(self.fig)
            self.fig=None

    def close(self):
        self.flush()
        self.pdf.close()
        (ROOT/'reports/Banking77_Report.md').write_text('\n'.join(self.markdown),encoding='utf-8')
        (ROOT/'reports/report_layout.json').write_text(json.dumps(dict(pages=self.number,
            elements_outside_page=self.layout_issues),indent=2),encoding='utf-8')


def pct(v):
    return f'{100*float(v):.2f}'


def build():
    team=json.loads((ROOT/'TEAM.json').read_text(encoding='utf-8'))
    eda=json.loads((RESULTS/'eda.json').read_text())
    run=json.loads((RESULTS/'run.json').read_text())
    val=pd.read_csv(RESULTS/'validation.csv')
    test=pd.read_csv(RESULTS/'test_results.csv')
    deployment=json.loads((RESULTS/'deployment_selection.json').read_text())['family']
    best=test.set_index('family').loc[deployment]
    neural_selection=json.loads((RESULTS/'neural_selection.json').read_text())
    neural=json.loads((ROOT/neural_selection['directory']/'selection.json').read_text())
    report=Report(ROOT/'reports/Banking77_Report.pdf')
    report.page('Banking77 intent classification')
    report.text('Lexical features, frozen sentence embeddings and supervised Transformer fine-tuning',True)
    report.text(team['university']+'\nFaculty of Computer Science and Engineering\n'+team['semester'])
    report.table(pd.DataFrame([(m['name'],m['student_id'],m['email']) for m in team['members']],columns=['Student','ID','Email']),[.40,.18,.42])
    report.text('Group: '+team.get('group_name','')+'\nCourse code: '+team['course_code']+'\nInstructor: '+team['instructor'])
    report.text('Abstract',True)
    report.text(f'We classify short English banking queries into 77 intents. Three lexical representations (word TF-IDF, character TF-IDF and their concatenation) are compared with frozen BGE-small embeddings and a supervised fine-tuned BGE encoder. All classifiers are trained on the same {eda["n_fit"]:,} fit examples and selected on {eda["n_val"]:,} validation examples. Accuracy is the primary selection metric; macro-F1 breaks ties. The held-out set has {eda["n_test"]:,} examples. The validation-selected deployment model is {deployment}; its held-out Accuracy is {pct(best.accuracy)}% and macro-F1 is {pct(best.f1_macro)}%. Extracted HDF5 and NumPy features are read back by the classical classifiers. Every result in this report is generated from the stored predictions and experiment records.')
    report.text('Completion status',True)
    report.text('The technical experiments are recorded below. Course/instructor/email fields, dataset approval and external collaboration evidence require group confirmation wherever marked. The recorded local notebook execution is distinguished from execution on the hosted Google Colab service.')

    report.page('1. Task and assignment coverage')
    report.text('The task is single-label, closed-set intent classification. Given a customer query, predict one of 77 known labels. The study asks whether character features improve a strong lexical baseline, whether frozen semantic features add value, and whether task adaptation improves a pretrained encoder.')
    report.table(pd.DataFrame([
        ['EDA','Class sizes, word counts, length histogram, vocabulary, frequent words and data-quality checks'],
        ['Traditional features','Word, character and concatenated TF-IDF; NB, logistic regression, linear SVM'],
        ['Modern features','Frozen BGE-small CLS vectors, L2-normalised; stored as .npy'],
        ['Persistence','Selected sparse features saved to .h5; loaded before final classical model fitting'],
        ['Configuration','Tokenizer, stop words, n-gram ranges, embedding family, classifier and padding'],
        ['Experiments','Validation grid, controlled ablations, held-out metrics, bootstrap and errors'],
        ['Deep learning extension','Encoder and classification head jointly adapted with cross-entropy'],
        ['Colab','Self-contained notebook; public downloads, installations, source and results'],
        ['Final deliverables','notebooks/, modules/, reports/, features/ and reproducibility records'],
    ],columns=['Requirement','Implementation']),[.27,.73])
    report.text('The grading rubric allocates 40% to pipeline completion, 25% to analysis and experiments, 20% to the report, 10% to deliverables and 5% to teamwork. The assignment offers additional bonuses for a deep-learning comparison and a documented GitHub repository. It specifies no minimum predictive accuracy.')

    report.page('2. Data and quality control')
    report.text('Dataset source: mteb/banking77 on Hugging Face [1,2]. Dataset revision '+run['dataset_revision']+'. This MTEB snapshot is the exact experimental source. Counts and results should not be treated as directly interchangeable with another Banking77 release or splitting protocol.')
    report.table(pd.DataFrame([
        ['Fit / validation / test',f'{eda["n_fit"]:,} / {eda["n_val"]:,} / {eda["n_test"]:,}'],
        ['Labels','77'],['Fit class range',f'{eda["min_class"]} to {eda["max_class"]}'],
        ['Mean / median / P95 words',f'{eda["length_mean"]:.2f} / {eda["length_median"]:.0f} / {eda["length_p95"]:.0f}'],
        ['Regex vocabulary',f'{eda["vocabulary"]:,}'],
        ['Missing/blank train / test',f'{eda["train_missing_or_blank"]} / {eda["test_missing_or_blank"]}'],
        ['Development overlap removed',f'Fit {eda["removed_from_fit"]}; validation {eda["removed_from_val"]}'],
    ],columns=['Property','Observed value']),[.50,.50])
    report.text('Text cleaning repairs HTML entities, strips markup and collapses whitespace. The official development split is stratified 85/15 with seed 42. Exact cleaned-text matches against test are removed from development; fit matches against validation are also removed. This deterministic overlap audit uses text equality without test labels. Test order and label membership are retained. The split file records cleaned text, integer labels and SHA-256 fingerprints.')
    report.text('The original dataset and external encoder can contain near-duplicate or pretraining overlap beyond this exact-match check. Such overlap has not been exhaustively excluded. In particular, public benchmark exposure during encoder pretraining is unknown.')
    report.image(ROOT/'reports/figures/eda.png',.17)

    report.page('3. EDA interpretation and protocol')
    report.text('A small domain vocabulary is shared by many intents. Terms such as card, transfer and money occur across labels, so distinctions often depend on combinations, status and direction. The fit distribution is moderately imbalanced, making per-class recall and macro-F1 useful alongside accuracy. Frequent tokens alone cannot establish which features distinguish labels.')
    token=json.loads((RESULTS/'token_lengths.json').read_text())
    report.text(f'BGE tokenizer audit on fit texts: mean length {token["mean"]:.2f}, P95 {token["p95"]:.0f}, maximum {token["maximum"]} tokens including special tokens. At max_length={token["max_length"]}, {token["truncated_count"]} fit texts ({100*token["truncated_share"]:.2f}%) exceed the budget. These measured subword lengths determine the actual truncation rate.')
    report.text('Protocol',True)
    report.text('1. Fix the source snapshot, cleaned splits, seed and search grids.\n2. Fit vocabularies, inverse document frequencies and scalers using fit data.\n3. Train candidate classifiers on fit and select by validation Accuracy, then macro-F1.\n4. Train neural candidates without evaluating test after every epoch. Select the checkpoint and learning rate on validation.\n5. Evaluate the selected representative of each family on test; select the deployment family from validation rankings.\n6. Save labels, predictions, probabilities, confidence intervals, per-class reports and error examples.')
    report.text('Earlier project iterations inspected this public test set. The final evaluation follows a fixed validation-based protocol, but the test set is not a completely untouched confirmatory sample across the entire project history. The final results describe this benchmark rather than an estimate for all banking traffic.')

    report.page('Architecture and persisted artifacts')
    fig,ax=plt.subplots(figsize=(10,6))
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis('off')
    def box(x,y,label,width=.27):
        ax.add_patch(FancyBboxPatch((x-width/2,y-.045),width,.09,boxstyle='round,pad=0.01',facecolor='white',edgecolor='black'))
        ax.text(x,y,label,ha='center',va='center',fontsize=10)
    def arrow(x1,y1,x2,y2):
        ax.annotate('',(x2,y2),(x1,y1),arrowprops=dict(arrowstyle='->',color='black',lw=1))
    box(.5,.93,'Cleaned Banking77 / fixed splits',.56)
    titles=['Word / character TF-IDF','Frozen BGE-small','Supervised BGE fine-tuning']
    files=['Save .h5 / read CSR','Save .npy / read arrays','Joint encoder + head updates']
    heads=['NB / Logistic / Linear SVM','Logistic / Linear SVM','Save selected checkpoint']
    for x,title,file,head in zip((.17,.5,.83),titles,files,heads):
        box(x,.71,title)
        box(x,.50,file)
        box(x,.29,head)
        arrow(.5,.875,x,.765)
        arrow(x,.655,x,.555)
        arrow(x,.445,x,.345)
        arrow(x,.235,.5,.145)
    box(.5,.09,'Validation selection / held-out test evaluation',.68)
    figure=ROOT/'reports/figures/pipeline.png'
    fig.savefig(figure,dpi=180,bbox_inches='tight')
    plt.close(fig)
    report.image(figure,.44)
    report.text('The two feature-based branches explicitly read the persisted representation before fitting their final classical classifier. The end-to-end branch learns an adapted encoder and a classification head together and stores the validation-selected weights. Common cleaned texts, label mapping and split fingerprints make the three paths comparable.')
    report.text('The output representation is checked independently from the score calculation: array row counts must match labels, sparse CSR structure must round-trip, dense values must be finite, and frozen sentence vectors must have unit norm. Prediction files allow every accuracy and macro-F1 result to be recomputed without training.')

    report.page('4. Traditional pipeline')
    report.text('Word TF-IDF represents unigrams or unigrams+bigrams after regex or whitespace tokenization. Stop-word removal is configurable. Character TF-IDF uses char_wb 3-5 or 3-6 grams, capturing subword fragments and some spelling variation. The hybrid representation concatenates independently L2-normalised word and character feature blocks. It retains both lexical and subword signals [3].')
    report.text('For positive term frequency tf, the weight is (1 + log(tf)) * (log((1+n)/(1+df)) + 1), followed by row L2 normalisation. Terms seen in fewer than two fit documents are omitted. Vocabulary and IDF use fit texts exclusively. There is no arbitrary feature-count cap.')
    report.table(pd.DataFrame([
        ['Word / hybrid preprocessing','2 tokenizers x 2 stop-word options x 2 n-gram ranges'],
        ['Character preprocessing','char_wb (3,5) or (3,6)'],
        ['Multinomial NB','alpha = 0.01, 0.03, 0.1, 0.3, 1, 3'],
        ['Logistic regression','C = 1, 4, 16, 64; max_iter = 2000'],
        ['Linear SVM','C = 0.1, 0.3, 1, 3; max_iter = 5000'],
    ],columns=['Component','Search']),[.35,.65])
    report.text('Multinomial NB combines class priors with conditionally independent feature evidence. Logistic regression learns class-dependent linear scores under cross-entropy and L2 regularisation. Linear SVM uses a squared hinge margin objective. All three accept the nonnegative sparse TF-IDF representations. Larger C weakens regularisation. NB smoothing avoids zero token likelihoods.')
    report.text('For each representation/classifier pair, the selected configuration is transformed into fit/validation/test matrices and saved as CSR arrays inside HDF5. The final classifier is fitted to the matrix read back from that file. Its vectorizer and model are persisted for prediction on new text.')

    report.page('5. Frozen and fine-tuned Transformers')
    report.text('Frozen BGE-small',True)
    report.text('The model BAAI/bge-small-en-v1.5 is a pretrained sentence encoder [4]. The last-layer CLS state is L2-normalised to a 384-dimensional vector. It runs in evaluation/inference mode and its weights are fixed. Embeddings are written as float32 .npy arrays, loaded, and used by logistic regression or Linear SVM. Unscaled features use C in {0.003, 0.03, 0.3, 3, 30}. With StandardScaler, logistic regression uses {0.0003, 0.003, 0.03, 0.3} and SVM uses {0.0003, 0.003, 0.03}. The scaler is fitted on fit embeddings only. These scale-adjusted ranges avoid excessively weak regularisation and impractical SVM solve times after standardisation.')
    report.text('Model revision: '+run['model_revision']+'. Dynamic and fixed padding retain attention masks and use identical truncation. An explicit padding equivalence check is recorded in padding_check.json. Embedding values may differ slightly across numerical backends.')
    report.text('Supervised fine-tuning',True)
    report.text('A 77-way linear head with dropout 0.1 is attached to the last-layer CLS vector. The encoder and head are jointly updated using cross-entropy, AdamW and weight decay 0.01. The classifier learning rate is five times the encoder rate. Linear warm-up occupies 10% of scheduled updates, followed by linear decay; gradient norm is clipped to 1.0. This is the end-to-end deep-learning extension [5].')
    ns=neural['settings']
    report.text(f'The selected candidate uses encoder learning rate {ns["lr"]:g}, batch size {ns["batch_size"]}, maximum sequence length {ns["max_len"]}, seed {ns["seed"]} and a cap of {ns["epochs"]} epochs. Its best checkpoint is epoch {neural["best_epoch"]}. Checkpoints are selected by validation Accuracy with macro-F1 as tie-breaker. Training stops after three epochs without improvement. Saved checkpoints contain CPU tensors, the encoder configuration and the tokenizer.')
    report.text('The search compares random-head fine-tuning with a warm-started variant; candidate learning rates and validation outcomes are listed on the next page. The warm-started model uses L2-normalised CLS features and a head initialised from the fit-trained BGE logistic regression. If the linear pipeline uses StandardScaler, its scale and intercept are absorbed into the initial head weights. Its initial logits therefore reproduce the linear classifier on the same embeddings. All encoder/head weights are then adapted jointly. Learning rate, initialisation, epoch cap, batch size and validation outcomes are saved in neural_candidates.csv. Test evaluation follows candidate selection; this finite search does not establish a globally optimal architecture.')

    report.page('Neural model selection and training')
    neural_table=pd.read_csv(RESULTS/'neural_candidates.csv')
    view=neural_table[['lr','initialisation','best_epoch','validation_accuracy','validation_f1']].copy()
    view['validation_accuracy']=view.validation_accuracy.map(pct)
    view['validation_f1']=view.validation_f1.map(pct)
    view.columns=['Encoder LR','Initial head','Best epoch','Val Acc %','Val F1 %']
    report.table(view,[.17,.29,.18,.18,.18])
    report.text('The candidate table lists every completed candidate used in selection. Raw-head fine-tuning uses a ten-epoch cap; warm-start adaptation uses a five-epoch cap. Both use batch size 32, a 64-token budget and seed 42. Histories include only completed training/validation epochs. A host interruption during the raw candidate\'s tenth epoch left nine fully validated epochs; selection retains the best saved checkpoint from those nine. The checkpoint restoration audit checks that it reproduces its recorded validation probabilities.')
    fig,axes=plt.subplots(1,2,figsize=(10,3.4))
    for _,item in neural_table.iterrows():
        history=pd.read_csv(ROOT/item.directory/'history.csv')
        prefix='warm' if item.initialisation!='random head' else 'random'
        axes[0].plot(history.epoch,history.train_loss,label=f'{prefix} LR={item.lr:g}')
        axes[1].plot(history.epoch,history.accuracy*100,label=f'{prefix} LR={item.lr:g}')
    axes[0].set(xlabel='Epoch',ylabel='Cross-entropy',title='Fit loss')
    axes[1].set(xlabel='Epoch',ylabel='Accuracy %',title='Validation accuracy')
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
    fig.tight_layout()
    curve=ROOT/'reports/figures/neural_curves.png'
    fig.savefig(curve,dpi=180)
    plt.close(fig)
    report.image(curve,.30)
    report.text('The restored model is the highest validation-ranked checkpoint across the configured candidates. Epochs after the selected checkpoint illustrate the stability or deterioration of validation performance under continued fit optimisation. Test scores were not used to choose the checkpoint. The warm-start candidate changes both initialisation and learning rate, so this comparison cannot isolate their individual effects. Larger models or alternative pretraining could produce different rankings.')

    report.page('6. Validation and controlled ablations')
    winners=pd.DataFrame(json.loads((RESULTS/'selected.json').read_text()).values()).sort_values(['accuracy','f1_macro'],ascending=False)
    shown=winners[['family','accuracy','f1_macro','param']].copy()
    shown['accuracy']=shown.accuracy.map(pct)
    shown['f1_macro']=shown.f1_macro.map(pct)
    shown.columns=['Family','Val Acc %','Val F1 %','alpha / C']
    report.table(shown,[.37,.21,.21,.21])
    report.text(f'The classical search evaluated {len(val)} configurations. Each row above is the validation-selected representative of its family. Close differences on a fixed validation set can reflect selection noise. A single split and one initialisation seed limit conclusions about variability between retraining runs.')
    ab=pd.read_csv(RESULTS/'ablation.csv')[['variant','accuracy','f1_macro']]
    ab['accuracy']=ab.accuracy.map(pct)
    ab['f1_macro']=ab.f1_macro.map(pct)
    ab.columns=['Controlled variant','Val Acc %','Val F1 %']
    report.table(ab,[.56,.22,.22])
    report.text('Ablations hold the anchor Linear SVM C=3 and all unmentioned settings fixed. The anchor uses regex tokens, retained stop words, word 1-2 grams and character 3-5 grams. Removing characters, changing tokenizer, removing stop words or dropping word bigrams is tested separately. These are validation observations, with no causal claim about individual words.')

    report.page('Selected lexical configurations')
    config=json.loads((RESULTS/'selected.json').read_text())
    configurations=[]
    for name,cfg in config.items():
        if name.startswith('bge_'):continue
        word_active=cfg['representation']!='char'
        char_active=cfg['representation']!='word'
        configurations.append([name,cfg['tokenizer'] if word_active else '-',str(cfg['stop_words']) if word_active else '-',
                               str(cfg['max_ngram']) if word_active else '-',str(cfg['char_max']) if char_active else '-',str(cfg['param'])])
    report.table(pd.DataFrame(configurations,columns=['Family','Tokenizer','Remove SW','Word max n','Char max n','alpha / C']),[.29,.19,.13,.13,.13,.13],font=8)
    report.text('For pure character features, word tokenizer, stop-word removal and word n-grams are inactive. Word features have no character block. Each hybrid block retains its own vocabulary and normalisation, and concatenation gives the two blocks equal implicit weight. This finite search does not include learned block weighting.')
    report.text('When both hybrid blocks are nonzero, their concatenation has norm sqrt(2), whereas a single normalised block has norm 1. Removing the character block therefore changes both available information and feature geometry at fixed C. The block-removal ablation measures that combined representation change; it does not isolate a pure semantic contribution independent of regularisation scale.')
    ab_full=pd.read_csv(RESULTS/'ablation.csv').set_index('variant')
    anchor=ab_full.loc['anchor']
    differences=[]
    for variant in ('remove_stop_words','whitespace','unigrams','word_only'):
        delta=100*(ab_full.loc[variant,'f1_macro']-anchor.f1_macro)
        differences.append(f'{variant}: {delta:+.2f} macro-F1 percentage points')
    report.text('Against the fixed anchor, validation changes are '+ '; '.join(differences)+'. Character fragments can share evidence across related forms and punctuation variants. Word bigrams preserve local combinations such as transfer timing or card arrival. Standard stop-word removal may delete question words or negation useful for intent discrimination. The controlled comparisons quantify changes for this split and model, while the mechanism explanations remain hypotheses.')

    report.page('7. Held-out results')
    cols=test[['family','accuracy','precision_macro','recall_macro','f1_macro']].copy()
    for col in cols.columns[1:]: cols[col]=cols[col].map(pct)
    cols.columns=['Family','Acc %','P %','R %','F1 %']
    report.table(cols,[.36,.16,.16,.16,.16])
    report.text(f'The family selected before comparing test results is {deployment}. It has {pct(best.accuracy)}% test Accuracy and {pct(best.f1_macro)}% macro-F1. Precision and recall are macro-averaged over intent classes. The benchmark test distribution is approximately balanced; real deployment may have different class frequencies and unknown intents.')
    cis=test[['family','f1_ci_low','f1_ci_high']].copy()
    for c in cis.columns[1:]:cis[c]=cis[c].map(pct)
    cis.columns=['Family','F1 CI low %','F1 CI high %']
    report.table(cis,[.50,.25,.25])
    report.text('Intervals are percentile bootstrap intervals from 1,000 shared test resamples, seed 42. They describe variation from resampling test examples, conditional on fitted models. They do not measure uncertainty due to training seeds, hyperparameter search, encoder pretraining or deployment drift. Paired differences against the validation-selected family are stored in paired.csv.')

    report.page('Metric definitions and comparison')
    report.text('Accuracy is the fraction of all test queries assigned their correct intent. For intent k, precision is TP_k/(TP_k+FP_k), recall is TP_k/(TP_k+FN_k), and F1 is 2*precision*recall/(precision+recall). Macro precision, recall and F1 are the means of their 77 class-level values. Undefined divisions use zero. Macro-F1 is computed by averaging class F1 scores, rather than taking the harmonic mean of macro precision and macro recall.')
    figure=ROOT/'reports/figures/model_comparison.png'
    plot=test.sort_values(['validation_accuracy','validation_f1'],ascending=True).reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(10,5.6))
    positions=list(range(len(plot)))
    ax.barh([v-.18 for v in positions],plot.accuracy*100,height=.34,color='.25',label='Test Accuracy')
    ax.barh([v+.18 for v in positions],plot.f1_macro*100,height=.34,color='.65',label='Test macro-F1')
    ax.set_yticks(positions,plot.family)
    ax.set(xlabel='Score (%)',xlim=(0,100),title='Held-out performance; order determined by validation ranking')
    ax.legend(loc='lower right')
    ax.grid(axis='x',alpha=.2)
    fig.tight_layout()
    fig.savefig(figure,dpi=180)
    plt.close(fig)
    report.image(figure,.42)
    report.text('The plotting order comes from validation Accuracy and macro-F1. Displaying test scores does not alter deployment selection. The full numerical tables retain precision, recall, macro-F1 intervals and prediction costs for each fitted family.')

    report.page('Performance and computational trade-offs')
    lexical=test[~test.family.str.startswith('bge_') & (test.family!='finetuned_bge')]
    lexical_best=lexical.sort_values(['validation_accuracy','validation_f1'],ascending=False).iloc[0]
    frozen=test[test.family.str.startswith('bge_')].sort_values(['validation_accuracy','validation_f1'],ascending=False).iloc[0]
    neural_test=test[test.family=='finetuned_bge'].iloc[0]
    report.text(f'The validation-selected lexical family is {lexical_best.family}, with test Accuracy {pct(lexical_best.accuracy)}% and macro-F1 {pct(lexical_best.f1_macro)}%. The selected frozen-feature family is {frozen.family}, with test Accuracy {pct(frozen.accuracy)}% and macro-F1 {pct(frozen.f1_macro)}%. Fine-tuning gives test Accuracy {pct(neural_test.accuracy)}% and macro-F1 {pct(neural_test.f1_macro)}%. These values compare models selected before observing their final test ranking.')
    report.text(f'On the held-out split, the frozen-feature minus lexical difference is {100*(frozen.f1_macro-lexical_best.f1_macro):+.2f} macro-F1 percentage points. The fine-tuned minus frozen-feature difference is {100*(neural_test.f1_macro-frozen.f1_macro):+.2f} points. These observed differences reflect both representation and classifier/optimisation choices under their configured search spaces.')
    paired=pd.read_csv(RESULTS/'paired.csv')
    chosen=paired[paired.other.isin([lexical_best.family,frozen.family,'finetuned_bge'])].copy()
    if len(chosen):
        chosen['Gap F1 pp']=chosen.delta_mean.map(lambda x:f'{100*x:+.2f}')
        chosen['95% CI pp']=chosen.apply(lambda x:f'[{100*x.ci_low:+.2f}, {100*x.ci_high:+.2f}]',axis=1)
        report.table(chosen[['other','Gap F1 pp','95% CI pp']].rename(columns={'other':'Against reference'}),[.42,.23,.35])
        report.text('The paired reference is '+deployment+'. Intervals spanning zero are compatible with either ordering for test resampling under the fitted models. Intervals excluding zero describe evidence for a difference under this fixed protocol, with the project-wide test exposure and single-seed limitations stated earlier.')
    report.text(f'The selected neural candidate required {neural["seconds"]/60:.1f} minutes for its training/validation loop on {neural["device"]}. Pretrained model loading and dataset preparation are outside this timer. Classical fit time and encoder extraction time are stored separately in validation.csv. Test_prediction_seconds measures predictions on saved feature matrices for classical models and encoder-plus-head forward passes for the neural model. Neural model loading, tokenization and checkpoint-validation checks are outside that forward timer. The timing_scope column identifies these distinct costs; a uniform end-to-end latency comparison would also include classical feature extraction.')
    report.text('TF-IDF is interpretable through token weights and avoids a pretrained encoder dependency. Frozen embeddings permit reuse across several small heads. Fine-tuning adapts the representation to banking labels and requires substantially more computation and checkpoint storage. A deployment choice can account for these costs as well as prediction quality.')

    report.page('8. Errors and practical interpretation')
    report.image(ROOT/'reports/figures/confusion.png',.43)
    conf=pd.read_csv(RESULTS/'top_confusions.csv').head(6)
    report.table(conf,[.43,.43,.14],font=8)
    report.text('Frequent intent confusions should be interpreted at the utterance level. Several labels describe closely related payment states, directions or reasons. Error_examples.csv preserves every misclassified sentence with its true and predicted label for manual inspection. A high overall score can still conceal low recall on a particular service intent.')

    report.page('9. Per-intent performance and examples')
    classes=pd.read_csv(RESULTS/f'{deployment}_classes.csv',index_col=0)
    worst=classes.iloc[:77].sort_values('f1-score').head(8).reset_index()
    worst=worst[['index','precision','recall','f1-score','support']]
    for c in ('precision','recall','f1-score'):worst[c]=worst[c].map(pct)
    worst['support']=worst.support.astype(int)
    worst.columns=['Intent','P %','R %','F1 %','N']
    report.table(worst,[.48,.13,.13,.13,.13],font=8)
    examples=pd.read_csv(RESULTS/'error_examples.csv').head(3)
    for _,row in examples.iterrows():
        report.text('Text: '+row.text+'\nTrue: '+row.true+'\nPredicted: '+row.predicted)
        if row.true=='card_arrival' and row.predicted=='lost_or_stolen_card':
            report.text('Interpretation: a request to locate a card can refer either to tracking an undelivered card or finding a card already held by its owner. The annotation chooses arrival, while the prediction follows the lost-card interpretation. The utterance alone leaves the delivery/possession context implicit.')
        elif row.true=='card_arrival' and row.predicted=='card_delivery_estimate':
            report.text('Interpretation: the expected label concerns card arrival, while the predicted label concerns a delivery estimate. These labels share delivery and timing language. This example shows a narrow intent boundary rather than a complete failure to recognise the banking topic. More explicit status context could help distinguish the two meanings.')
    report.text('These examples are selected in test-file order for illustration. Model changes are selected on validation data, not chosen from individual test errors. Follow-up improvements would require another held-out evaluation sample to obtain a fresh confirmatory estimate.')

    report.page('10. Reproducibility and use')
    report.text('Runtime '+run['python']+'. Recorded packages: '+json.dumps(run['packages'])+'. Hardware for this local run is PyTorch CPU; accelerator availability is detected at execution. Source model and dataset revisions are pinned. Transformers tokenization and random initialisation can still show small backend-dependent differences.')
    if 'recovery' in run:
        report.text('Execution record: '+run['recovery']+'. The final grids can be run from scratch with the supplied source. Missing extraction-time values in the recovered records are not interpreted as zero-cost extraction.')
    report.text('Notebook workflow: install requirements; write the embedded Python modules; configure dataset mode, preprocessing choices and padding; run fit/validation searches; train and choose neural candidates; evaluate; inspect EDA and metric tables; generate the PDF and validate feature artifacts. Data and encoder are downloaded from the public Hugging Face identifiers in the notebook. A personal Drive mount is unnecessary.')
    report.text('Local commands:\npython main.py --stage search\npython train_neural.py --lr 2e-5 --epochs 10\npython finalize.py\npython build_report.py\npython verify_submission.py\npython predict.py "My bank transfer is still pending"')
    report.text('Files in features/ include selected sparse matrices, BGE vectors, label arrays, labels.json, the text split manifest and integrity hashes. Models and vectorizers in models/ support local inference. reports/results/ contains all selection and evaluation records. The standard .npy arrays can be read with numpy.load; sparse .h5 matrices can be read with modules.features.load_sparse.')
    report.text('Validation evidence is recorded in reports/verification.json and the executed local notebook. Hosted Colab Run all, LMS registration and instructor confirmation are separately declared in the final readiness checklist. Internet restrictions on the local execution host required reuse of already-downloaded Hugging Face files.')

    report.page('11. Team and submission declarations')
    report.text('Instructor and student identity fields are deliberately blank as requested. The table reserves space for actual member ownership and contribution percentages; fill it from confirmed group work before submission.')
    report.table(pd.DataFrame([
        [team['members'][0]['name'],'EDA, traditional features, analysis and report review',team['members'][0]['contribution']],
        [team['members'][1]['name'],'Splitting, embeddings, neural training, evaluation and notebook',team['members'][1]['contribution']],
    ],columns=['Member','Declared area','Contribution']),[.30,.45,.25])
    report.text('Dataset registration: '+team['dataset_registration']+'\nCollaboration evidence: '+team['collaboration_evidence'])
    report.text('The brief requires groups of 2-3 students and registration through the Google Sheet linked on the course LMS. Periodic progress reports follow the instructor\'s published schedule. Final submission goes to the designated instructor-shared Google Drive folder; the deadline is the one posted on LMS. No deadline or registration status is invented here. The working deliverables are ordinary files; the brief requests notebooks/, modules/, reports/ and features/ inside a ZIP at final submission.')
    report.text('The attached Git history records contributions under two distinct author identities and includes an integration commit merging an individual pipeline into the shared report workflow. Every row links to its public commit. This is evidence of repository activity and integration; it does not establish meetings, author identity mapping or contribution percentages. Student identity and percentage fields are intentionally left blank for confirmed completion by the group.')
    report.text('Course and instructor identity, member email addresses, genuine collaboration material and LMS registration cannot be inferred from experiment logs. TEAM.json is the single editable metadata source for this report. Regenerate the report after confirmed updates. The technical source code, dataset, feature persistence, test predictions and evaluation can be inspected independently.')
    report.text('Limitations',True)
    report.text('One splitting seed and a finite parameter grid were used. The neural search uses locally available pretrained weights and CPU resources. Public pretraining exposure is not fully auditable. Exact-match filtering does not identify every semantic duplicate. Bootstrap intervals exclude training variability. Benchmark performance does not establish readiness for automated banking decisions or detection of out-of-scope queries.')
    report.text('Conclusion',True)
    report.text(f'The experiment delivers configurable lexical and semantic feature pipelines with persisted features, together with supervised Transformer adaptation. The validation-selected family {deployment} reaches {pct(best.accuracy)}% Accuracy and {pct(best.f1_macro)}% macro-F1 on the recorded held-out split. Per-intent reports and reproducibility artifacts support assessment of this result under the stated protocol.')

    report.page('References and artifact locations')
    refs=[
        '[1] Casanueva et al. (2020). Efficient Intent Detection with Dual Sentence Encoders. NLP4ConvAI. https://aclanthology.org/2020.nlp4convai-1.5/',
        '[2] MTEB Banking77 dataset snapshot. https://huggingface.co/datasets/mteb/banking77',
        '[3] scikit-learn official documentation. Text feature extraction, TF-IDF and character n-grams. https://scikit-learn.org/stable/modules/feature_extraction.html',
        '[4] BAAI. BGE-small-en-v1.5 official model card. https://huggingface.co/BAAI/bge-small-en-v1.5',
        '[5] Hugging Face Transformers official documentation. Fine-tuning. https://huggingface.co/docs/transformers/training',
        '[6] HCMUT MyBK course mapping. CO3117, Hoc may (Machine Learning). https://mybk.hcmut.edu.vn/bksi/vi/blog/danh-muc-mon-trung',
        '[7] Course Assignment: Machine Learning. Semester I, Academic Year 2026-2027. HCMUT. Supplied brief, docs/Assignment.pdf.',
    ]
    for ref in refs:report.text(ref)
    report.text('Repository: https://github.com/NickCT1612yuri/Machine_Learning_Assignment\nDevelopment branch: feature/banking77-final\nNotebook: notebooks/Banking77_Colab.ipynb\nFeatures: features/\nResults: reports/results/\nRebuild script: build_report.py\nModel selection: reports/results/selected.json and neural_candidates.csv')
    append_details(report,ROOT)
    report.close()
    print('Report created',flush=True)

if __name__=='__main__':
    build()
