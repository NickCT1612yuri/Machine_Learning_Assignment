"""Generate a self-contained Colab notebook from the current source."""
import json
import hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def cell(kind,text):
    obj=dict(cell_type=kind,id=hashlib.sha256((kind+text).encode()).hexdigest()[:12],metadata={},source=text.strip('\n').splitlines(keepends=True))
    if kind=='code':obj.update(execution_count=None,outputs=[])
    return obj

sources={p.relative_to(ROOT).as_posix():p.read_text(encoding='utf-8') for p in sorted((ROOT/'modules').glob('*.py'))}
sources.update({p.relative_to(ROOT).as_posix():p.read_text(encoding='utf-8') for p in sorted((ROOT/'tests').glob('*.py'))})
for name in ('requirements.txt',):
    if (ROOT/name).exists():sources[name]=(ROOT/name).read_text(encoding='utf-8')
cells=[cell('markdown','''
# Banking77 intent classification — Machine Learning Assignment, Task 2
HCMUT · Machine Learning (CO3117) · Semester I, 2026–2027 · Nguyễn Trọng Nhân (2452883), Dương Minh Nhật (2452889)

**Runtime → Change runtime type → GPU**, then **Runtime → Run all.** The notebook needs no Google Drive. It:

1. installs the dependencies;
2. writes the project source (`modules/`) and imports it;
3. downloads Banking77 and the pinned BGE-small model from public Hugging Face links;
4. runs EDA, extracts TF-IDF (`features/*.h5`) and frozen BGE features (`features/bge_*.npy`), and selects
   NB / Logistic Regression / Linear SVM on validation using the saved feature files;
5. fine-tunes BGE-small end to end (deep-learning pipeline) and selects the checkpoint on validation;
6. evaluates every selected model once on the official test split and checks the results;
7. packs `features/` into `features.zip`.

`RUN_EXTERNAL = True` also repeats the comparison on AG News and Rotten Tomatoes and saves their features
to `features/ag_news/` and `features/rotten_tomatoes/`.

Source code and report: https://github.com/NickCT1612yuri/Machine_Learning_Assignment
Executed run with outputs: https://colab.research.google.com/drive/1loXRsv8HjkInNHEPwgwoRmZPdsOhtDHV?usp=sharing
Data: https://huggingface.co/datasets/mteb/banking77 ·
https://huggingface.co/datasets/fancyzhx/ag_news · https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes
Model: https://huggingface.co/BAAI/bge-small-en-v1.5
'''),cell('markdown','## 1. Install the execution dependencies'),cell('code','''
import subprocess, sys
INSTALL = True  # installation is performed in a fresh Colab runtime
requirements = '''+repr(sources['requirements.txt'].splitlines())+'''
if INSTALL:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *requirements])
'''),cell('markdown','## 2. Restore the embedded source files'),cell('code',
    'from pathlib import Path\nimport json\nSOURCES = '+repr(sources)+'''
for name, content in SOURCES.items():
    path=Path(name)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(content,encoding='utf-8')
print('Source files restored:',len(SOURCES))
import hashlib
manifest={name:hashlib.sha256(content.encode('utf-8')).hexdigest() for name,content in SOURCES.items()}
Path('notebooks').mkdir(exist_ok=True)
Path('notebooks/runtime_source_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
'''),cell('markdown','''
## 3. Configure the experiment
QUICK reduces the split sizes and neural epochs for an execution check. FULL reproduces the configured benchmark.
Select stop-word and tokenizer options explicitly; leave both choices for the full search.
Dynamic and fixed padding retain attention masks. LR_CANDIDATES defines the neural learning-rate search.
All neural candidates use the same fit/validation split. Test metrics are computed after selection.
'''),cell('code','''
QUICK = False
FAMILIES = ['tfidf','bge','finetune']
REPRESENTATIONS = ['word','char','word_char']
TOKENIZERS = ['regex','whitespace']
STOP_WORD_OPTIONS = [False,True]
CLASSIFIERS = ['nb','logreg','svm']
PADDING = 'dynamic'
BATCH_SIZE = 32
LR_CANDIDATES = [2e-5]
NEURAL_EPOCHS = 2 if QUICK else 10
WARM_EPOCHS = 5
RUN_EXTERNAL = False  # opt in to AG News and Rotten Tomatoes after the main benchmark
'''),cell('markdown','## 4. EDA and classical model selection'),cell('code','''
import os, torch
torch.set_num_threads(min(4,os.cpu_count() or 1))
from modules.experiment import prepare, baseline_search
if not FAMILIES or not set(FAMILIES) <= {'tfidf','bge','finetune'}:
    raise ValueError('Choose one or more supported FAMILIES')
if 'tfidf' in FAMILIES and (not REPRESENTATIONS or not CLASSIFIERS):
    raise ValueError('TF-IDF needs at least one representation and classifier')
OUT=Path('.smoke' if QUICK else '.')
corpus=prepare(OUT,QUICK)
print('Device:', 'CUDA' if torch.cuda.is_available() else 'CPU')
baseline_search(corpus,OUT,PADDING,BATCH_SIZE,TOKENIZERS,STOP_WORD_OPTIONS,CLASSIFIERS,
                REPRESENTATIONS if 'tfidf' in FAMILIES else [],'bge' in FAMILIES)
'''),cell('markdown','''
## 5. End-to-end neural training
Encoder and classifier parameters are jointly updated. Each checkpoint is selected by validation Accuracy,
with macro-F1 breaking ties. Learning rate, best epoch and history are stored for inspection.
'''),cell('code','''
from modules.finetune import train_candidate
for learning_rate in LR_CANDIDATES if 'finetune' in FAMILIES else []:
    name=f'bge-small-en-v1.5_lr{learning_rate:g}'
    directory=Path('models')/('quick' if QUICK else 'full')/name
    result=train_candidate(corpus,directory,'BAAI/bge-small-en-v1.5',learning_rate,
                           epochs=NEURAL_EPOCHS,batch_size=BATCH_SIZE,patience=NEURAL_EPOCHS)
    print(result)
'''),cell('markdown','''
## 6. Warm-start candidate, held-out evaluation and checks
For a full run, finalization first fine-tunes a normalized-CLS BGE model whose linear head is initialized
from the fit-trained frozen-BGE Logistic Regression. It uses encoder LR=1e-5 and WARM_EPOCHS.
All neural candidates are then ranked on validation before the selected checkpoint is scored on test.
'''),cell('code','''
if 'finetune' in FAMILIES:
    command=[sys.executable,'-m','modules','finalize','--warm-epochs',str(WARM_EPOCHS),'--batch-size',str(BATCH_SIZE)] + (['--quick'] if QUICK else [])
    subprocess.check_call(command)
else:
    from modules.experiment import evaluate
    evaluate(corpus,OUT)
import pandas as pd
results=pd.read_csv(OUT/'reports/results/test_results.csv')
print(results[['family','validation_accuracy','accuracy','f1_macro']].round(4).to_string(index=False))
try:
    from IPython.display import display, Image
    display(Image(filename=str(OUT/'reports/figures/eda.png')))
    display(Image(filename=str(OUT/'reports/figures/confusion.png')))
except ImportError:
    print('Figures are saved in',OUT/'reports/figures')
if RUN_EXTERNAL:
    if QUICK or not {'tfidf','bge'} <= set(FAMILIES):
        raise ValueError('The external comparison requires full TF-IDF and frozen BGE selection.')
    subprocess.check_call([sys.executable,'-m','modules','cross-dataset','--include-bge','--epochs','5'])
'''),cell('markdown','''
## 7. Verify the run and download the features
The check recomputes every reported metric from the saved predictions and confirms that the splits do not overlap.
Outputs: features in `features/`, fitted models in `models/`, metrics and predictions in `reports/results/`,
figures in `reports/figures/`. Colab files are temporary: the last cell packs `features/` into `features.zip`,
which can be downloaded from the Files panel together with any other output.
'''),cell('code','''
if not QUICK and set(FAMILIES)=={'tfidf','bge','finetune'}:
    subprocess.check_call([sys.executable,'-m','modules','verify'])
else:
    print('Execution completed. Full verification uses QUICK=False and all three FAMILIES.')
'''),cell('code','''
import shutil
archive = shutil.make_archive(str(OUT/'features'), 'zip', OUT, 'features')
print('Feature files packed in', archive, '(download it from the Files panel if needed)')
''')]
nb=dict(cells=cells,nbformat=4,nbformat_minor=5,metadata=dict(
    kernelspec=dict(display_name='Python 3',language='python',name='python3'),
    language_info=dict(name='python'),colab=dict(provenance=[]),accelerator='GPU'))
(ROOT/'notebooks/Banking77_Colab.ipynb').write_text(
    json.dumps(nb,indent=1,ensure_ascii=False),encoding='utf-8',newline='\r\n'
)
print('Notebook rebuilt')
