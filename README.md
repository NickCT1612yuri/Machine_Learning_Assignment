# Banking77 intent classification — Machine Learning Task 2

HCMUT, Faculty of Computer Science and Engineering. Semester I, academic year 2026–2027.

Course metadata is maintained in `TEAM.json`. Instructor and student information is intentionally left blank for the group to fill before submission.

| Member | Student ID | Email | Declared contribution |
| --- | --- | --- | --- |
| | | | |
| | | | |

Course code is CO3117, verified against HCMUT's course mapping. Instructor details remain in `TEAM.json` for group confirmation. Add confirmed group photos and records under `reports/evidence/`.

## Experiment

Classify customer queries into 77 banking intents. Compare word TF-IDF, character TF-IDF and their concatenation with Multinomial NB, Logistic Regression and Linear SVM. Compare frozen BGE-small sentence embeddings with Logistic Regression and Linear SVM. Fine-tune the BGE encoder and a 77-way head jointly for the deep-learning extension.

The fixed fit/validation/test split is shared by all models. Vocabularies and scalers are fitted on fit data. Validation Accuracy selects configurations, with macro-F1 as tie-breaker. Neural checkpoints are selected before held-out test evaluation. Exact text overlaps are removed from development against validation/test. Source revisions, split hashes, feature checksums, predictions and settings are stored with results.

Public data and model

- [MTEB Banking77](https://huggingface.co/datasets/mteb/banking77), revision `18072d2685ea682290f7b8924d94c62acc19c0b2`.
- [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`.
- [Source repository](https://github.com/NickCT1612yuri/Machine_Learning_Assignment).

## Google Colab

Upload `notebooks/Banking77_Colab.ipynb` to [Google Colab](https://colab.research.google.com/). Select a GPU runtime and choose **Runtime → Run all**. The notebook contains the source, installs dependencies and downloads public data/model weights. It does not require a personal cloud drive.

The [PDF report](reports/report/main.pdf) uses the supplied HCMUT format. Run `python build_report.py` from the project root to build it from the editable source. The [report README](reports/report/README.md) lists the font and LaTeX dependencies. The Colab notebook runs and verifies the Banking77 benchmark.

Default `QUICK=False` runs the full experiment. For an initial check, set `QUICK=True`; it reduces data and epochs and writes to `.smoke/`. `FAMILIES`, `REPRESENTATIONS`, `TOKENIZERS`, `STOP_WORD_OPTIONS`, `CLASSIFIERS`, `PADDING`, `BATCH_SIZE`, `LR_CANDIDATES` and `NEURAL_EPOCHS` are configured in one cell. Full reproduction uses the default values. Runtime depends on CPU/GPU allocation.

Download the required files individually from the Colab Files sidebar before the session ends. Extracted features are in `features/`, report and tables are in `reports/`, and reusable models are in `models/`.

## Local execution

```powershell
python -m pip install -r requirements-lock.txt
python -m unittest -v
python main.py --stage search
python train_neural.py --lr 2e-5 --epochs 10
python finalize.py
python notebooks/build_notebook.py
python verify_submission.py
python predict.py "My bank transfer is still pending"
```

`finalize.py` trains the additional five-epoch warm-start candidate before selecting the neural checkpoint and evaluating test. Its head starts from the fit-trained frozen-BGE Logistic Regression; encoder and head are then updated jointly. Both candidates are compared using validation scores. The recovered raw candidate has nine completed validation epochs because host execution stopped during its tenth epoch. This stage can also take substantial time on CPU.

For cached offline execution, set `HF_HOME` to your Hugging Face cache directory and `HF_HUB_OFFLINE=1`. A fresh machine needs internet for public downloads. CPU execution is supported; Transformer fine-tuning is substantially faster on GPU.

## Files

| Location | Contents |
| --- | --- |
| `notebooks/Banking77_Colab.ipynb` | Self-contained Colab frontend |
| `modules/` | Data, features, model training, evaluation and diagnostics |
| `features/` | Selected sparse `.h5`, frozen BGE `.npy`, labels, split manifest and checksums |
| `models/` | Fitted vectorizers/classifiers and neural checkpoints |
| `reports/report/main.tex` | Compact editable XeLaTeX source; sections and figures in the same folder |
| `reports/results/` | Validation grids, selections, test predictions, metrics, ablations and error analysis |
| `reports/verification.json` | Technical verification and unconfirmed submission items |
| `TEAM.json` | Course, member and submission declarations |
| `docs/Assignment.pdf` | Supplied assignment brief |

Extracted features, predictions and fitted classifiers are included with this branch. Large neural checkpoints use Git LFS; run `git lfs pull` after cloning to obtain them once the branch is published. The brief requests a ZIP with `notebooks/`, `modules/`, `reports/` and `features/` at submission time; the working project remains directly accessible as ordinary files.

## Reproducibility and completion

Rebuild the notebook after source changes. Generate the report from completed experiment records, then run `verify_submission.py`. The test set was inspected in earlier project iterations, and the report documents this history. Single-seed results and bootstrap intervals do not quantify training-seed variation.

Confirm dataset registration with the instructor. Instructor, group and student fields in `TEAM.json` are intentionally blank; fill them with confirmed information before submission. Attach genuine collaboration evidence and confirm contribution percentages. Direct hosted Colab execution must be confirmed independently of local execution checks. `reports/verification.json` records these items separately from the technical checks.

## Cross-dataset comparison

The comparison applies the selected Banking77 model configurations to AG News and Rotten Tomatoes using 2,000 fit rows per dataset and their official test splits. The external datasets have their own fitted vocabulary, model heads and label sets.

```powershell
python run_cross_dataset.py
python run_cross_dataset.py --include-bge --epochs 5
```

The first command writes the hybrid TF-IDF results and predictions to `reports/results/cross_dataset/`. The second includes the frozen and fine-tuned BGE runs under `reports/results/cross_dataset_full/`. Pass `--cache-root <path>` to use cached datasets and model weights.
