# Banking77 intent classification — Machine Learning Task 2

HCMUT, Faculty of Computer Science and Engineering. Semester I, academic year 2026–2027.

Course CO3117. Instructor Trương Vĩnh Lân. Course and group metadata are maintained in `TEAM.json`.

- Nguyễn Trọng Nhân (2452883), nhan.nguyen2452883@hcmut.edu.vn, 50% — data inspection, TF-IDF features, classical classifier search and ablations.
- Dương Minh Nhật (2452889), nhat.duongminhnickct@hcmut.edu.vn, 50% — BGE embeddings, fine-tuning, Colab execution and cross-dataset evaluation.

## Experiment

Classify customer queries into 77 banking intents. Compare word TF-IDF, character TF-IDF and their concatenation with Multinomial NB, Logistic Regression and Linear SVM. Compare frozen BGE-small sentence embeddings with Logistic Regression and Linear SVM. Fine-tune the BGE encoder and a 77-way head jointly for the deep-learning extension.

The fixed fit/validation/test split is shared by all models. Vocabularies and scalers are fitted on fit data. Validation Accuracy selects configurations, with macro-F1 as tie-breaker. Neural checkpoints are selected before held-out test evaluation. Exact text overlaps are removed from development against validation/test. Source revisions, split hashes, feature checksums, predictions and settings are stored with results.

Public data and model

- [Banking77 downloadable files](https://huggingface.co/datasets/mteb/banking77/tree/18072d2685ea682290f7b8924d94c62acc19c0b2).
- [AG News downloadable files](https://huggingface.co/datasets/fancyzhx/ag_news/tree/eb185aade064a813bc0b7f42de02595523103ca4).
- [Rotten Tomatoes downloadable files](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes/tree/aa13bc287fa6fcab6daf52f0dfb9994269ffea28).
- [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`.
- [Source repository](https://github.com/NickCT1612yuri/Machine_Learning_Assignment).

## Google Colab

The Banking77 figures, tables, features and models in this branch are from
the complete hosted Colab run on a Tesla T4. The execution context is in
`reports/execution_context.json`. The original verifier output, test log
and source manifest are in `reports/provenance/`.

Open the [shared Colab with outputs](https://colab.research.google.com/drive/1loXRsv8HjkInNHEPwgwoRmZPdsOhtDHV?usp=sharing) or view the [archived run](notebooks/Banking77_Colab_Run.ipynb).
Open the [runnable notebook in Colab](https://colab.research.google.com/github/NickCT1612yuri/Machine_Learning_Assignment/blob/feature/banking77-final/notebooks/Banking77_Colab.ipynb) or upload `notebooks/Banking77_Colab.ipynb`. Choose a fresh GPU runtime and **Runtime → Run all**. The notebook restores its embedded code, installs dependencies and downloads public data and model weights. Set `RUN_EXTERNAL=True` to also repeat the AG News and Rotten Tomatoes comparison.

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

`finalize.py` trains the additional warm-start candidate before selecting the neural checkpoint and evaluating test. The head starts from the fit-trained frozen-BGE logistic regression. The encoder and head are then updated jointly. In the archived Colab run, the random and warm candidates completed 10 and 5 epochs, respectively.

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

The verification file distinguishes completed technical checks from administrative fields that still need confirmation.

## Cross-dataset comparison

Table 9 combines Banking77 results from hosted Colab with earlier local CPU
runs on AG News and Rotten Tomatoes. Each external study uses 2,000 fit
rows, its official test split, and a separately fitted vocabulary and model
head. Per-dataset run metadata identifies the settings and held-out splits.

```powershell
python run_cross_dataset.py --include-bge --epochs 5
```

This command writes all three families under `reports/results/cross_dataset_full/`. Use `--output <path>` to preserve the archived measurements when running a new comparison.

Run `python measure_report.py` to regenerate the supplementary dataset profiles and CPU inference timings. Pass `--cache-root <path>` to use the prepared Hugging Face cache.
