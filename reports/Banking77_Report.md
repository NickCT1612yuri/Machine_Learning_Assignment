
## Banking77 intent classification

Lexical features, frozen sentence embeddings and supervised Transformer fine-tuning

Ho Chi Minh City University of Technology, VNU-HCM
Faculty of Computer Science and Engineering
Semester I, academic year 2026-2027

| Student | ID | Email |
| --- | --- | --- |
|  |  |  |
|  |  |  |

Group:
Course code: CO3117
Instructor:

Abstract

We classify short English banking queries into 77 intents. Three lexical representations (word TF-IDF, character TF-IDF and their concatenation) are compared with frozen BGE-small embeddings and a supervised fine-tuned BGE encoder. All classifiers are trained on the same 8,488 fit examples and selected on 1,498 validation examples. Accuracy is the primary selection metric; macro-F1 breaks ties. The held-out set has 3,076 examples. The validation-selected deployment model is finetuned_bge; its held-out Accuracy is 93.79% and macro-F1 is 93.78%. Extracted HDF5 and NumPy features are read back by the classical classifiers. Every result in this report is generated from the stored predictions and experiment records.

Completion status

The technical experiments are recorded below. Course/instructor/email fields, dataset approval and external collaboration evidence require group confirmation wherever marked. The recorded local notebook execution is distinguished from execution on the hosted Google Colab service.


## 1. Task and assignment coverage

The task is single-label, closed-set intent classification. Given a customer query, predict one of 77 known labels. The study asks whether character features improve a strong lexical baseline, whether frozen semantic features add value, and whether task adaptation improves a pretrained encoder.

| Requirement | Implementation |
| --- | --- |
| EDA | Class sizes, word counts, length histogram, vocabulary, frequent words and data-quality checks |
| Traditional features | Word, character and concatenated TF-IDF; NB, logistic regression, linear SVM |
| Modern features | Frozen BGE-small CLS vectors, L2-normalised; stored as .npy |
| Persistence | Selected sparse features saved to .h5; loaded before final classical model fitting |
| Configuration | Tokenizer, stop words, n-gram ranges, embedding family, classifier and padding |
| Experiments | Validation grid, controlled ablations, held-out metrics, bootstrap and errors |
| Deep learning extension | Encoder and classification head jointly adapted with cross-entropy |
| Colab | Self-contained notebook; public downloads, installations, source and results |
| Final deliverables | notebooks/, modules/, reports/, features/ and reproducibility records |

The grading rubric allocates 40% to pipeline completion, 25% to analysis and experiments, 20% to the report, 10% to deliverables and 5% to teamwork. The assignment offers additional bonuses for a deep-learning comparison and a documented GitHub repository. It specifies no minimum predictive accuracy.


## 2. Data and quality control

Dataset source: mteb/banking77 on Hugging Face [1,2]. Dataset revision 18072d2685ea682290f7b8924d94c62acc19c0b2. This MTEB snapshot is the exact experimental source. Counts and results should not be treated as directly interchangeable with another Banking77 release or splitting protocol.

| Property | Observed value |
| --- | --- |
| Fit / validation / test | 8,488 / 1,498 / 3,076 |
| Labels | 77 |
| Fit class range | 30 to 159 |
| Mean / median / P95 words | 11.97 / 10 / 29 |
| Regex vocabulary | 2,243 |
| Missing/blank train / test | 0 / 0 |
| Development overlap removed | Fit 6; validation 1 |

Text cleaning repairs HTML entities, strips markup and collapses whitespace. The official development split is stratified 85/15 with seed 42. Exact cleaned-text matches against test are removed from development; fit matches against validation are also removed. This deterministic overlap audit uses text equality without test labels. Test order and label membership are retained. The split file records cleaned text, integer labels and SHA-256 fingerprints.

The original dataset and external encoder can contain near-duplicate or pretraining overlap beyond this exact-match check. Such overlap has not been exhaustively excluded. In particular, public benchmark exposure during encoder pretraining is unknown.

![Figure](figures/eda.png)


## 3. EDA interpretation and protocol

A small domain vocabulary is shared by many intents. Terms such as card, transfer and money occur across labels, so distinctions often depend on combinations, status and direction. The fit distribution is moderately imbalanced, making per-class recall and macro-F1 useful alongside accuracy. Frequent tokens alone cannot establish which features distinguish labels.

BGE tokenizer audit on fit texts: mean length 16.19, P95 36, maximum 98 tokens including special tokens. At max_length=64, 24 fit texts (0.28%) exceed the budget. These measured subword lengths determine the actual truncation rate.

Protocol

1. Fix the source snapshot, cleaned splits, seed and search grids.
2. Fit vocabularies, inverse document frequencies and scalers using fit data.
3. Train candidate classifiers on fit and select by validation Accuracy, then macro-F1.
4. Train neural candidates without evaluating test after every epoch. Select the checkpoint and learning rate on validation.
5. Evaluate the selected representative of each family on test; select the deployment family from validation rankings.
6. Save labels, predictions, probabilities, confidence intervals, per-class reports and error examples.

Earlier project iterations inspected this public test set. The final evaluation follows a fixed validation-based protocol, but the test set is not a completely untouched confirmatory sample across the entire project history. The final results describe this benchmark rather than an estimate for all banking traffic.


## Architecture and persisted artifacts

![Figure](figures/pipeline.png)

The two feature-based branches explicitly read the persisted representation before fitting their final classical classifier. The end-to-end branch learns an adapted encoder and a classification head together and stores the validation-selected weights. Common cleaned texts, label mapping and split fingerprints make the three paths comparable.

The output representation is checked independently from the score calculation: array row counts must match labels, sparse CSR structure must round-trip, dense values must be finite, and frozen sentence vectors must have unit norm. Prediction files allow every accuracy and macro-F1 result to be recomputed without training.


## 4. Traditional pipeline

Word TF-IDF represents unigrams or unigrams+bigrams after regex or whitespace tokenization. Stop-word removal is configurable. Character TF-IDF uses char_wb 3-5 or 3-6 grams, capturing subword fragments and some spelling variation. The hybrid representation concatenates independently L2-normalised word and character feature blocks. It retains both lexical and subword signals [3].

For positive term frequency tf, the weight is (1 + log(tf)) * (log((1+n)/(1+df)) + 1), followed by row L2 normalisation. Terms seen in fewer than two fit documents are omitted. Vocabulary and IDF use fit texts exclusively. There is no arbitrary feature-count cap.

| Component | Search |
| --- | --- |
| Word / hybrid preprocessing | 2 tokenizers x 2 stop-word options x 2 n-gram ranges |
| Character preprocessing | char_wb (3,5) or (3,6) |
| Multinomial NB | alpha = 0.01, 0.03, 0.1, 0.3, 1, 3 |
| Logistic regression | C = 1, 4, 16, 64; max_iter = 2000 |
| Linear SVM | C = 0.1, 0.3, 1, 3; max_iter = 5000 |

Multinomial NB combines class priors with conditionally independent feature evidence. Logistic regression learns class-dependent linear scores under cross-entropy and L2 regularisation. Linear SVM uses a squared hinge margin objective. All three accept the nonnegative sparse TF-IDF representations. Larger C weakens regularisation. NB smoothing avoids zero token likelihoods.

For each representation/classifier pair, the selected configuration is transformed into fit/validation/test matrices and saved as CSR arrays inside HDF5. The final classifier is fitted to the matrix read back from that file. Its vectorizer and model are persisted for prediction on new text.


## 5. Frozen and fine-tuned Transformers

Frozen BGE-small

The model BAAI/bge-small-en-v1.5 is a pretrained sentence encoder [4]. The last-layer CLS state is L2-normalised to a 384-dimensional vector. It runs in evaluation/inference mode and its weights are fixed. Embeddings are written as float32 .npy arrays, loaded, and used by logistic regression or Linear SVM. Unscaled features use C in {0.003, 0.03, 0.3, 3, 30}. With StandardScaler, logistic regression uses {0.0003, 0.003, 0.03, 0.3} and SVM uses {0.0003, 0.003, 0.03}. The scaler is fitted on fit embeddings only. These scale-adjusted ranges avoid excessively weak regularisation and impractical SVM solve times after standardisation.

Model revision: 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a. Dynamic and fixed padding retain attention masks and use identical truncation. An explicit padding equivalence check is recorded in padding_check.json. Embedding values may differ slightly across numerical backends.

Supervised fine-tuning

A 77-way linear head with dropout 0.1 is attached to the last-layer CLS vector. The encoder and head are jointly updated using cross-entropy, AdamW and weight decay 0.01. The classifier learning rate is five times the encoder rate. Linear warm-up occupies 10% of scheduled updates, followed by linear decay; gradient norm is clipped to 1.0. This is the end-to-end deep-learning extension [5].

The selected candidate uses encoder learning rate 1e-05, batch size 32, maximum sequence length 64, seed 42 and a cap of 5 epochs. Its best checkpoint is epoch 4. Checkpoints are selected by validation Accuracy with macro-F1 as tie-breaker. Training stops after three epochs without improvement. Saved checkpoints contain CPU tensors, the encoder configuration and the tokenizer.

The search compares random-head fine-tuning with a warm-started variant; candidate learning rates and validation outcomes are listed on the next page. The warm-started model uses L2-normalised CLS features and a head initialised from the fit-trained BGE logistic regression. If the linear pipeline uses StandardScaler, its scale and intercept are absorbed into the initial head weights. Its initial logits therefore reproduce the linear classifier on the same embeddings. All encoder/head weights are then adapted jointly. Learning rate, initialisation, epoch cap, batch size and validation outcomes are saved in neural_candidates.csv. Test evaluation follows candidate selection; this finite search does not establish a globally optimal architecture.


## Neural model selection and training

| Encoder LR | Initial head | Best epoch | Val Acc % | Val F1 % |
| --- | --- | --- | --- | --- |
| 2e-05 | random head | 8 | 90.39 | 90.43 |
| 1e-05 | fit-trained Logistic Regression | 4 | 92.59 | 92.40 |

The candidate table lists every completed candidate used in selection. Raw-head fine-tuning uses a ten-epoch cap; warm-start adaptation uses a five-epoch cap. Both use batch size 32, a 64-token budget and seed 42. Histories include only completed training/validation epochs. A host interruption during the raw candidate's tenth epoch left nine fully validated epochs; selection retains the best saved checkpoint from those nine. The checkpoint restoration audit checks that it reproduces its recorded validation probabilities.

![Figure](figures/neural_curves.png)

The restored model is the highest validation-ranked checkpoint across the configured candidates. Epochs after the selected checkpoint illustrate the stability or deterioration of validation performance under continued fit optimisation. Test scores were not used to choose the checkpoint. The warm-start candidate changes both initialisation and learning rate, so this comparison cannot isolate their individual effects. Larger models or alternative pretraining could produce different rankings.


## 6. Validation and controlled ablations

| Family | Val Acc % | Val F1 % | alpha / C |
| --- | --- | --- | --- |
| bge_svm | 92.06 | 91.87 | 3.0 |
| bge_logreg | 91.79 | 91.71 | 30.0 |
| word_char_svm | 89.99 | 89.85 | 3.0 |
| word_char_logreg | 89.19 | 88.77 | 64.0 |
| char_logreg | 88.72 | 88.46 | 64.0 |
| word_svm | 88.45 | 87.82 | 1.0 |
| word_logreg | 88.38 | 88.00 | 16.0 |
| char_svm | 88.18 | 87.79 | 1.0 |
| word_char_nb | 86.38 | 85.82 | 0.03 |
| char_nb | 85.31 | 84.77 | 0.03 |
| word_nb | 84.91 | 84.06 | 0.03 |

The classical search evaluated 269 configurations. Each row above is the validation-selected representative of its family. Close differences on a fixed validation set can reflect selection noise. A single split and one initialisation seed limit conclusions about variability between retraining runs.

| Controlled variant | Val Acc % | Val F1 % |
| --- | --- | --- |
| anchor | 89.99 | 89.85 |
| remove_stop_words | 87.58 | 87.19 |
| whitespace | 89.19 | 89.19 |
| unigrams | 87.92 | 87.49 |
| word_only | 88.05 | 87.69 |

Ablations hold the anchor Linear SVM C=3 and all unmentioned settings fixed. The anchor uses regex tokens, retained stop words, word 1-2 grams and character 3-5 grams. Removing characters, changing tokenizer, removing stop words or dropping word bigrams is tested separately. These are validation observations, with no causal claim about individual words.


## Selected lexical configurations

| Family | Tokenizer | Remove SW | Word max n | Char max n | alpha / C |
| --- | --- | --- | --- | --- | --- |
| word_nb | regex | False | 2 | - | 0.03 |
| word_logreg | regex | False | 2 | - | 16.0 |
| word_svm | regex | False | 1 | - | 1.0 |
| word_char_nb | regex | False | 2 | 5 | 0.03 |
| word_char_logreg | regex | False | 2 | 5 | 64.0 |
| word_char_svm | regex | False | 2 | 5 | 3.0 |
| char_nb | - | - | - | 5 | 0.03 |
| char_logreg | - | - | - | 5 | 64.0 |
| char_svm | - | - | - | 5 | 1.0 |

For pure character features, word tokenizer, stop-word removal and word n-grams are inactive. Word features have no character block. Each hybrid block retains its own vocabulary and normalisation, and concatenation gives the two blocks equal implicit weight. This finite search does not include learned block weighting.

When both hybrid blocks are nonzero, their concatenation has norm sqrt(2), whereas a single normalised block has norm 1. Removing the character block therefore changes both available information and feature geometry at fixed C. The block-removal ablation measures that combined representation change; it does not isolate a pure semantic contribution independent of regularisation scale.

Against the fixed anchor, validation changes are remove_stop_words: -2.66 macro-F1 percentage points; whitespace: -0.66 macro-F1 percentage points; unigrams: -2.36 macro-F1 percentage points; word_only: -2.16 macro-F1 percentage points. Character fragments can share evidence across related forms and punctuation variants. Word bigrams preserve local combinations such as transfer timing or card arrival. Standard stop-word removal may delete question words or negation useful for intent discrimination. The controlled comparisons quantify changes for this split and model, while the mechanism explanations remain hypotheses.


## 7. Held-out results

| Family | Acc % | P % | R % | F1 % |
| --- | --- | --- | --- | --- |
| word_nb | 85.73 | 86.38 | 85.72 | 85.65 |
| word_logreg | 89.17 | 89.64 | 89.17 | 89.18 |
| word_svm | 89.11 | 89.55 | 89.10 | 89.09 |
| word_char_nb | 89.17 | 89.56 | 89.17 | 89.14 |
| word_char_logreg | 91.06 | 91.44 | 91.06 | 91.07 |
| word_char_svm | 90.96 | 91.21 | 90.96 | 90.95 |
| char_nb | 86.44 | 86.79 | 86.44 | 86.36 |
| char_logreg | 90.21 | 90.58 | 90.21 | 90.21 |
| char_svm | 90.25 | 90.50 | 90.24 | 90.21 |
| bge_logreg | 93.47 | 93.77 | 93.46 | 93.46 |
| bge_svm | 93.34 | 93.63 | 93.33 | 93.32 |
| finetuned_bge | 93.79 | 94.03 | 93.78 | 93.78 |

The family selected before comparing test results is finetuned_bge. It has 93.79% test Accuracy and 93.78% macro-F1. Precision and recall are macro-averaged over intent classes. The benchmark test distribution is approximately balanced; real deployment may have different class frequencies and unknown intents.

| Family | F1 CI low % | F1 CI high % |
| --- | --- | --- |
| word_nb | 84.31 | 86.79 |
| word_logreg | 87.93 | 90.14 |
| word_svm | 87.88 | 90.12 |
| word_char_nb | 87.94 | 90.15 |
| word_char_logreg | 89.92 | 91.98 |
| word_char_svm | 89.85 | 91.84 |
| char_nb | 85.00 | 87.44 |
| char_logreg | 89.12 | 91.22 |
| char_svm | 89.13 | 91.18 |
| bge_logreg | 92.51 | 94.27 |
| bge_svm | 92.36 | 94.18 |
| finetuned_bge | 92.88 | 94.53 |

Intervals are percentile bootstrap intervals from 1,000 shared test resamples, seed 42. They describe variation from resampling test examples, conditional on fitted models. They do not measure uncertainty due to training seeds, hyperparameter search, encoder pretraining or deployment drift. Paired differences against the validation-selected family are stored in paired.csv.


## Continued


## Metric definitions and comparison

Accuracy is the fraction of all test queries assigned their correct intent. For intent k, precision is TP_k/(TP_k+FP_k), recall is TP_k/(TP_k+FN_k), and F1 is 2*precision*recall/(precision+recall). Macro precision, recall and F1 are the means of their 77 class-level values. Undefined divisions use zero. Macro-F1 is computed by averaging class F1 scores, rather than taking the harmonic mean of macro precision and macro recall.

![Figure](figures/model_comparison.png)

The plotting order comes from validation Accuracy and macro-F1. Displaying test scores does not alter deployment selection. The full numerical tables retain precision, recall, macro-F1 intervals and prediction costs for each fitted family.


## Performance and computational trade-offs

The validation-selected lexical family is word_char_svm, with test Accuracy 90.96% and macro-F1 90.95%. The selected frozen-feature family is bge_svm, with test Accuracy 93.34% and macro-F1 93.32%. Fine-tuning gives test Accuracy 93.79% and macro-F1 93.78%. These values compare models selected before observing their final test ranking.

On the held-out split, the frozen-feature minus lexical difference is +2.37 macro-F1 percentage points. The fine-tuned minus frozen-feature difference is +0.46 points. These observed differences reflect both representation and classifier/optimisation choices under their configured search spaces.

| Against reference | Gap F1 pp | 95% CI pp |
| --- | --- | --- |
| word_char_svm | +2.86 | [+1.98, +3.70] |
| bge_svm | +0.46 | [-0.04, +0.95] |

The paired reference is finetuned_bge. Intervals spanning zero are compatible with either ordering for test resampling under the fitted models. Intervals excluding zero describe evidence for a difference under this fixed protocol, with the project-wide test exposure and single-seed limitations stated earlier.

The selected neural candidate required 82.4 minutes for its training/validation loop on cpu. Pretrained model loading and dataset preparation are outside this timer. Classical fit time and encoder extraction time are stored separately in validation.csv. Test_prediction_seconds measures predictions on saved feature matrices for classical models and encoder-plus-head forward passes for the neural model. Neural model loading, tokenization and checkpoint-validation checks are outside that forward timer. The timing_scope column identifies these distinct costs; a uniform end-to-end latency comparison would also include classical feature extraction.

TF-IDF is interpretable through token weights and avoids a pretrained encoder dependency. Frozen embeddings permit reuse across several small heads. Fine-tuning adapts the representation to banking labels and requires substantially more computation and checkpoint storage. A deployment choice can account for these costs as well as prediction quality.


## 8. Errors and practical interpretation

![Figure](figures/confusion.png)

| true | predicted | count |
| --- | --- | --- |
| pending_transfer | transfer_timing | 4 |
| top_up_reverted | top_up_failed | 4 |
| card_arrival | card_delivery_estimate | 4 |
| card_delivery_estimate | card_arrival | 4 |
| balance_not_updated_after_bank_transfer | transfer_timing | 4 |
| balance_not_updated_after_bank_transfer | pending_transfer | 3 |

Frequent intent confusions should be interpreted at the utterance level. Several labels describe closely related payment states, directions or reasons. Error_examples.csv preserves every misclassified sentence with its true and predicted label for manual inspection. A high overall score can still conceal low recall on a particular service intent.


## 9. Per-intent performance and examples

| Intent | P % | R % | F1 % | N |
| --- | --- | --- | --- | --- |
| balance_not_updated_after_bank_transfer | 81.08 | 75.00 | 77.92 | 40 |
| pending_transfer | 87.88 | 74.36 | 80.56 | 39 |
| transfer_not_received_by_recipient | 83.33 | 89.74 | 86.42 | 39 |
| transfer_timing | 80.85 | 95.00 | 87.36 | 40 |
| card_arrival | 87.50 | 87.50 | 87.50 | 40 |
| declined_transfer | 96.97 | 80.00 | 87.67 | 40 |
| failed_transfer | 85.71 | 90.00 | 87.80 | 40 |
| fiat_currency_support | 94.29 | 82.50 | 88.00 | 40 |

Text: How do I locate my card?
True: card_arrival
Predicted: lost_or_stolen_card

Interpretation: a request to locate a card can refer either to tracking an undelivered card or finding a card already held by its owner. The annotation chooses arrival, while the prediction follows the lost-card interpretation. The utterance alone leaves the delivery/possession context implicit.

Text: When will I get my card?
True: card_arrival
Predicted: card_delivery_estimate

Interpretation: the expected label concerns card arrival, while the predicted label concerns a delivery estimate. These labels share delivery and timing language. This example shows a narrow intent boundary rather than a complete failure to recognise the banking topic. More explicit status context could help distinguish the two meanings.

Text: How long does a card delivery take?
True: card_arrival
Predicted: card_delivery_estimate

Interpretation: the expected label concerns card arrival, while the predicted label concerns a delivery estimate. These labels share delivery and timing language. This example shows a narrow intent boundary rather than a complete failure to recognise the banking topic. More explicit status context could help distinguish the two meanings.

These examples are selected in test-file order for illustration. Model changes are selected on validation data, not chosen from individual test errors. Follow-up improvements would require another held-out evaluation sample to obtain a fresh confirmatory estimate.


## 10. Reproducibility and use

Runtime 3.13.5. Recorded packages: {"numpy": "2.3.1", "pandas": "2.3.0", "scipy": "1.16.0", "scikit-learn": "1.7.0", "torch": "2.10.0", "transformers": "5.17.0", "datasets": "5.0.1", "h5py": "3.16.0", "matplotlib": "3.10.3"}. Hardware for this local run is PyTorch CPU; accelerator availability is detected at execution. Source model and dataset revisions are pinned. Transformers tokenization and random initialisation can still show small backend-dependent differences.

Execution record: Completed lexical artifacts and frozen embeddings reused after cancelling impractical scaled-SVM C values; frozen extraction timer was not retained. The final grids can be run from scratch with the supplied source. Missing extraction-time values in the recovered records are not interpreted as zero-cost extraction.

Notebook workflow: install requirements; write the embedded Python modules; configure dataset mode, preprocessing choices and padding; run fit/validation searches; train and choose neural candidates; evaluate; inspect EDA and metric tables; generate the PDF and validate feature artifacts. Data and encoder are downloaded from the public Hugging Face identifiers in the notebook. A personal Drive mount is unnecessary.

Local commands:
python main.py --stage search
python train_neural.py --lr 2e-5 --epochs 10
python finalize.py
python build_report.py
python verify_submission.py
python predict.py "My bank transfer is still pending"

Files in features/ include selected sparse matrices, BGE vectors, label arrays, labels.json, the text split manifest and integrity hashes. Models and vectorizers in models/ support local inference. reports/results/ contains all selection and evaluation records. The standard .npy arrays can be read with numpy.load; sparse .h5 matrices can be read with modules.features.load_sparse.

Validation evidence is recorded in reports/verification.json and the executed local notebook. Hosted Colab Run all, LMS registration and instructor confirmation are separately declared in the final readiness checklist. Internet restrictions on the local execution host required reuse of already-downloaded Hugging Face files.


## 11. Team and submission declarations

Instructor and student identity fields are deliberately blank as requested. The table reserves space for actual member ownership and contribution percentages; fill it from confirmed group work before submission.

| Member | Declared area | Contribution |
| --- | --- | --- |
|  | EDA, traditional features, analysis and report review |  |
|  | Splitting, embeddings, neural training, evaluation and notebook |  |

Dataset registration: Pending confirmation by the group
Collaboration evidence: Verified public Git history is attached in reports/evidence/git_collaboration.csv and README.md; author identity mapping and contribution percentages require group confirmation

The brief requires groups of 2-3 students and registration through the Google Sheet linked on the course LMS. Periodic progress reports follow the instructor's published schedule. Final submission goes to the designated instructor-shared Google Drive folder; the deadline is the one posted on LMS. No deadline or registration status is invented here. The working deliverables are ordinary files; the brief requests notebooks/, modules/, reports/ and features/ inside a ZIP at final submission.

The attached Git history records contributions under two distinct author identities and includes an integration commit merging an individual pipeline into the shared report workflow. Every row links to its public commit. This is evidence of repository activity and integration; it does not establish meetings, author identity mapping or contribution percentages. Student identity and percentage fields are intentionally left blank for confirmed completion by the group.

Course and instructor identity, member email addresses, genuine collaboration material and LMS registration cannot be inferred from experiment logs. TEAM.json is the single editable metadata source for this report. Regenerate the report after confirmed updates. The technical source code, dataset, feature persistence, test predictions and evaluation can be inspected independently.

Limitations

One splitting seed and a finite parameter grid were used. The neural search uses locally available pretrained weights and CPU resources. Public pretraining exposure is not fully auditable. Exact-match filtering does not identify every semantic duplicate. Bootstrap intervals exclude training variability. Benchmark performance does not establish readiness for automated banking decisions or detection of out-of-scope queries.

Conclusion

The experiment delivers configurable lexical and semantic feature pipelines with persisted features, together with supervised Transformer adaptation. The validation-selected family finetuned_bge reaches 93.79% Accuracy and 93.78% macro-F1 on the recorded held-out split. Per-intent reports and reproducibility artifacts support assessment of this result under the stated protocol.


## Continued


## References and artifact locations

[1] Casanueva et al. (2020). Efficient Intent Detection with Dual Sentence Encoders. NLP4ConvAI. https://aclanthology.org/2020.nlp4convai-1.5/

[2] MTEB Banking77 dataset snapshot. https://huggingface.co/datasets/mteb/banking77

[3] scikit-learn official documentation. Text feature extraction, TF-IDF and character n-grams. https://scikit-learn.org/stable/modules/feature_extraction.html

[4] BAAI. BGE-small-en-v1.5 official model card. https://huggingface.co/BAAI/bge-small-en-v1.5

[5] Hugging Face Transformers official documentation. Fine-tuning. https://huggingface.co/docs/transformers/training

[6] HCMUT MyBK course mapping. CO3117, Hoc may (Machine Learning). https://mybk.hcmut.edu.vn/bksi/vi/blog/danh-muc-mon-trung

[7] Course Assignment: Machine Learning. Semester I, Academic Year 2026-2027. HCMUT. Supplied brief, docs/Assignment.pdf.

Repository: https://github.com/NickCT1612yuri/Machine_Learning_Assignment
Development branch: feature/banking77-final
Notebook: notebooks/Banking77_Colab.ipynb
Features: features/
Results: reports/results/
Rebuild script: build_report.py
Model selection: reports/results/selected.json and neural_candidates.csv


## Appendix A. Additional corpus statistics

| Statistic | Value |
| --- | --- |
| Source training rows before overlap filtering | 9993 |
| Source test rows | 3076 |
| Exact duplicates within source train / test | 0 / 0 |
| Maximum fit word count | 79 |
| Share of vocabulary occurring once | 38.12% |
| Fit queries containing detected negation | 25.86% |

The pinned MTEB snapshot is used throughout. Long queries are retained; length is handled by documented truncation rather than deleting them as outliers. Vocabulary singleton share is descriptive: TF-IDF subsequently applies min_df=2. Negation detection is a regex audit and is not treated as an additional classifier feature.

| Frequent word | Fit occurrences |
| --- | --- |
| i | 7021 |
| my | 4848 |
| to | 3416 |
| a | 3026 |
| the | 2946 |
| card | 2296 |
| is | 2010 |
| it | 1566 |
| can | 1561 |
| do | 1554 |
| for | 1328 |
| how | 1301 |
| why | 1173 |
| up | 1161 |
| what | 1159 |

Counts include stop words and repeated occurrences within a query. The main EDA figure instead shows content-word frequencies after excluding the standard English stop-word list for display. Both views derive from fit data; neither uses test labels to choose vocabulary.


## Appendix A. Processing flow in detail

A1. Acquire and identify the corpus

load_corpus downloads the pinned mteb/banking77 revision. Each example supplies text and an integer label. The label mapping is recovered from the dataset metadata or label_text column, ordered by integer ID. Missing text and cleaned blank strings are excluded and counted. No synthetic examples or external training labels are added.

A2. Clean and audit

clean_text repairs HTML entities, strips markup, replaces backslashes with spaces and collapses whitespace. It does not stem or lemmatise words. Original casing is retained for the pretrained tokenizer. Classical word vectorizers apply lowercase during their own transformation. Exact text equality is audited after cleaning; this does not establish semantic deduplication.

A3. Construct development partitions

The source training rows are stratified by label into fit and validation with test_size=0.15 and random_state=42. Development texts matching a test text are excluded without using test labels. Fit rows matching retained validation texts are then excluded. The official test partition remains in its original order. The same final partitions feed every model.

A4. Freeze row identity and labels

prepare writes features/splits.csv with split, row index, cleaned text, label and text SHA-256; labels.json defines class names. y_fit.npy, y_val.npy and y_test.npy store aligned labels. A training fingerprint hashes fit/validation texts, labels and label mapping. Test labels are excluded from this checkpoint-cache identity.

A5. Explore fit data

run_eda counts regex word tokens, examples per label, vocabulary, singleton words, negation occurrences and frequent terms. It reports length mean, median, 95th percentile and maximum. Plots show sorted class counts, the word-length histogram and frequent content words. The stop-word-filtered frequency plot is descriptive and does not change the training preprocessing choice.

A6. Build classical representations

For each configured representation, the vectorizer is fitted once on fit texts and transforms validation. Word and hybrid configurations vary regex/whitespace tokenization, stop-word removal and word n-grams. Character features use boundary-aware char_wb n-grams. NB smoothing or linear-model C is varied while holding the current feature matrix fixed.

A7. Save and read features

For each selected lexical family, the fit-trained vectorizer transforms fit, validation and test. save_sparse writes compressed CSR data, indices, indptr, shape and labels to HDF5. load_sparse reconstructs CSR matrices; the final classifier is fitted to that read-back matrix. Frozen BGE vectors are similarly saved to .npy and reloaded before linear-head training.


## Continued

A8. Train modern feature heads

Frozen BGE runs in inference mode, uses the final CLS token and normalises its 384-dimensional vector. Token truncation is fixed at 64. Attention masks hide dynamic or fixed padding. Logistic Regression and Linear SVM operate on the read-back arrays, with optional StandardScaler fitted only on fit vectors.

A9. Adapt the neural model

Random-head candidates and a fit-trained-logistic-head candidate jointly update the encoder and classifier. A seeded permutation defines each epoch. Each batch performs forward pass, cross-entropy, zeroing of previous gradients, backpropagation, gradient clipping, AdamW update and schedule update. Evaluation mode disables dropout for validation. Checkpoint selection never uses per-epoch test scores.

A10. Select, evaluate and analyse

Within each family, validation Accuracy is maximised, breaking ties by macro-F1. The same rule selects the neural candidate and deployment family. The selected models predict the common test rows. Evaluation writes aggregate and per-class metrics, predictions, probabilities where available, shared bootstrap resamples, paired differences, confusion counts and misclassified texts.

A11. Verify and reproduce

Diagnostics compare saved models with their selected validation records, inspect convergence, check feature shapes and norms, and audit padding. The submission verifier recomputes test metrics from saved predictions, checks hashes and exact split separation, runs regression tests and checks notebook/source equality. Unknown administrative facts and hosted-runtime checks remain explicitly separate from numerical verification.


## Appendix B. Model objectives and updates

| Encoder architecture property | Value |
| --- | --- |
| Transformer layers | 12 |
| Hidden dimensions / attention heads | 384 / 12 |
| Feed-forward intermediate dimensions | 1536 |
| Tokenizer vocabulary size | 30522 |
| Experiment token budget / label count | 64 / 77 |

Architecture values are read from the selected checkpoint's saved encoder configuration. The experiment truncates at 64 tokens even if the underlying encoder supports a longer positional range. The task head maps the final CLS representation to 77 scores; the warm-start variant first applies L2 normalisation.

Multinomial Naive Bayes

For class k and nonnegative feature vector x, the predicted class maximises log P(k) + sum_j x_j log theta_kj. Additive smoothing estimates theta_kj from fit feature mass with alpha added to every feature. On TF-IDF, the inputs are fractional feature weights rather than literal token counts; the method remains a useful empirical baseline, while its count-generating interpretation is approximate.

Multinomial Logistic Regression

A class score is z_k=w_k^T x+b_k. Softmax gives p_k=exp(z_k)/sum_c exp(z_c). Optimisation minimises cross-entropy with L2 regularisation controlled by inverse strength C. All 77 classes are fitted jointly. Increasing C reduces regularisation; a larger C does not guarantee better validation accuracy. The probability vector sums to one, but this property alone does not establish calibration.

Linear Support Vector Machine

LinearSVC uses one-versus-rest binary objectives by default. For each binary target y in {-1,+1}, squared hinge loss is max(0,1-y(w^T x+b)) squared, together with L2 regularisation. The predicted class has the largest decision score. LinearSVC does not supply calibrated probabilities, so the implementation does not invent probabilities or report probability-based calibration scores for it.

Supervised Transformer adaptation

Let h_theta(t) be the last-layer CLS state of tokenised query t. A random-head candidate computes z=W*dropout(h_theta(t))+b. The warm-start candidate applies L2 normalisation to h before dropout. Its initial W,b come from fit-trained frozen-feature Logistic Regression. Cross-entropy -log p_y updates both theta and W,b. This differs from frozen extraction, in which theta is never updated.

AdamW, gradient clipping and scheduling

AdamW maintains exponential first and second gradient moments and applies a decoupled weight-decay term. Gradient norm clipping at 1 limits unusually large updates. Linear warm-up increases the learning rate during the first 10% of planned steps; linear decay then reduces it towards zero. The plan uses the epoch cap, even if patience stops training earlier. Validation is evaluated once per completed epoch. The best checkpoint is saved atomically and reloaded for final evaluation.


## Continued

Warm-start scale absorption

If a linear head was trained on StandardScaler output (x-mu)/s, its logits can be reproduced without a separate scaler by W_new=W/s and b_new=b-W_new*mu. The implementation applies this algebra when needed. If no scaler was selected, the original coefficients and intercept are copied directly. The stored initial validation score documents the starting point before any neural updates.


## Appendix C. Module input/output contracts

| Function | Input | Output |
| --- | --- | --- |
| data.load_corpus | Dataset name and quick/full mode | Corpus: text/y by split, labels, length budget and quality counts |
| data.run_eda | Corpus and figure directory | EDA statistics and saved descriptive figure |
| experiment.vectorizer | Representation, tokenizer, stop words and n-grams | Fit-capable word, character or hybrid transformer |
| features.save/load_sparse | Sparse matrices, labels and HDF5 path | Compressed feature file / restored CSR matrices |
| features.encode_bge | Texts, token length, padding and batch size | Frozen normalised float32 arrays by split |
| models.make_classifier | Classifier name, alpha/C, optional scaling | An unfitted NB, LR or Linear SVM pipeline |


## Module contracts continued

| Function | Input | Output |
| --- | --- | --- |
| experiment.baseline_search | Corpus and configurable search options | Validation grid, selected family records, saved features/models |
| finetune.train_candidate | Corpus, encoder, LR, epoch cap and optional head | History, best checkpoint, tokenizer and selection metadata |
| finetune.evaluate_candidate | Corpus and selected checkpoint directory | Restoration check and test probabilities |
| experiment.evaluate | Selected family files and optional neural directory | Test metrics, predictions, intervals, class reports and errors |
| diagnostics.run_diagnostics | Corpus and saved artifact directory | Integrity, convergence, lengths, padding and ablation records |
| verify_submission.verify | Completed output directory | Numerical/source checks and separate readiness declarations |


## Appendix D. Extracted feature inventory

| Saved representation | Columns | MiB |
| --- | --- | --- |
| word_nb.h5 | 9162 | 1.47 |
| word_logreg.h5 | 9162 | 1.47 |
| word_svm.h5 | 1386 | 0.82 |
| word_char_nb.h5 | 21895 | 6.95 |
| word_char_logreg.h5 | 21895 | 6.95 |
| word_char_svm.h5 | 21895 | 6.95 |
| char_nb.h5 | 12733 | 5.51 |
| char_logreg.h5 | 12733 | 5.51 |
| char_svm.h5 | 12733 | 5.51 |
| bge_fit.npy | 384 | 12.43 |
| bge_val.npy | 384 | 2.19 |
| bge_test.npy | 384 | 4.51 |

HDF5 files contain fit, validation and test groups, each with its label array. NumPy vector files store one split per file. labels.json and y_*.npy preserve the label interpretation. manifest.json records the exact SHA-256 and byte size of each feature artifact. Files are attached locally; repository source can reproduce them from the pinned public data and encoder.


## Appendix E. Search: word_nb

| Preprocessing | alpha / C | Val Acc % | Val F1 % | Fit s |
| --- | --- | --- | --- | --- |
| regex; SW=False; word 1-1 | 0.01 | 83.11 | 82.07 | 0.02 |
| regex; SW=False; word 1-1 | 0.03 | 83.71 | 82.80 | 0.02 |
| regex; SW=False; word 1-1 | 0.1 | 84.18 | 82.47 | 0.02 |
| regex; SW=False; word 1-1 | 0.3 | 82.78 | 79.81 | 0.02 |
| regex; SW=False; word 1-1 | 1 | 80.51 | 77.08 | 0.02 |
| regex; SW=False; word 1-1 | 3 | 75.37 | 70.78 | 0.02 |
| regex; SW=False; word 1-2 | 0.01 | 84.38 | 83.51 | 0.04 |
| regex; SW=False; word 1-2 | 0.03 | 84.91 | 84.06 | 0.03 |
| regex; SW=False; word 1-2 | 0.1 | 83.78 | 81.87 | 0.03 |
| regex; SW=False; word 1-2 | 0.3 | 82.51 | 79.89 | 0.04 |
| regex; SW=False; word 1-2 | 1 | 79.31 | 75.72 | 0.04 |
| regex; SW=False; word 1-2 | 3 | 74.10 | 69.56 | 0.04 |
| regex; SW=True; word 1-1 | 0.01 | 78.17 | 77.01 | 0.01 |
| regex; SW=True; word 1-1 | 0.03 | 78.84 | 77.83 | 0.01 |
| regex; SW=True; word 1-1 | 0.1 | 78.77 | 77.73 | 0.01 |
| regex; SW=True; word 1-1 | 0.3 | 77.97 | 75.65 | 0.01 |
| regex; SW=True; word 1-1 | 1 | 76.37 | 72.98 | 0.01 |
| regex; SW=True; word 1-1 | 3 | 72.50 | 67.24 | 0.01 |
| regex; SW=True; word 1-2 | 0.01 | 79.91 | 78.80 | 0.03 |
| regex; SW=True; word 1-2 | 0.03 | 79.77 | 78.99 | 0.02 |
| regex; SW=True; word 1-2 | 0.1 | 79.57 | 78.30 | 0.02 |
| regex; SW=True; word 1-2 | 0.3 | 79.31 | 77.55 | 0.02 |
| regex; SW=True; word 1-2 | 1 | 76.84 | 74.15 | 0.01 |
| regex; SW=True; word 1-2 | 3 | 73.63 | 68.90 | 0.03 |

Rows 1-24 of 48 for this family. Selection maximises validation Accuracy, then macro-F1. Fit times cover the classifier solve on the current representation, excluding feature extraction. Complete unrounded records are in reports/results/validation.csv.


## Appendix E. Search: word_nb

| Preprocessing | alpha / C | Val Acc % | Val F1 % | Fit s |
| --- | --- | --- | --- | --- |
| whitespace; SW=False; word 1-1 | 0.01 | 79.57 | 79.38 | 0.02 |
| whitespace; SW=False; word 1-1 | 0.03 | 81.51 | 81.22 | 0.01 |
| whitespace; SW=False; word 1-1 | 0.1 | 80.57 | 79.15 | 0.02 |
| whitespace; SW=False; word 1-1 | 0.3 | 79.57 | 76.44 | 0.01 |
| whitespace; SW=False; word 1-1 | 1 | 75.70 | 71.90 | 0.01 |
| whitespace; SW=False; word 1-1 | 3 | 69.76 | 64.96 | 0.01 |
| whitespace; SW=False; word 1-2 | 0.01 | 81.51 | 81.04 | 0.05 |
| whitespace; SW=False; word 1-2 | 0.03 | 81.31 | 80.73 | 0.05 |
| whitespace; SW=False; word 1-2 | 0.1 | 80.51 | 79.49 | 0.07 |
| whitespace; SW=False; word 1-2 | 0.3 | 78.97 | 76.68 | 0.04 |
| whitespace; SW=False; word 1-2 | 1 | 74.70 | 71.24 | 0.03 |
| whitespace; SW=False; word 1-2 | 3 | 68.83 | 64.19 | 0.04 |
| whitespace; SW=True; word 1-1 | 0.01 | 75.97 | 75.34 | 0.01 |
| whitespace; SW=True; word 1-1 | 0.03 | 77.04 | 76.31 | 0.01 |
| whitespace; SW=True; word 1-1 | 0.1 | 77.44 | 76.32 | 0.02 |
| whitespace; SW=True; word 1-1 | 0.3 | 76.77 | 74.20 | 0.01 |
| whitespace; SW=True; word 1-1 | 1 | 73.70 | 69.70 | 0.01 |
| whitespace; SW=True; word 1-1 | 3 | 69.69 | 64.61 | 0.01 |
| whitespace; SW=True; word 1-2 | 0.01 | 77.57 | 76.83 | 0.02 |
| whitespace; SW=True; word 1-2 | 0.03 | 77.64 | 76.89 | 0.02 |
| whitespace; SW=True; word 1-2 | 0.1 | 77.24 | 75.82 | 0.03 |
| whitespace; SW=True; word 1-2 | 0.3 | 76.57 | 75.04 | 0.02 |
| whitespace; SW=True; word 1-2 | 1 | 74.50 | 71.33 | 0.02 |
| whitespace; SW=True; word 1-2 | 3 | 69.76 | 65.11 | 0.02 |

Rows 25-48 of 48 for this family. Selection maximises validation Accuracy, then macro-F1. Fit times cover the classifier solve on the current representation, excluding feature extraction. Complete unrounded records are in reports/results/validation.csv.


## Appendix E. Search: word_logreg

| Preprocessing | alpha / C | Val Acc % | Val F1 % | Fit s |
| --- | --- | --- | --- | --- |
| regex; SW=False; word 1-1 | 1 | 85.38 | 84.27 | 1.53 |
| regex; SW=False; word 1-1 | 4 | 87.45 | 86.82 | 2.22 |
| regex; SW=False; word 1-1 | 16 | 87.85 | 87.49 | 2.75 |
| regex; SW=False; word 1-1 | 64 | 87.78 | 87.49 | 3.32 |
| regex; SW=False; word 1-2 | 1 | 85.25 | 84.37 | 6.95 |
| regex; SW=False; word 1-2 | 4 | 87.85 | 87.36 | 10.49 |
| regex; SW=False; word 1-2 | 16 | 88.38 | 88.00 | 9.24 |
| regex; SW=False; word 1-2 | 64 | 88.32 | 87.93 | 12.41 |
| regex; SW=True; word 1-1 | 1 | 81.91 | 80.94 | 1.13 |
| regex; SW=True; word 1-1 | 4 | 84.05 | 83.67 | 1.58 |
| regex; SW=True; word 1-1 | 16 | 83.44 | 83.15 | 2.26 |
| regex; SW=True; word 1-1 | 64 | 82.64 | 82.21 | 2.83 |
| regex; SW=True; word 1-2 | 1 | 81.44 | 80.64 | 3.72 |
| regex; SW=True; word 1-2 | 4 | 83.98 | 83.55 | 5.08 |
| regex; SW=True; word 1-2 | 16 | 84.18 | 83.81 | 6.78 |
| regex; SW=True; word 1-2 | 64 | 83.04 | 82.68 | 7.20 |
| whitespace; SW=False; word 1-1 | 1 | 81.84 | 80.34 | 1.98 |
| whitespace; SW=False; word 1-1 | 4 | 84.51 | 84.12 | 3.28 |
| whitespace; SW=False; word 1-1 | 16 | 85.05 | 84.79 | 3.40 |
| whitespace; SW=False; word 1-1 | 64 | 85.18 | 85.21 | 4.04 |
| whitespace; SW=False; word 1-2 | 1 | 80.11 | 79.16 | 9.30 |
| whitespace; SW=False; word 1-2 | 4 | 83.44 | 82.98 | 11.72 |
| whitespace; SW=False; word 1-2 | 16 | 84.65 | 84.33 | 15.85 |
| whitespace; SW=False; word 1-2 | 64 | 84.65 | 84.40 | 13.26 |

Rows 1-24 of 32 for this family. Selection maximises validation Accuracy, then macro-F1. Fit times cover the classifier solve on the current representation, excluding feature extraction. Complete unrounded records are in reports/results/validation.csv.


## Appendix E. Search: word_logreg

| Preprocessing | alpha / C | Val Acc % | Val F1 % | Fit s |
| --- | --- | --- | --- | --- |
| whitespace; SW=True; word 1-1 | 1 | 78.70 | 77.35 | 1.84 |
| whitespace; SW=True; word 1-1 | 4 | 80.97 | 80.61 | 2.63 |
| whitespace; SW=True; word 1-1 | 16 | 80.97 | 80.88 | 3.31 |
| whitespace; SW=True; word 1-1 | 64 | 79.64 | 79.49 | 3.54 |
| whitespace; SW=True; word 1-2 | 1 | 77.10 | 75.72 | 4.94 |
| whitespace; SW=True; word 1-2 | 4 | 80.91 | 80.68 | 5.99 |
| whitespace; SW=True; word 1-2 | 16 | 81.11 | 81.06 | 8.48 |
| whitespace; SW=True; word 1-2 | 64 | 80.64 | 80.65 | 7.99 |

Rows 25-32 of 32 for this family. Selection maximises validation Accuracy, then macro-F1. Fit times cover the classifier solve on the current representation, excluding feature extraction. Complete unrounded records are in reports/results/validation.csv.


## Appendix E. Search: word_svm

| Preprocessing | alpha / C | Val Acc % | Val F1 % | Fit s |
| --- | --- | --- | --- | --- |
| regex; SW=False; word 1-1 | 0.1 | 84.78 | 83.24 | 0.75 |
| regex; SW=False; word 1-1 | 0.3 | 87.05 | 86.31 | 0.79 |
| regex; SW=False; word 1-1 | 1 | 88.45 | 87.82 | 0.78 |
| regex; SW=False; word 1-1 | 3 | 87.72 | 87.33 | 0.70 |
| regex; SW=False; word 1-2 | 0.1 | 84.78 | 83.75 | 0.56 |
| regex; SW=False; word 1-2 | 0.3 | 87.12 | 86.67 | 0.58 |
| regex; SW=False; word 1-2 | 1 | 87.78 | 87.32 | 0.59 |
| regex; SW=False; word 1-2 | 3 | 88.05 | 87.69 | 1.00 |
| regex; SW=True; word 1-1 | 0.1 | 79.57 | 77.69 | 0.52 |
| regex; SW=True; word 1-1 | 0.3 | 81.24 | 80.30 | 0.49 |
| regex; SW=True; word 1-1 | 1 | 82.04 | 80.87 | 0.54 |
| regex; SW=True; word 1-1 | 3 | 81.64 | 80.99 | 0.51 |
| regex; SW=True; word 1-2 | 0.1 | 79.37 | 78.07 | 0.74 |
| regex; SW=True; word 1-2 | 0.3 | 81.31 | 80.38 | 0.77 |
| regex; SW=True; word 1-2 | 1 | 82.44 | 81.53 | 0.77 |
| regex; SW=True; word 1-2 | 3 | 81.78 | 81.44 | 0.87 |
| whitespace; SW=False; word 1-1 | 0.1 | 81.51 | 80.48 | 0.74 |
| whitespace; SW=False; word 1-1 | 0.3 | 83.98 | 83.19 | 0.66 |
| whitespace; SW=False; word 1-1 | 1 | 84.45 | 84.04 | 0.70 |
| whitespace; SW=False; word 1-1 | 3 | 84.51 | 84.24 | 0.92 |
| whitespace; SW=False; word 1-2 | 0.1 | 80.64 | 79.52 | 0.59 |
| whitespace; SW=False; word 1-2 | 0.3 | 83.11 | 82.50 | 0.59 |
| whitespace; SW=False; word 1-2 | 1 | 84.45 | 84.42 | 0.64 |
| whitespace; SW=False; word 1-2 | 3 | 85.31 | 85.28 | 0.79 |

Rows 1-24 of 32 for this family. Selection maximises validation Accuracy, then macro-F1. Fit times cover the classifier solve on the current representation, excluding feature extraction. Complete unrounded records are in reports/results/validation.csv.


## Appendix E. Search: word_svm

| Preprocessing | alpha / C | Val Acc % | Val F1 % | Fit s |
| --- | --- | --- | --- | --- |
| whitespace; SW=True; word 1-1 | 0.1 | 76.77 | 74.70 | 0.55 |
| whitespace; SW=True; word 1-1 | 0.3 | 79.57 | 78.54 | 0.55 |
| whitespace; SW=True; word 1-1 | 1 | 80.64 | 80.20 | 0.58 |
| whitespace; SW=True; word 1-1 | 3 | 80.04 | 79.49 | 0.60 |
| whitespace; SW=True; word 1-2 | 0.1 | 76.44 | 74.74 | 0.79 |
| whitespace; SW=True; word 1-2 | 0.3 | 79.17 | 78.30 | 0.78 |
| whitespace; SW=True; word 1-2 | 1 | 80.37 | 80.19 | 0.82 |
| whitespace; SW=True; word 1-2 | 3 | 79.77 | 79.51 | 0.86 |

Rows 25-32 of 32 for this family. Selection maximises validation Accuracy, then macro-F1. Fit times cover the classifier solve on the current representation, excluding feature extraction. Complete unrounded records are in reports/results/validation.csv.


## Appendix E. Search: word_char_nb

| Preprocessing | alpha / C | Val Acc % | Val F1 % | Fit s |
| --- | --- | --- | --- | --- |
| regex; SW=False; word 1-1 | 0.01 | 85.58 | 85.04 | 0.10 |
| regex; SW=False; word 1-1 | 0.03 | 85.65 | 85.03 | 0.12 |
| regex; SW=False; word 1-1 | 0.1 | 85.31 | 84.32 | 0.11 |
| regex; SW=False; word 1-1 | 0.3 | 84.05 | 82.06 | 0.13 |
| regex; SW=False; word 1-1 | 1 | 81.24 | 78.58 | 0.12 |
| regex; SW=False; word 1-1 | 3 | 76.90 | 72.60 | 0.09 |
| regex; SW=False; word 1-2 | 0.01 | 86.11 | 85.92 | 0.22 |
| regex; SW=False; word 1-2 | 0.03 | 86.38 | 85.82 | 0.22 |
| regex; SW=False; word 1-2 | 0.1 | 86.11 | 85.39 | 0.21 |
| regex; SW=False; word 1-2 | 0.3 | 84.71 | 82.76 | 0.14 |
| regex; SW=False; word 1-2 | 1 | 82.04 | 79.42 | 0.16 |
| regex; SW=False; word 1-2 | 3 | 77.50 | 73.46 | 0.12 |
| regex; SW=True; word 1-1 | 0.01 | 84.98 | 84.35 | 0.10 |
| regex; SW=True; word 1-1 | 0.03 | 85.38 | 84.48 | 0.09 |
| regex; SW=True; word 1-1 | 0.1 | 85.18 | 84.17 | 0.08 |
| regex; SW=True; word 1-1 | 0.3 | 83.71 | 82.12 | 0.09 |
| regex; SW=True; word 1-1 | 1 | 81.58 | 78.92 | 0.08 |
| regex; SW=True; word 1-1 | 3 | 77.17 | 73.60 | 0.08 |
| regex; SW=True; word 1-2 | 0.01 | 85.91 | 85.48 | 0.17 |
| regex; SW=True; word 1-2 | 0.03 | 86.18 | 85.57 | 0.16 |
| regex; SW=True; word 1-2 | 0.1 | 85.98 | 85.22 | 0.17 |
| regex; SW=True; word 1-2 | 0.3 | 84.51 | 82.97 | 0.10 |
| regex; SW=True; word 1-2 | 1 | 81.64 | 78.80 | 0.09 |
| regex; SW=True; word 1-2 | 3 | 78.10 | 74.55 | 0.10 |

Rows 1-24 of 48 for this family. Selection maximises validation Accuracy, then macro-F1. Fit times cover the classifier solve on the current representation, excluding feature extraction. Complete unrounded records are in reports/results/validation.csv.


## Appendix E. Search: word_char_nb

| Preprocessing | alpha / C | Val Acc % | Val F1 % | Fit s |
| --- | --- | --- | --- | --- |
| whitespace; SW=False; word 1-1 | 0.01 | 84.85 | 84.38 | 0.12 |
| whitespace; SW=False; word 1-1 | 0.03 | 85.31 | 84.96 | 0.11 |
| whitespace; SW=False; word 1-1 | 0.1 | 84.91 | 84.10 | 0.13 |
| whitespace; SW=False; word 1-1 | 0.3 | 84.11 | 82.24 | 0.11 |
| whitespace; SW=False; word 1-1 | 1 | 80.31 | 77.25 | 0.14 |
| whitespace; SW=False; word 1-1 | 3 | 76.10 | 72.00 | 0.10 |
| whitespace; SW=False; word 1-2 | 0.01 | 86.05 | 86.02 | 0.14 |
| whitespace; SW=False; word 1-2 | 0.03 | 86.18 | 85.85 | 0.17 |
| whitespace; SW=False; word 1-2 | 0.1 | 85.98 | 85.27 | 0.19 |
| whitespace; SW=False; word 1-2 | 0.3 | 84.38 | 82.75 | 0.17 |
| whitespace; SW=False; word 1-2 | 1 | 81.78 | 79.26 | 0.18 |
| whitespace; SW=False; word 1-2 | 3 | 77.30 | 72.94 | 0.20 |
| whitespace; SW=True; word 1-1 | 0.01 | 84.45 | 83.98 | 0.10 |
| whitespace; SW=True; word 1-1 | 0.03 | 84.65 | 84.05 | 0.09 |
| whitespace; SW=True; word 1-1 | 0.1 | 84.71 | 83.88 | 0.09 |
| whitespace; SW=True; word 1-1 | 0.3 | 82.98 | 81.39 | 0.10 |
| whitespace; SW=True; word 1-1 | 1 | 80.57 | 77.92 | 0.11 |
| whitespace; SW=True; word 1-1 | 3 | 75.70 | 71.69 | 0.09 |
| whitespace; SW=True; word 1-2 | 0.01 | 85.65 | 85.41 | 0.11 |
| whitespace; SW=True; word 1-2 | 0.03 | 85.85 | 85.57 | 0.12 |
| whitespace; SW=True; word 1-2 | 0.1 | 85.18 | 84.28 | 0.11 |
| whitespace; SW=True; word 1-2 | 0.3 | 83.71 | 82.23 | 0.13 |
| whitespace; SW=True; word 1-2 | 1 | 80.97 | 78.28 | 0.10 |
| whitespace; SW=True; word 1-2 | 3 | 76.50 | 72.38 | 0.09 |

Rows 25-48 of 48 for this family. Selection maximises validation Accuracy, then macro-F1. Fit times cover the classifier solve on the current representation, excluding feature extraction. Complete unrounded records are in reports/results/validation.csv.


## Appendix E. Search: word_char_logreg

| Preprocessing | alpha / C | Val Acc % | Val F1 % | Fit s |
| --- | --- | --- | --- | --- |
| regex; SW=False; word 1-1 | 1 | 87.38 | 86.86 | 10.19 |
| regex; SW=False; word 1-1 | 4 | 88.58 | 88.23 | 13.68 |
| regex; SW=False; word 1-1 | 16 | 88.58 | 88.39 | 16.39 |
| regex; SW=False; word 1-1 | 64 | 88.25 | 88.13 | 16.51 |
| regex; SW=False; word 1-2 | 1 | 87.38 | 86.81 | 16.89 |
| regex; SW=False; word 1-2 | 4 | 88.72 | 88.51 | 19.56 |
| regex; SW=False; word 1-2 | 16 | 89.05 | 88.76 | 18.50 |
| regex; SW=False; word 1-2 | 64 | 89.19 | 88.77 | 21.54 |
| regex; SW=True; word 1-1 | 1 | 86.98 | 86.42 | 10.42 |
| regex; SW=True; word 1-1 | 4 | 88.18 | 87.76 | 18.66 |
| regex; SW=True; word 1-1 | 16 | 87.85 | 87.38 | 16.94 |
| regex; SW=True; word 1-1 | 64 | 87.98 | 87.63 | 16.89 |
| regex; SW=True; word 1-2 | 1 | 86.78 | 86.15 | 15.76 |
| regex; SW=True; word 1-2 | 4 | 88.25 | 87.79 | 19.29 |
| regex; SW=True; word 1-2 | 16 | 88.32 | 87.94 | 19.31 |
| regex; SW=True; word 1-2 | 64 | 88.32 | 88.15 | 19.65 |
| whitespace; SW=False; word 1-1 | 1 | 86.32 | 85.69 | 12.13 |
| whitespace; SW=False; word 1-1 | 4 | 87.72 | 87.51 | 16.89 |
| whitespace; SW=False; word 1-1 | 16 | 88.12 | 87.86 | 17.86 |
| whitespace; SW=False; word 1-1 | 64 | 88.32 | 88.25 | 17.35 |
| whitespace; SW=False; word 1-2 | 1 | 86.98 | 86.40 | 16.65 |
| whitespace; SW=False; word 1-2 | 4 | 88.45 | 88.35 | 24.35 |
| whitespace; SW=False; word 1-2 | 16 | 89.05 | 89.01 | 25.54 |
| whitespace; SW=False; word 1-2 | 64 | 88.92 | 88.98 | 22.15 |

Rows 1-24 of 32 for this family. Selection maximises validation Accuracy, then macro-F1. Fit times cover the classifier solve on the current representation, excluding feature extraction. Complete unrounded records are in reports/results/validation.csv.


## Appendix E. Search: word_char_logreg

| Preprocessing | alpha / C | Val Acc % | Val F1 % | Fit s |
| --- | --- | --- | --- | --- |
| whitespace; SW=True; word 1-1 | 1 | 85.85 | 85.30 | 10.51 |
| whitespace; SW=True; word 1-1 | 4 | 87.18 | 86.72 | 18.09 |
| whitespace; SW=True; word 1-1 | 16 | 87.72 | 87.44 | 17.62 |
| whitespace; SW=True; word 1-1 | 64 | 87.98 | 87.87 | 16.65 |
| whitespace; SW=True; word 1-2 | 1 | 86.58 | 86.00 | 15.03 |
| whitespace; SW=True; word 1-2 | 4 | 87.65 | 87.34 | 18.91 |
| whitespace; SW=True; word 1-2 | 16 | 88.52 | 88.40 | 19.00 |
| whitespace; SW=True; word 1-2 | 64 | 88.58 | 88.55 | 18.10 |

Rows 25-32 of 32 for this family. Selection maximises validation Accuracy, then macro-F1. Fit times cover the classifier solve on the current representation, excluding feature extraction. Complete unrounded records are in reports/results/validation.csv.


## Appendix E. Search: word_char_svm

| Preprocessing | alpha / C | Val Acc % | Val F1 % | Fit s |
| --- | --- | --- | --- | --- |
| regex; SW=False; word 1-1 | 0.1 | 87.12 | 85.91 | 2.66 |
| regex; SW=False; word 1-1 | 0.3 | 88.58 | 88.22 | 2.72 |
| regex; SW=False; word 1-1 | 1 | 88.52 | 88.22 | 2.76 |
| regex; SW=False; word 1-1 | 3 | 87.92 | 87.49 | 3.61 |
| regex; SW=False; word 1-2 | 0.1 | 87.58 | 86.50 | 2.77 |
| regex; SW=False; word 1-2 | 0.3 | 88.85 | 88.36 | 2.92 |
| regex; SW=False; word 1-2 | 1 | 89.59 | 89.24 | 3.16 |
| regex; SW=False; word 1-2 | 3 | 89.99 | 89.85 | 3.79 |
| regex; SW=True; word 1-1 | 0.1 | 86.05 | 84.76 | 2.43 |
| regex; SW=True; word 1-1 | 0.3 | 87.65 | 87.04 | 2.61 |
| regex; SW=True; word 1-1 | 1 | 87.98 | 87.64 | 2.60 |
| regex; SW=True; word 1-1 | 3 | 87.12 | 86.85 | 3.45 |
| regex; SW=True; word 1-2 | 0.1 | 86.25 | 84.71 | 2.63 |
| regex; SW=True; word 1-2 | 0.3 | 87.98 | 87.25 | 2.69 |
| regex; SW=True; word 1-2 | 1 | 88.38 | 88.07 | 2.95 |
| regex; SW=True; word 1-2 | 3 | 87.58 | 87.19 | 3.67 |
| whitespace; SW=False; word 1-1 | 0.1 | 86.25 | 85.16 | 2.64 |
| whitespace; SW=False; word 1-1 | 0.3 | 88.18 | 87.90 | 2.73 |
| whitespace; SW=False; word 1-1 | 1 | 87.78 | 87.46 | 2.75 |
| whitespace; SW=False; word 1-1 | 3 | 87.25 | 86.99 | 4.40 |
| whitespace; SW=False; word 1-2 | 0.1 | 86.72 | 85.69 | 2.89 |
| whitespace; SW=False; word 1-2 | 0.3 | 88.05 | 87.77 | 2.93 |
| whitespace; SW=False; word 1-2 | 1 | 88.99 | 88.87 | 3.13 |
| whitespace; SW=False; word 1-2 | 3 | 89.19 | 89.19 | 4.04 |

Rows 1-24 of 32 for this family. Selection maximises validation Accuracy, then macro-F1. Fit times cover the classifier solve on the current representation, excluding feature extraction. Complete unrounded records are in reports/results/validation.csv.


## Appendix E. Search: word_char_svm

| Preprocessing | alpha / C | Val Acc % | Val F1 % | Fit s |
| --- | --- | --- | --- | --- |
| whitespace; SW=True; word 1-1 | 0.1 | 85.25 | 83.95 | 2.55 |
| whitespace; SW=True; word 1-1 | 0.3 | 86.65 | 85.95 | 2.58 |
| whitespace; SW=True; word 1-1 | 1 | 87.12 | 86.86 | 2.82 |
| whitespace; SW=True; word 1-1 | 3 | 86.18 | 85.97 | 3.70 |
| whitespace; SW=True; word 1-2 | 0.1 | 86.05 | 84.94 | 2.59 |
| whitespace; SW=True; word 1-2 | 0.3 | 87.72 | 87.17 | 3.21 |
| whitespace; SW=True; word 1-2 | 1 | 88.65 | 88.29 | 2.79 |
| whitespace; SW=True; word 1-2 | 3 | 87.58 | 87.48 | 3.61 |

Rows 25-32 of 32 for this family. Selection maximises validation Accuracy, then macro-F1. Fit times cover the classifier solve on the current representation, excluding feature extraction. Complete unrounded records are in reports/results/validation.csv.


## Appendix E. Search: char_nb

| Preprocessing | alpha / C | Val Acc % | Val F1 % | Fit s |
| --- | --- | --- | --- | --- |
| char 3-5 | 0.01 | 84.71 | 84.07 | 0.10 |
| char 3-5 | 0.03 | 85.31 | 84.77 | 0.13 |
| char 3-5 | 0.1 | 83.71 | 82.74 | 0.10 |
| char 3-5 | 0.3 | 82.44 | 80.36 | 0.11 |
| char 3-5 | 1 | 78.77 | 75.91 | 0.09 |
| char 3-5 | 3 | 73.83 | 69.78 | 0.11 |
| char 3-6 | 0.01 | 84.11 | 83.48 | 0.11 |
| char 3-6 | 0.03 | 84.11 | 83.45 | 0.11 |
| char 3-6 | 0.1 | 83.04 | 82.04 | 0.09 |
| char 3-6 | 0.3 | 81.04 | 78.72 | 0.11 |
| char 3-6 | 1 | 78.04 | 75.11 | 0.13 |
| char 3-6 | 3 | 73.23 | 69.21 | 0.10 |

Rows 1-12 of 12 for this family. Selection maximises validation Accuracy, then macro-F1. Fit times cover the classifier solve on the current representation, excluding feature extraction. Complete unrounded records are in reports/results/validation.csv.


## Appendix E. Search: char_logreg

| Preprocessing | alpha / C | Val Acc % | Val F1 % | Fit s |
| --- | --- | --- | --- | --- |
| char 3-5 | 1 | 85.65 | 85.01 | 11.03 |
| char 3-5 | 4 | 87.52 | 87.19 | 15.12 |
| char 3-5 | 16 | 88.25 | 88.00 | 22.66 |
| char 3-5 | 64 | 88.72 | 88.46 | 20.91 |
| char 3-6 | 1 | 85.11 | 84.51 | 14.99 |
| char 3-6 | 4 | 87.18 | 86.85 | 18.73 |
| char 3-6 | 16 | 88.18 | 87.80 | 23.81 |
| char 3-6 | 64 | 88.25 | 88.08 | 28.72 |

Rows 1-8 of 8 for this family. Selection maximises validation Accuracy, then macro-F1. Fit times cover the classifier solve on the current representation, excluding feature extraction. Complete unrounded records are in reports/results/validation.csv.


## Appendix E. Search: char_svm

| Preprocessing | alpha / C | Val Acc % | Val F1 % | Fit s |
| --- | --- | --- | --- | --- |
| char 3-5 | 0.1 | 85.18 | 83.72 | 2.08 |
| char 3-5 | 0.3 | 87.85 | 87.08 | 2.51 |
| char 3-5 | 1 | 88.18 | 87.79 | 2.70 |
| char 3-5 | 3 | 87.92 | 87.59 | 3.45 |
| char 3-6 | 0.1 | 84.31 | 82.79 | 3.43 |
| char 3-6 | 0.3 | 87.18 | 86.45 | 3.39 |
| char 3-6 | 1 | 87.25 | 86.89 | 3.00 |
| char 3-6 | 3 | 87.32 | 86.98 | 3.77 |

Rows 1-8 of 8 for this family. Selection maximises validation Accuracy, then macro-F1. Fit times cover the classifier solve on the current representation, excluding feature extraction. Complete unrounded records are in reports/results/validation.csv.


## Appendix E. Search: bge_logreg

| Preprocessing | alpha / C | Val Acc % | Val F1 % | Fit s |
| --- | --- | --- | --- | --- |
| unscaled | 0.003 | 6.68 | 1.98 | 0.76 |
| unscaled | 0.03 | 58.21 | 48.07 | 0.55 |
| unscaled | 0.3 | 84.85 | 81.57 | 1.66 |
| unscaled | 3 | 91.26 | 91.12 | 3.16 |
| unscaled | 30 | 91.79 | 91.71 | 4.74 |
| scaled | 0.0003 | 85.05 | 82.45 | 1.68 |
| scaled | 0.003 | 91.12 | 91.09 | 2.65 |
| scaled | 0.03 | 91.59 | 91.57 | 3.74 |
| scaled | 0.3 | 91.52 | 91.63 | 2.89 |

Rows 1-9 of 9 for this family. Selection maximises validation Accuracy, then macro-F1. Fit times cover the classifier solve on the current representation, excluding feature extraction. Complete unrounded records are in reports/results/validation.csv.


## Appendix E. Search: bge_svm

| Preprocessing | alpha / C | Val Acc % | Val F1 % | Fit s |
| --- | --- | --- | --- | --- |
| unscaled | 0.003 | 79.64 | 74.45 | 23.38 |
| unscaled | 0.03 | 86.25 | 84.75 | 20.18 |
| unscaled | 0.3 | 90.72 | 90.64 | 18.96 |
| unscaled | 3 | 92.06 | 91.87 | 20.09 |
| unscaled | 30 | 91.12 | 91.23 | 25.01 |
| scaled | 0.0003 | 85.51 | 84.08 | 106.32 |
| scaled | 0.003 | 89.25 | 88.82 | 84.14 |
| scaled | 0.03 | 90.45 | 90.45 | 58.56 |

Rows 1-8 of 8 for this family. Selection maximises validation Accuracy, then macro-F1. Fit times cover the classifier solve on the current representation, excluding feature extraction. Complete unrounded records are in reports/results/validation.csv.


## Appendix F. Neural epoch history

Candidate: models/full/bge-small-en-v1.5_lr2e-05. Initial head: random head. Encoder learning rate: 2e-05. Epoch cap: 10; batch size: 32. Selected epoch: 8.

| Epoch | Fit loss | Val Acc % | Val F1 % | Elapsed min |
| --- | --- | --- | --- | --- |
| 1 | 3.99086 | 61.21 | 56.91 | 13.81 |
| 2 | 2.23730 | 81.24 | 78.36 | 28.63 |
| 3 | 1.21948 | 85.51 | 83.60 | 42.30 |
| 4 | 0.76431 | 88.32 | 87.09 | 55.87 |
| 5 | 0.52929 | 89.45 | 89.14 | 69.18 |
| 6 | 0.39996 | 89.65 | 89.60 | 82.01 |
| 7 | 0.32377 | 89.99 | 89.97 | 94.90 |
| 8 | 0.27337 | 90.39 | 90.43 | 107.86 |
| 9 | 0.24359 | 90.05 | 90.06 | 120.35 |

Elapsed time is cumulative within this training/validation loop. The selected checkpoint can precede the final epoch. Its restored validation probabilities are independently compared with the probabilities saved at selection time before scoring test.


## Appendix F. Neural epoch history

Candidate: models/full/bge-small-warm_lr1e-05. Initial head: fit-trained Logistic Regression. Encoder learning rate: 1e-05. Epoch cap: 5; batch size: 32. Selected epoch: 4.

| Epoch | Fit loss | Val Acc % | Val F1 % | Elapsed min |
| --- | --- | --- | --- | --- |
| 1 | 0.18397 | 91.66 | 91.60 | 17.23 |
| 2 | 0.12864 | 92.32 | 92.25 | 33.24 |
| 3 | 0.10362 | 92.39 | 92.26 | 50.28 |
| 4 | 0.09208 | 92.59 | 92.40 | 65.88 |
| 5 | 0.08103 | 92.32 | 92.15 | 82.36 |

Elapsed time is cumulative within this training/validation loop. The selected checkpoint can precede the final epoch. Its restored validation probabilities are independently compared with the probabilities saved at selection time before scoring test.


## Appendix G. Probabilities and calibration

| Probability model | Brier | ECE (15 bins) |
| --- | --- | --- |
| word_nb | 0.20971 | 0.04364 |
| word_logreg | 0.19143 | 0.13249 |
| word_char_nb | 0.17481 | 0.06326 |
| word_char_logreg | 0.13432 | 0.02754 |
| char_nb | 0.19996 | 0.05760 |
| char_logreg | 0.15177 | 0.02950 |
| bge_logreg | 0.11124 | 0.05751 |
| finetuned_bge | 0.09686 | 0.01737 |

The multiclass Brier score is the mean over test queries of the sum over classes of (predicted probability minus one-hot target) squared. ECE groups the maximum class probability into 15 equal-width bins; it averages the absolute difference between bin accuracy and bin mean confidence, weighted by bin frequency. Lower values indicate better probability agreement under these definitions. Neither metric is used for model selection here.

Only NB, Logistic Regression and the neural softmax produce probabilities. Linear SVM rows are omitted because decision scores are not calibrated probabilities. No test-fitted calibration transform is applied. These observations are conditional on this benchmark distribution and do not establish calibration on new traffic.

![Figure](figures/reliability.png)

Each point is a nonempty confidence bin; its size reflects the number of queries in that bin. Sparse bins can have unstable empirical accuracies. The neural model shown is the validation-selected neural candidate, regardless of the overall deployment-family choice.


## Continued


## Appendix H. All intent-level test results

| Intent | P % | R % | F1 % | N |
| --- | --- | --- | --- | --- |
| activate_my_card | 100.00 | 97.50 | 98.73 | 40 |
| age_limit | 100.00 | 100.00 | 100.00 | 40 |
| apple_pay_or_google_pay | 100.00 | 100.00 | 100.00 | 40 |
| atm_support | 97.50 | 100.00 | 98.73 | 39 |
| automatic_top_up | 97.50 | 97.50 | 97.50 | 40 |
| balance_not_updated_after_bank_transfer | 81.08 | 75.00 | 77.92 | 40 |
| balance_not_updated_after_cheque_or_cash_deposit | 100.00 | 87.50 | 93.33 | 40 |
| beneficiary_not_allowed | 92.11 | 87.50 | 89.74 | 40 |
| cancel_transfer | 100.00 | 97.50 | 98.73 | 40 |
| card_about_to_expire | 100.00 | 95.00 | 97.44 | 40 |
| card_acceptance | 97.44 | 95.00 | 96.20 | 40 |
| card_arrival | 87.50 | 87.50 | 87.50 | 40 |
| card_delivery_estimate | 90.00 | 90.00 | 90.00 | 40 |
| card_linking | 100.00 | 97.50 | 98.73 | 40 |
| card_not_working | 90.70 | 97.50 | 93.98 | 40 |
| card_payment_fee_charged | 87.80 | 90.00 | 88.89 | 40 |
| card_payment_not_recognised | 88.37 | 95.00 | 91.57 | 40 |
| card_payment_wrong_exchange_rate | 97.30 | 90.00 | 93.51 | 40 |
| card_swallowed | 100.00 | 92.50 | 96.10 | 40 |
| cash_withdrawal_charge | 97.44 | 95.00 | 96.20 | 40 |
| cash_withdrawal_not_recognised | 86.67 | 97.50 | 91.76 | 40 |
| change_pin | 97.56 | 100.00 | 98.77 | 40 |
| compromised_card | 92.31 | 90.00 | 91.14 | 40 |
| contactless_not_working | 100.00 | 92.50 | 96.10 | 40 |
| country_support | 88.89 | 100.00 | 94.12 | 40 |
| declined_card_payment | 90.24 | 92.50 | 91.36 | 40 |

Validation-selected deployment family: finetuned_bge. N is the actual number of test examples with the given true label. These rows follow label-ID order; complete reports for the other fitted families are supplied as separate CSV files.


## Appendix H. All intent-level test results

| Intent | P % | R % | F1 % | N |
| --- | --- | --- | --- | --- |
| declined_cash_withdrawal | 83.33 | 100.00 | 90.91 | 40 |
| declined_transfer | 96.97 | 80.00 | 87.67 | 40 |
| direct_debit_payment_not_recognised | 97.06 | 82.50 | 89.19 | 40 |
| disposable_card_limits | 92.31 | 90.00 | 91.14 | 40 |
| edit_personal_details | 100.00 | 100.00 | 100.00 | 40 |
| exchange_charge | 97.37 | 92.50 | 94.87 | 40 |
| exchange_rate | 90.91 | 100.00 | 95.24 | 40 |
| exchange_via_app | 87.80 | 92.31 | 90.00 | 39 |
| extra_charge_on_statement | 94.87 | 92.50 | 93.67 | 40 |
| failed_transfer | 85.71 | 90.00 | 87.80 | 40 |
| fiat_currency_support | 94.29 | 82.50 | 88.00 | 40 |
| get_disposable_virtual_card | 94.87 | 92.50 | 93.67 | 40 |
| get_physical_card | 97.50 | 97.50 | 97.50 | 40 |
| getting_spare_card | 93.02 | 100.00 | 96.39 | 40 |
| getting_virtual_card | 90.70 | 97.50 | 93.98 | 40 |
| lost_or_stolen_card | 86.67 | 97.50 | 91.76 | 40 |
| lost_or_stolen_phone | 97.50 | 97.50 | 97.50 | 40 |
| order_physical_card | 88.10 | 92.50 | 90.24 | 40 |
| passcode_forgotten | 100.00 | 100.00 | 100.00 | 40 |
| pending_card_payment | 92.68 | 95.00 | 93.83 | 40 |
| pending_cash_withdrawal | 100.00 | 95.00 | 97.44 | 40 |
| pending_top_up | 97.44 | 95.00 | 96.20 | 40 |
| pending_transfer | 87.88 | 74.36 | 80.56 | 39 |
| pin_blocked | 94.74 | 90.00 | 92.31 | 40 |
| receiving_money | 100.00 | 95.00 | 97.44 | 40 |
| Refund_not_showing_up | 100.00 | 100.00 | 100.00 | 40 |

Validation-selected deployment family: finetuned_bge. N is the actual number of test examples with the given true label. These rows follow label-ID order; complete reports for the other fitted families are supplied as separate CSV files.


## Appendix H. All intent-level test results

| Intent | P % | R % | F1 % | N |
| --- | --- | --- | --- | --- |
| request_refund | 100.00 | 95.00 | 97.44 | 40 |
| reverted_card_payment? | 86.05 | 92.50 | 89.16 | 40 |
| supported_cards_and_currencies | 86.67 | 97.50 | 91.76 | 40 |
| terminate_account | 95.24 | 100.00 | 97.56 | 40 |
| top_up_by_bank_transfer_charge | 97.30 | 90.00 | 93.51 | 40 |
| top_up_by_card_charge | 97.56 | 100.00 | 98.77 | 40 |
| top_up_by_cash_or_cheque | 95.00 | 95.00 | 95.00 | 40 |
| top_up_failed | 90.70 | 97.50 | 93.98 | 40 |
| top_up_limits | 100.00 | 100.00 | 100.00 | 40 |
| top_up_reverted | 97.14 | 85.00 | 90.67 | 40 |
| topping_up_by_card | 87.80 | 90.00 | 88.89 | 40 |
| transaction_charged_twice | 90.91 | 100.00 | 95.24 | 40 |
| transfer_fee_charged | 88.37 | 95.00 | 91.57 | 40 |
| transfer_into_account | 92.68 | 95.00 | 93.83 | 40 |
| transfer_not_received_by_recipient | 83.33 | 89.74 | 86.42 | 39 |
| transfer_timing | 80.85 | 95.00 | 87.36 | 40 |
| unable_to_verify_identity | 100.00 | 87.50 | 93.33 | 40 |
| verify_my_identity | 88.37 | 95.00 | 91.57 | 40 |
| verify_source_of_funds | 100.00 | 100.00 | 100.00 | 40 |
| verify_top_up | 100.00 | 100.00 | 100.00 | 40 |
| virtual_card_not_working | 100.00 | 90.00 | 94.74 | 40 |
| visa_or_mastercard | 100.00 | 90.00 | 94.74 | 40 |
| why_verify_identity | 90.70 | 97.50 | 93.98 | 40 |
| wrong_amount_of_cash_received | 97.30 | 90.00 | 93.51 | 40 |
| wrong_exchange_rate_for_cash_withdrawal | 92.50 | 92.50 | 92.50 | 40 |

Validation-selected deployment family: finetuned_bge. N is the actual number of test examples with the given true label. These rows follow label-ID order; complete reports for the other fitted families are supplied as separate CSV files.
