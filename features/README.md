# Feature artifacts

`python -m modules search` produces selected sparse TF-IDF matrices as `.h5` files and frozen BGE vectors as `.npy` arrays. One HDF5 file is stored per distinct TF-IDF configuration (named `tfidf_<representation>_<settings>.h5`); families selected with the same features share it. HDF5 groups `fit`, `val`, `test` contain CSR arrays, shape and labels. NumPy files contain float32 vectors with 384 columns. `y_*.npy` stores labels in the matching row order.

`splits.csv` records cleaned texts, label IDs, split membership and text SHA-256. `labels.json` maps integer IDs to names. Files are read back before final classical-model fitting. Include the actual artifacts with the final submission.
