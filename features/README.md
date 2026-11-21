# Feature artifacts

`main.py --stage search` produces selected sparse TF-IDF matrices as `.h5` files and frozen BGE vectors as `.npy` arrays. HDF5 groups `fit`, `val`, `test` contain CSR arrays, shape and labels. NumPy files contain float32 vectors with 384 columns. `y_*.npy` stores labels in the matching row order.

`splits.csv` records cleaned texts, label IDs, split membership and text SHA-256. `labels.json` maps integer IDs to names. `manifest.json` records file sizes and hashes. Files are read back before final classical-model fitting. Include the actual artifacts with the final submission.
