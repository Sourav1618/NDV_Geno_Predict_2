"""Convert ndv_final_model.joblib (TF-IDF 6-mers + LinearSVC) into model.json for the browser.

Usage:  python export_model.py [path/to/ndv_final_model.joblib]
Run it again whenever you retrain the model, then commit the new model.json.
"""
import json
import sys

import joblib
import numpy as np

K = 6


def kmers(seq):  # the .joblib file refers to this function from the notebook's __main__
    return [seq[i:i + K] for i in range(len(seq) - K + 1)]


sys.modules["__main__"].kmers = kmers

path = sys.argv[1] if len(sys.argv) > 1 else "source/ndv_final_model.joblib"
bundle = joblib.load(path)
final, classes = bundle["final"], list(bundle["classes"])
vec, model = final["vec"], final["model"]

assert type(model).__name__ == "LinearSVC", f"Expected LinearSVC, got {type(model).__name__}"
assert vec.norm == "l2" and vec.use_idf and vec.sublinear_tf and vec.smooth_idf, "Unexpected vectorizer settings"
assert len(final["present"]) == len(classes), "Some classes were unseen in training; export needs a remap"
assert bundle.get("K", K) == K

vocab = [None] * len(vec.vocabulary_)
for kmer, i in vec.vocabulary_.items():
    vocab[i] = kmer

out = {
    "name": bundle.get("name", "Linear SVM"),
    "k": K,
    "classes": classes,
    "vocab": vocab,
    "idf": [round(float(x), 6) for x in vec.idf_],
    "intercept": [round(float(x), 6) for x in model.intercept_],
    "coef": [[round(float(x), 5) for x in row] for row in model.coef_],
}
with open("model.json", "w") as f:
    json.dump(out, f, separators=(",", ":"))
print(f"model.json written: {len(classes)} genotypes, {len(vocab)} k-mers")
