"""
Train a ONE-VS-ONE (OvO) classifier on MNIST and export it for the browser.

OvO = a round-robin tournament between the 10 digits:
  * For every PAIR of digits (i, j) with i < j we train a small binary
    logistic regression that only answers "i or j?". It is trained only on
    the images of digit i and digit j. 10 digits -> 10*9/2 = 45 pairs.
  * To predict, all 45 "referees" look at the image and each gives 1 vote
    to its winner. The digit with the most votes wins (max 9 votes, because
    every digit plays 9 matches).

Outputs (written next to this script):
    web/model.json   -> 45 binary models (weights w: 784, bias b each)
    samples.json     -> 10 test images + Python's votes, to check the JS code

Run:
    python train_export.py
"""

import json
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.multiclass import OneVsOneClassifier

# scikit-learn >= 1.10 warns that C is renamed to alpha = 1/C. Harmless.
warnings.filterwarnings("ignore", category=FutureWarning)

try:
    HERE = Path(__file__).resolve().parent
except NameError:  # inside a notebook cell
    HERE = Path.cwd()
WEB = HERE / "web"
WEB.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load MNIST (same as the softmax app): pixels / 255, first 60k = train.
# ---------------------------------------------------------------------------
print("Loading MNIST ...")
X, y = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto", return_X_y=True)
X = X.astype(np.float64) / 255.0
y = y.astype(int)
X_train, X_test = X[:60000], X[60000:]
y_train, y_test = y[:60000], y[60000:]

# ---------------------------------------------------------------------------
# 2. Train 45 binary logistic regressions, one per pair of digits.
#    For the pair (i, j), sklearn labels digit i as 0 and digit j as 1, so
#        score = x . w + b  >  0   means  "j wins",   < 0  means  "i wins".
# ---------------------------------------------------------------------------
clf = OneVsOneClassifier(LogisticRegression(C=0.1, max_iter=200, solver="lbfgs"))
t0 = time.time()
print("Training 45 pairwise models ...")
clf.fit(X_train, y_train)
print(f"Trained in {time.time() - t0:.1f} s")
assert list(clf.classes_) == list(range(10))

pairs = [(i, j) for i in range(10) for j in range(i + 1, 10)]  # sklearn's order
assert len(clf.estimators_) == len(pairs) == 45

# ---------------------------------------------------------------------------
# 3. Export: for each pair, its 784 weights and 1 bias, rounded to 5 decimals.
#    45 * (784 + 1) = 35,325 numbers (softmax had 7,850).
# ---------------------------------------------------------------------------
W = np.round(np.array([e.coef_[0] for e in clf.estimators_]), 5)   # (45, 784)
b = np.round(np.array([e.intercept_[0] for e in clf.estimators_]), 5)  # (45,)


def ovo_decision(Xs):
    """
    The same voting rule as sklearn's OneVsOneClassifier.decision_function,
    written out with numpy (and with the ROUNDED weights the browser uses):
      votes[d]      = number of matches digit d won (0..9)
      conf_sum[d]   = sum of its match scores (how clearly it won/lost)
      decision[d]   = votes[d] + conf_sum[d] / (3 * (|conf_sum[d]| + 1))
    The second term is always between -1/3 and +1/3, so it never changes the
    vote ranking; it only breaks TIES (two digits with the same votes).
    """
    Xs = np.atleast_2d(Xs)
    scores = Xs @ W.T + b                          # (n, 45): one score per match
    votes = np.zeros((len(Xs), 10))
    conf_sum = np.zeros((len(Xs), 10))
    for k, (i, j) in enumerate(pairs):
        j_wins = scores[:, k] > 0
        votes[~j_wins, i] += 1
        votes[j_wins, j] += 1
        conf_sum[:, i] -= scores[:, k]
        conf_sum[:, j] += scores[:, k]
    return votes, votes + conf_sum / (3 * (np.abs(conf_sum) + 1))


# ---------------------------------------------------------------------------
# 4. Evaluate: sklearn's model, and our re-implementation with rounded weights.
# ---------------------------------------------------------------------------
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
_, dec = ovo_decision(X_test)
y_pred_export = dec.argmax(axis=1)
acc_export = accuracy_score(y_test, y_pred_export)
print(f"\nTest accuracy (sklearn):          {acc:.4f}")
print(f"Test accuracy (exported weights): {acc_export:.4f}  "
      f"(differs from sklearn on {(y_pred != y_pred_export).sum()} of 10000 images)")
print("Confusion matrix (rows = true digit, columns = predicted):")
cm = confusion_matrix(y_test, y_pred)
print("      " + " ".join(f"{k:5d}" for k in range(10)))
for k, row in enumerate(cm):
    print(f"{k:5d} " + " ".join(f"{v:5d}" for v in row))

model = {
    "type": "ovo",
    "pairs": [list(p) for p in pairs],  # pairs[k] = [i, j]: score > 0 means j wins
    "W": W.tolist(),                    # W[k] = 784 weights of match k
    "b": b.tolist(),                    # b[k] = bias of match k
    "input_size": 784,
    "classes": list(range(10)),
    "test_accuracy": round(float(acc), 4),
}
with open(WEB / "model.json", "w") as f:
    json.dump(model, f, separators=(",", ":"))
print(f"\nSaved {WEB / 'model.json'} ({(WEB / 'model.json').stat().st_size / 1024:.0f} KB)")

# ---------------------------------------------------------------------------
# 5. samples.json: one test image per digit + the votes Python computes.
# ---------------------------------------------------------------------------
samples = []
for digit in range(10):
    i = int(np.where(y_test == digit)[0][0])
    votes, decision = ovo_decision(X_test[i])
    samples.append({
        "test_index": i,
        "label": digit,
        "pixels": np.rint(X_test[i] * 255).astype(int).tolist(),
        "pred": int(decision[0].argmax()),
        "votes": votes[0].astype(int).tolist(),
        "decision": decision[0].tolist(),
        "pred_sklearn": int(y_pred[i]),
    })
with open(HERE / "samples.json", "w") as f:
    json.dump(samples, f)
print(f"Saved {HERE / 'samples.json'}")
print("Sample predictions:", [s["pred"] for s in samples])
