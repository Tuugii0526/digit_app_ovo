# Handwritten digit recognizer: one-vs-one voting (runs in the browser)

The same app as `../digit_app_softmax`, but with a **one-vs-one (OvO)** model: 45 small
"digit vs digit" logistic regressions that vote. Everything runs in the browser.

```text
digit_app_ovo/
  train_export.py     train 45 pairwise models on MNIST, write web/model.json and samples.json
  samples.json        10 test images + Python's votes (for the check)
  check_samples.js    runs the browser's voting code in Node and compares with Python
  web/
    index.html, style.css
    app.js            drawing + preprocessing (same as the softmax app) + vote chart
    model.js          the OvO math: 45 match scores, votes, tie-break
    model.json        45 × (784 weights + 1 bias) = 35,325 numbers (~257 KB)
```

## Run

```bash
source ../.venv/bin/activate        # has scikit-learn + numpy
python train_export.py              # ~10 s; prints accuracy + confusion matrix
node check_samples.js               # every line must say OK
cd web && python -m http.server 8080   # open http://localhost:8080
```

(Or open `web/index.html` with VS Code Live Server, after opening this folder in VS Code.)

## How OvO works: a tournament

- **Matches:** every pair of digits plays one match: 0 vs 1, 0 vs 2, …, 8 vs 9.
  That is 10·9/2 = **45 matches**.
- **Referees:** each match has its own referee, a binary logistic regression trained **only**
  on images of those two digits. For the pair (i, j): `score = x · w + b`. If the score is
  above 0, j wins; if it is below 0, i wins.
- **Votes:** each referee gives 1 vote to its winner. Each digit plays 9 matches, so it can
  get at most 9 votes.
- **Winner:** the digit with the most votes is the prediction. If you draw a 4, the 4 should
  beat everyone (9 votes). Every other digit loses at least to the 4 (at most 8 votes).
- **Ties:** if two digits have the same votes, the summed match scores decide (the same rule
  scikit-learn uses). This tie-break term is always smaller than 1/3, so it never beats a
  real vote difference.

The bar chart shows the **votes** (out of 9), not probabilities: OvO voting does not
produce real probabilities.

## Softmax vs OvR vs OvO on MNIST (same C = 0.1)

| Method | Test accuracy | Models | Numbers stored |
|---|---|---|---|
| Softmax (`../digit_app_softmax`) | 92.6% | 1 | 7,850 |
| One-vs-rest | 91.8% | 10 | 7,850 |
| **One-vs-one (this app)** | **94.2%** | 45 | 35,325 |

Why OvO wins here: each referee answers one easy question ("4 or 9?") with its own
boundary. Softmax must separate each digit from all the others with a single set of 784
pixel weights, which is harder for a linear model. The cost: 4.5× more numbers, no
probabilities, and the need for a tie-break rule.

The preprocessing (crop, resize to 20 px, center by center of mass, 28×28) is identical to
the softmax app. See its README for the details.
