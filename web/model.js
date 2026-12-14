// model.js: the math of one-vs-one (OvO) voting, with no browser code.
// Used by the page (<script src="model.js">) and by Node (check_samples.js).
//
// The model is a round-robin tournament between the 10 digits.
// model.pairs[k] = [i, j] is match k (45 matches in total).
// model.W[k] (784 weights) and model.b[k] are its binary logistic regression.

/**
 * Score of one match: s = x · w + b
 *   s > 0  -> the image looks more like digit j  (j wins)
 *   s < 0  -> the image looks more like digit i  (i wins)
 * (Logistic regression: P(j) = sigmoid(s) = 1 / (1 + e^-s), and
 *  P(j) > 0.5 exactly when s > 0, so we only need the sign.)
 */
function matchScore(x, w, b) {
  let s = b;
  for (let p = 0; p < x.length; p++) if (x[p] !== 0) s += x[p] * w[p];
  return s;
}

/**
 * Play all 45 matches and count the votes.
 * Returns:
 *   votes[d]    number of matches digit d won (0..9; each digit plays 9)
 *   decision[d] votes[d] + tie-break, the exact rule scikit-learn uses:
 *               confSum[d] = sum of match scores in d's favour
 *               decision[d] = votes[d] + confSum[d] / (3 * (|confSum[d]| + 1))
 *               The added part is always between -1/3 and +1/3, so it never
 *               changes the vote order; it only decides between digits that
 *               have the SAME number of votes.
 */
function ovoVote(model, x) {
  const votes = new Array(10).fill(0);
  const confSum = new Array(10).fill(0);
  model.pairs.forEach(([i, j], k) => {
    const s = matchScore(x, model.W[k], model.b[k]);
    if (s > 0) votes[j] += 1;
    else votes[i] += 1;
    confSum[i] -= s; // a negative score is evidence for i
    confSum[j] += s; // a positive score is evidence for j
  });
  const decision = votes.map((v, d) => v + confSum[d] / (3 * (Math.abs(confSum[d]) + 1)));
  return { votes, decision };
}

/** argmax: the index of the largest value = the winner. */
function argmax(values) {
  let best = 0;
  for (let k = 1; k < values.length; k++) if (values[k] > values[best]) best = k;
  return best;
}

/** Full prediction for one image: returns { digit, votes, decision }. */
function predictOvO(model, x) {
  const { votes, decision } = ovoVote(model, x);
  return { digit: model.classes[argmax(decision)], votes, decision };
}

if (typeof module !== "undefined") {
  module.exports = { matchScore, ovoVote, argmax, predictOvO };
}
