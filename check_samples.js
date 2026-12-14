// check_samples.js: run the browser's OvO code (web/model.js) in Node on the
// 10 test images from samples.json and compare with Python.
// Run:  node check_samples.js
const fs = require("fs");
const path = require("path");
const { predictOvO } = require("./web/model.js");

const model = JSON.parse(fs.readFileSync(path.join(__dirname, "web/model.json"), "utf8"));
const samples = JSON.parse(fs.readFileSync(path.join(__dirname, "samples.json"), "utf8"));
const TOL = 1e-4;

let ok = true;
for (const s of samples) {
  const x = s.pixels.map((v) => v / 255);
  const { digit, votes, decision } = predictOvO(model, x);
  const sameVotes = votes.every((v, d) => v === s.votes[d]);
  const maxDiff = Math.max(...decision.map((v, d) => Math.abs(v - s.decision[d])));
  const pass = digit === s.pred && sameVotes && maxDiff <= TOL;
  ok = ok && pass;
  console.log(
    `label ${s.label}  python ${s.pred}  js ${digit}  votes [${votes.join(" ")}]  ` +
      `max|d decision| ${maxDiff.toExponential(2)}  ${pass ? "OK" : "FAIL"}`
  );
}
console.log(ok ? "\nAll 10 samples match (same votes, decision within 1e-4)." : "\nMISMATCH!");
process.exit(ok ? 0 : 1);
