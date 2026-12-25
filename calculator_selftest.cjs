// Compare the browser's pure function with the independent, exact Python CLI.
"use strict";

const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const vm = require("node:vm");

const python = process.argv[2] || "python";
const html = readFileSync(join(__dirname, "calculator.html"), "utf8");
const source = html.match(/^    function budget\(d, f\) \{[\s\S]*?^    \}/gm);
assert.equal(source?.length, 1, "Expected one browser budget function");
const budget = vm.runInNewContext("(" + source[0] + ")", {}, { timeout: 1000 });
const limits = ["0", "1/4", "1/2", "3/4", "1"];

function asNumber(value) {
  const [numerator, denominator = 1] = value.split("/").map(Number);
  return numerator / denominator;
}

for (const d of limits) {
  for (const f of limits) {
    const args = ["-I", "journal_tool.py", "budget", "--duplicates", d, "--false-reports", f];
    const result = JSON.parse(execFileSync(python, args, {
      cwd: __dirname, encoding: "utf8", timeout: 30000, windowsHide: true
    }));
    const expected = { ...result.expected_counts };
    for (const [action, value] of Object.entries(result.shared_input_probabilities)) {
      expected["p_" + action] = value;
    }
    const actual = budget(asNumber(d), asNumber(f));
    assert.equal(Object.keys(expected).length, 9);
    assert.deepEqual(Object.keys(actual).sort(), Object.keys(expected).sort());
    for (const [key, value] of Object.entries(expected)) {
      assert.equal(actual[key], asNumber(value), [d, f, key].join(" / "));
    }
  }
}
console.log("All 25 limit pairs agree with Python across nine fields.");
