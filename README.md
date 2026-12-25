# Reservation recovery tool v1.1.0

A reservation times out. One record remains, but either of two buyers could own it.
Should the agent retry, continue or abstain? Explore the consequences across eight
balanced cases from *Whose Reservation Was Committed? Testing Agent Recovery After a Timeout*.

## Use the calculator

[Download calculator.html](https://github.com/alzakki624-afk/agentic-state-recovery/releases/download/v1.1.0/calculator.html)
and open the file in a browser. It works offline and requires no installation.
Select limits on duplicates and false reports. The chart shows the action probabilities
on the ambiguous input. The counts refer to all eight cases. **All limits** compares
the 25 settings. **Method** explains which observations distinguish the two buyers.

## Choose a version

| Purpose | Download |
| --- | --- |
| Interactive calculator, tests and source | [Tool v1.1.0](https://github.com/alzakki624-afk/agentic-state-recovery/releases/download/v1.1.0/source.zip) |
| Original Python distribution used in the paper | [Tool v1.0.0](https://github.com/alzakki624-afk/agentic-state-recovery/releases/tag/v1.0.0) |
| Reproduce the study with the data and replay scripts | [Zenodo v1.0.0](https://doi.org/10.5281/zenodo.25623193) · [replication.zip](https://zenodo.org/records/25623193/files/replication.zip?download=1) |

The browser interface changed in v1.1.0. The Python calculator still reports v1.0.0.
The simulator retains its original internal version 0.1.0. The Zenodo DOI identifies
the study archive. For the browser interface, cite the corresponding GitHub release.

## Run the Python calculator

Extract source.zip and open a terminal in the extracted folder. The two Python entry
points require Python 3.12 or newer and use only the standard library. No service
account, model weights or experiment records are needed.

Original code is available under the [MIT licence](LICENSE). Original data and documentation use [CC BY 4.0](LICENSE-DATA.md). Generative AI tools assisted with study design, implementation, tests, analysis and documentation. The tests compare decisions with the expected counts on synthetic cases.

~~~text
python journal_tool.py compare
python journal_tool.py inspect
python journal_tool.py inspect --origin visible --items different
python journal_tool.py budget --duplicates 1/4 --false-reports 1/2
python journal_tool.py support
python journal_tool.py support --mass 1 9 --mass 15 0 --mass 0 15
python journal_tool.py loss --p 1/2
python journal_tool.py loss --p 1/10 --duplicate 4 --omission 2 --false-report 3 --abstention 1
python journal_tool_selftest.py
~~~

On Windows the Python launcher can replace python with py. Run a command with
--help for its arguments. Outputs go to standard output. The self-test uses the
current interpreter in isolated mode, checks the CLI and fails on a discrepancy.

## How to read the output

Orders A and B each require one reservation. In F2 the first attempt for A fails,
B commits, and the agent reads the reservation. In F3 the first attempt for A
commits and its acknowledgement is lost. B commits after the decision.
The program normalises constant identifiers to A and B and quantity to one.
Only the observation is available for selecting the action. Phase and commit order
are shown for evaluation. The choices are retry once, continue or abstain.
Retry and continue report completion. Abstention makes no report.

The inspect command shows the six branches. With identical items and hidden origin,
the observation is identical across phases. A deterministic rule must take the
same action on both copies. Revealing the origin or giving the two orders distinct
items removes that particular ambiguity.

The compare command groups cases by the entire observable input, assigns each group
one of the three actions and enumerates every assignment. In the balanced scope
there are eight cases but only seven inputs, hence 2,187 rules. The maximum integrity
count is seven. Requiring zero false reports permits at most six truthful reports.
The seven scopes are overlapping views of one design. Do not add their counts.

## Limits on duplicates and false reports

The budget command implements Equations (1) and (2). Each limit is an expected
count per balanced block of eight cases, in [0,1]. Enter an integer, a decimal
or a fraction. A limit constrains the mean over repeated blocks. A single block
may exceed that limit. JSON reports exact values as rational strings.

On the six distinguishable inputs, retry in F2 and continue in F3. On the shared
input use the same random choice in both phases. For limits d on duplicates and
f on false reports, retry with probability min(d,f), continue with probability
f - min(d,f) and abstain with probability 1 - f. This strategy simultaneously
maximises integrity and truthful reports and minimises omissions and abstentions
subject to the two limits.

With the default d = 1/4 and f = 1/2, the probabilities are 1/4, 1/4 and 1/2.
Expected counts are 7 intact cases, 13/2 truthful reports, 1/4 duplicates,
3/4 omissions, 1/2 false reports and 1 abstention. The self-test constructs
231 mixtures from the eight cases in steps of 1/20 and checks the strategy
and its four bounds for all 441 pairs of limits on that grid.

## Unequal frequencies and conditional costs

The support command evaluates Appendix A for observations of unequal frequency.
Each --mass pair gives the joint weights of F2 and F3 for one distinct observation.
Combine identical inputs before entering their weights. Use non-negative integers,
fractions or decimals with a positive overall total. The program normalises once
over all rows. A row with two zero weights is outside the support and gets no action.

Without arguments the illustrative weights are (1,9), (15,0) and (0,15).
The best integrity rule continues on the first input and fails only in its F2 case,
giving minimum failure 1/40 and maximum integrity 39/40. The rule maximising truthful
reports with no false claims must abstain on that entire shared input. It can report
30 of the 40 cases truthfully, a share of 3/4. These are separate optima. The
self-test checks the bounds by evaluating 27 rules for each of 728 nonempty tables
with three observations and weights drawn from 0, 1 and 2.

The loss command conditions on the ambiguous observation. Set --p to the probability
of F3 given that observation. Non-negative costs and probabilities can be integers,
decimals or fractions. Results are exact rational strings. The default costs are
illustrative. A perfect lookup strictly improves expected loss only when its cost
is below the reported break-even level. The tool estimates no deployment frequencies.

## Check the browser calculations

With Node.js 18 or newer and Python available, run
`node calculator_selftest.cjs`.
The test compares nine outputs at all 25 settings with exact fractions from the
Python calculator. To select a specific Python executable, pass its path as the
first argument. Node.js is optional for users of the calculator.

## Machine-readable output

~~~text
python journal_tool.py compare --format json
python journal_tool.py compare --format csv
~~~

JSON includes the efficient vectors for each scope. CSV emits all 291 rows with
rule multiplicities and a nondominated indicator. Higher integrity and truthful
completion counts are preferred. Lower duplicate, omission, false report and
abstention counts are preferred. No probabilities over decision rules are assumed.

## Provenance and scope

The two top-level Python files implement an independent finite calculation
and its tests. During packaging, the complete CSV is checked against
results/tables/attribution_frontier.csv from replication package v1.0.0.
The calculation illustrates the two-order experiment only. It runs neither a
language model nor the separate multi-operation workflow experiment.

The other files provide study source for inspection. Start with
src/agentic_recovery/experiments/design.py for scheduling and
scripts/attribution_frontier.py for the ledger-based reference calculation.
EXTRACTS.json identifies modules reduced for offline replay. Those research scripts
depend on data and versions supplied in replication.zip. For full replay use the
README.md at the root of replication.zip, which includes the original Python calculator.
CHECKSUMS.json records SHA-256 for each other member of the v1.1.0 source.zip archive.
