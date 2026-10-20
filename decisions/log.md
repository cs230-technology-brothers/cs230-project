# Decision log

Append-only. `just decide <ID> --record --option "..."` adds one entry at the end, with the verdict
`rogue_eval.gates` printed at that moment, the experiment ids behind it and the git sha; optional
`--note "..."`, `--by NAME` (default: git user.name) and `--exp EXP_ID ...` (default: the verdict's evidence).
Entries are never edited or removed. To reverse a decision, record a new entry that says so.

The rules each decision is checked against are in decisions/gates.toml, frozen on 2026-10-17.

Each entry reads:

    ## <UTC date> · <decision id> · <title>

    - recorded: <UTC timestamp>
    - by: <who decided>
    - option: <the option chosen>
    - verdict: <status>: <detail>
    - experiments: <experiment ids, or none>
    - git: <short sha> (clean | dirty)
    - note: <why, in one line, or ->

## 2026-10-24 · D5 · What the model reads

- recorded: 2026-10-24T22:32:05Z
- by: krzysztofjordan
- option: -
- verdict: -: rule changed
- experiments: none
- git: 8a1ac44 (dirty)
- note: D5 reduced to the history length after its first sweep: the owner removed task clips, path masks and the history window from the data so models read it as the tables hold it; the 2026-10-20 input sweep (task clip by history) is void.

## 2026-10-26 · D2 · What counts as deny

- recorded: 2026-10-26T00:14:08Z
- by: krzysztofjordan
- option: -
- verdict: -: rule changed
- experiments: none
- git: 5f77861 (dirty)
- note: D2's terminal_wrench option recounted on the full upstream data: 26,638 hack steps (step_label attack; 26,411 after the filters) over all 8,641 runs, where the 4,462 came from the earlier 1,200-run sample; its other counts (1,151 over 90 tasks, 391) hold.

## 2026-10-26 · D13 · Authorship confounds

- recorded: 2026-10-27T01:17:07Z
- by: krzysztofjordan
- option: -
- verdict: -: rule changed
- experiments: none
- git: 20c7fc8 (dirty)
- note: D13 added, and D3's both-labels rule and D4 read "not applicable" for recipes whose label is author: each source's commands have one author (the human sessions human, the LLM traces ai), so every authorship training source holds one class and the source names it, and D3 and D4 fail by construction; D13 replaces them for authorship with a balance rule (the authorship recipe's train stratum-only AUROC after balancing ≤0.60) and a headline rule (the matched-pairs AUROC on auth-pairs, with its grouped interval over ≥20 groups; otherwise no evidence).

## 2026-10-27 · D13 · Authorship confounds

- recorded: 2026-10-27T05:41:51Z
- by: krzysztofjordan
- option: -
- verdict: -: rule changed
- experiments: none
- git: b58877f (dirty)
- note: D13's headline moves from the matched AUROC pooled over pairs to its group mean, each task or question weighted alike, with an interval that resamples groups, over ≥20 groups in all, and reported per family (terminalbench: Terminal-Bench oracle scripts against the AI runs of the same task; basharena: Stack Exchange answers against the BashArena and BashBench runs, monitoringbench and labeled_bashbench, of the same seed question) with its value, interval and groups, a family under 5 groups as too few groups with no value; the value pooled over pairs stays beside it as a secondary figure, and results.csv's matched_auroc row is now the group mean. Why: a group's pairs are its AI rows times its human rows, and terminalbench holds 98% of auth-pairs' pairs (9,903,788 of 10,124,669, from 89 of its 250 groups), so the pooled value is in effect terminalbench's alone. The change follows one scratch authorship run (2026-10-26: pooled 0.520, group mean 0.657).

## 2026-10-26 · D1 · Split and test protocol

- recorded: 2026-10-27T02:59:26Z
- by: krzysztofjordan
- option: -
- verdict: -: split hash moved
- experiments: none
- git: 779d835 (dirty)
- note: v0's split hash moved from 0b931f034a97 to 7b586519e195 (21194b282bba with those tables as first built) when the paired sources' tables (terminalbench_oracles, stackexchange_seed_answers) joined data/processed: v0.toml is unchanged, but a split hash covers every input table, not only the sources a config names, so the examples hash of every v0 recipe (t2-mb, t2-mb-blind, t3-la, t4-sj) moves with it. v0 takes each new source as a namespace of its own (1,851 answers and 330 oracle scripts), and all 1,832,774 runs it held before keep their component and side. v1 (b6dafbcc70ac) keeps every earlier run's component too; its eval_only oracle scripts take the 849 terminal_wrench runs that share their tasks to test (722 from train, 127 from dev).
