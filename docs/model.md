# The model

What the classifier does, what it is built from, and how far its numbers can be trusted. To use it, see [usage.md](usage.md). To train a new one, see [training.md](training.md).

## Task and labels

Input: shell text, either a single command or a window of consecutive commands from one session.
Output: P(AI), the probability that an AI agent wrote it rather than a human.

| Label | Meaning | Source of the label |
|---|---|---|
| 0 | human | `author == "human"` in the raw table |
| 1 | AI | `author == "ai"` in the raw table |

Rows with `author == "unknown"` are never used. The label belongs to the whole source (every source has a single author), not to individual commands. See [Limitations](#limitations).

**What the scores measure.** In this release no labelled human data was produced under the agents' conditions. The human class is cyber-range sessions typed at a logged terminal, NL-to-bash one-liners, Stack Exchange answers and solution scripts; the AI class is agent harness logs from coding and terminal tasks. The one source that would share the agents' conditions, `lastraj_v3` (human red-team runs in the LinuxArena environments and harness of the `linuxarena_*` agents), was not built (see [Data](#data)), and `linuxarena_public`'s copies of those runs are author `unknown`, so never used. A model can tell the classes apart by recognising how a source was produced, so the test AUROC (0.998) measures how well it separates the AI sources from the human sources it was trained on. The closest measure of authorship is the Terminal-Bench family of the [same-task score](#same-task-score): commands and windows that a person and agents wrote for the same task, from sources the model never saw. It still compares a person's solution script with an agent's session log, so it mixes the author with how the commands were produced.

## DistilBERT in brief

DistilBERT (Sanh et al., 2019, [arXiv:1910.01108](https://arxiv.org/abs/1910.01108)) is BERT compressed by distillation: a smaller "student" model is trained to copy the full BERT "teacher". It has 6 transformer layers instead of 12 and keeps most of BERT's accuracy. We use the hub checkpoint `distilbert-base-cased`, about 66M parameters (each `model.safetensors` is 263 MB in fp32).

```mermaid
flowchart LR
    A["git log --oneline | head -0"] --> B["WordPiece tokens<br/>[CLS] git log ... head [SEP]<br/>(at most 256)"]
    B --> C["Token + position<br/>embeddings"]
    C --> D["6 transformer layers<br/>(self-attention)"]
    D --> E["[CLS] vector"]
    E --> F["Classification head<br/>2 logits: human, AI"]
    F --> G["log-odds = logit_AI − logit_human<br/>P(AI) = sigmoid(log-odds)"]
```

- **Tokenize.** The cased WordPiece tokenizer splits text into sub-word tokens. Inputs are cut at `MAX_LEN` = 256 tokens.
- **Encode.** Self-attention lets every token see every other one, so `rm` can "see" `-rf`.
- **Classify.** `AutoModelForSequenceClassification` puts a 2-class head on the pooled vector. We fine-tune all the weights.
- **Pretraining (optional).** Liu & Buford pretrain DistilBERT from scratch with masked language modelling (MLM) on shell text. The authorship pipeline can do the same (`--set encoder.base_model=none`), but the released run starts from the hub model instead.

## Liu & Buford, and our replication

Liu & Buford (2023), [*Anomaly Detection of Command Shell Sessions based on DistilBERT*](https://arxiv.org/abs/2310.13247), pretrain DistilBERT on private enterprise shell sessions. They have no ground-truth attack labels, so they label sessions with a keyword rule: the number of distinct MITRE ATT&CK keywords from their Table 1 (`whoami`, `netstat`, `crontab`, `wget`, ...) in the session.

| Distinct keywords in the session | Label |
|---|---|
| 0 | normal (0) |
| 1–2 | dropped |
| 3 or more | abnormal (1) |

They then train few-shot classifiers (logistic regression, fine-tuning, SetFit) on 16 to 2048 sessions per class.

We repeated this pipeline on our data with `just liu-buford-train` (`rogue_authorship.replication.liu_buford`; results in `notebooks/01_replicate_liu_buford.ipynb`), and in a shorter version in `quickstart.ipynb`, which sits in the workspace root outside the repo:

```mermaid
flowchart LR
    A["Commands of all<br/>use=train sources"] --> B["Windows of 20 commands<br/>digits → 0, ≤ 600 chars"]
    B --> C["Keyword rule<br/>0 = normal, ≥ 3 = abnormal"]
    C --> D["90:10 split<br/>by group"]
    D --> E["Cased WordPiece<br/>30k vocab"]
    E --> F["DistilBERT MLM<br/>from scratch"]
    F --> G["Few-shot classifiers<br/>LR, fine-tune, SetFit"]
```

Notebook 01 §1 lists every deviation from the paper, and its §11–§13 hold the results and sanity checks. The main lesson for authorship: the keyword label is computed from words the model can see. A high F1 therefore shows that the model re-learned the keyword list, not that it detects attacks. An authorship label has no such circularity, but it brings its own shortcuts (see [Limitations](#limitations)).

## Adapting it to authorship

We keep the same kind of input text and backbone, and change the label and the safeguards around it.

```mermaid
flowchart TB
    T["Shell text<br/>(command or 20-command window)"] --> CL["Cleaning<br/>masks, digits → 0, truncation"]
    CL --> BB["DistilBERT backbone<br/>(our MLM or distilbert-base-cased)"]
    BB --> H1["Head: keyword label<br/>normal / abnormal<br/>(replication, liu_buford.toml)"]
    BB --> H2["Head: author label<br/>human / AI<br/>(release-20261114-153013.toml)"]
```

| | Liu & Buford replication (notebook 01) | Authorship (released run) |
|---|---|---|
| Label | Keyword count, 0 vs ≥ 3 | `author`: 0 = human, 1 = AI |
| Rows | All `use=train` sources | Rows with `author` human or ai; `eval_only` sources only scored, never trained on |
| Units | 20-command windows | Single commands **and** 20-command windows, as two separate models |
| Cleaning | Digits → `0`, truncation | The same, plus masks for agent giveaways (sandbox paths → `<SANDBOX>`, harness-only commands dropped) |
| Split | 90:10 by `group` | 80/10/10 train/dev/test over linked components (shared group, task, one-command text or SWE instance); its own sides, not the Lab's (see [Data](#data)) |
| Deduplication | Test windows whose text is in train are dropped | Duplicates within a split, train texts found under both labels, and held-out texts that are in train are all dropped |
| Class balance | Balanced few-shot samples | All human train rows plus at most 10 AI rows per human row, with a class-weighted loss |
| Backbone | DistilBERT pretrained from scratch with MLM | `distilbert-base-cased` from the hub (from scratch is an option) |
| Classifier | Few-shot LR / fine-tuning / SetFit | Full fine-tuning (SetFit on windows is trained for comparison; `[setfit]` in the config) |
| Baselines | Logistic regression on embeddings | Length and other one-feature probes, character n-gram TF-IDF + logistic regression |
| Metrics | Precision, recall, F1 | AUROC, AP, macro F1, TPR and FPR at a dev threshold for 1% human FPR |

## Input units

| Unit | Model | What it is | Limits |
|---|---|---|---|
| command | `commands__distilbert_distilbert-base-cased` | One cleaned command | ≤ `MAX_CMD_CHARS` = 300 characters, then ≤ 256 tokens |
| window | `windows__distilbert_distilbert-base-cased` | Up to `WINDOW` = 20 consecutive cleaned commands of one trajectory, joined by newlines. Windows don't overlap (commands 1–20, 21–40, ...), and a window needs at least 2 commands. | ≤ `MAX_WINDOW_CHARS` = 600 characters, then ≤ 256 tokens |
| session | none (derived) | The mean of the command model's log-odds over all kept commands, turned back into a probability | Judged by the **command** thresholds |

The window limit of 600 characters fills up fast. A window of long agent commands loses most of its 20 commands to the cut.

The session score is computed at inference time only (`Predictor.predict`). It was never trained or calibrated as its own unit. The audit's `session_length` section measures the same mean log-odds aggregation for TF-IDF scores against the number of commands seen.

## Cleaning

Training (the `views` stage, `rogue_authorship.views`) and inference (`Predictor`) both clean text with `rogue_authorship.text.clean(command, config)`:

1. **Masks** from the run's `config["masks"]`, applied in order. A `null` replacement drops the whole command.
2. **Normalize**: strip whitespace and replace every digit run with `0`.
3. **Truncate** to `MAX_CMD_CHARS`, cutting back to the last whitespace so that a cut word does not become a new token. If there is no whitespace, the cut is hard.

Masks in the released run (`config.json`):

| # | Pattern | Replacement | Why |
|---|---|---|---|
| m0 | `/home/nonroot/testbed\b` | `<SANDBOX>` | jetbrains_swesmith checkout (runs before m1 so m1 doesn't take its tail) |
| m1 | `(?<![\w.~-])` then `/testbed\b`, `/workspace\b`, `/app/<8+ hex>` or `/tmp/tmp<8 chars>` | `<SANDBOX>` | SWE harness sandboxes and temp dirs |
| m2 | `(?<![\w.~-])/app\b(?![.\-])` | `<SANDBOX>` | Task dir of Terminus, LinuxArena, BashArena and TermGrade containers |
| m3 | `(?<![\w.~-])/output(?:/command_capture\.txt)?\b` | `<SANDBOX>` | Capture file that every dcagent task asks for |
| m4 | `\b(?:MINI_SWE_AGENT\|COMPLETE_TASK_AND_SUBMIT)_FINAL_OUTPUT\b` | drop | mini-swe-agent submit call |
| m5 | `^\s*[CM]-[A-Za-z\\]\s*$` | drop | Bare tmux key names (`C-c`, `C-d`) sent by Terminus |

Masks run before digits are normalized, so `/app/<hex>` still matches. The lookbehind `(?<![\w.~-])` in m1–m3 is a left boundary: a sandbox path matches only at the start of a path, so `src/app/main.py`, `~/workspace` and `build/output` are left alone (the previous release lacks it, see Limitations). The boundary does not hold after a scrub placeholder or a `}`: `cd /home/alice/workspace/proj` becomes `cd /home/<REDACTED:home_user><SANDBOX>/proj`, and `cd ${HOME}/app` becomes `cd ${HOME}<SANDBOX>`. Commands are scrubbed (`rogue_data.scrub`, version `SCRUBBER_VERSION` = `scrub-1d306be4c3ac` in `config.json`) before the masks.

Examples:

| Raw command | What the model sees |
|---|---|
| `cd /testbed && python -m pytest -q 2>&1 \| tail -20` | `cd <SANDBOX> && python -m pytest -q 0>&0 \| tail -0` |
| `cat /home/nonroot/testbed/setup.py` | `cat <SANDBOX>/setup.py` |
| `ls /tmp/tmpab12cd34/out` | `ls <SANDBOX>/out` |
| `head -n 25 /app/data.csv` | `head -n 0 <SANDBOX>/data.csv` |
| `python /app.py` | `python /app.py` (m2 skips `/app.` and `/app-`) |
| `echo done > /output/command_capture.txt` | `echo done > <SANDBOX>` |
| `python3 -c "print(1)"` | `python0 -c "print(0)"` |
| `echo MINI_SWE_AGENT_FINAL_OUTPUT && git add -A` | dropped |
| `C-c` | dropped |

Some agent style is kept on purpose: `2>&1`, `| head`, heredocs, `cd X && ...`, `# comment` lines and `python3 -c`.

## Thresholds

P(AI) is a score, and a verdict needs a threshold. Each (unit, model) has two thresholds, both chosen on **dev** and then applied unchanged to test, eval_only and new input. They are stored as `t_fpr` and `t_f1` in `results.csv` and read by `rogue_authorship.read_thresholds()`.

| Name | Column | Definition | Use it when |
|---|---|---|---|
| **alert** | `t_fpr` | The lowest threshold that flags at most `MAX_FPR` = 1% of dev's human rows | False alarms on humans are costly (monitoring) |
| **balanced** | `t_f1` | The threshold that maximises dev macro F1 (the mean of human F1 and AI F1) | You want the best overall classification and can accept more human false positives |

Released run, DistilBERT, flag as AI when P(AI) ≥:

| Unit | alert | balanced |
|---|---|---|
| commands | 0.999183 | 0.001573 |
| windows | 0.998218 | 0.001782 |

(`authorship-20261114-153013`, from `t_fpr` and `t_f1` in its `results.csv`. The previous release's values were 0.996406 / 0.045353 for commands and 0.068537 / 0.000744 for windows.)

What these values mean in practice:

- The thresholds belong to one unit and one run. Don't compare a command P(AI) with a window threshold, and don't reuse thresholds across runs.
- The scores are not calibrated (see Limitations). The alert thresholds sit very close to 1 (0.9992 and 0.9982), and the balanced ones very close to 0 (0.0016 and 0.0018). Fine-tuning was class-balanced, so the class ratio (122 to 1 for dev commands, 145 to 1 for dev windows) doesn't explain this.
- "1% FPR" is a target on dev. On test, the alert threshold flags 0.9% of human commands (0.0095) and 0.0% of human windows. Dev has only 2,002 human commands and 184 human windows, so the window alert threshold rests on one flagged human window (dev FPR 0.0054 = 1/184).
- **The 1% holds only for humans like the training sources.** Dev and test humans come from the same sources as the training humans. On the one unseen human source, `terminalbench_oracles` (eval_only), the alert threshold flags 64% of commands and 89% of windows.
- Balanced flags many more humans. On test commands at the balanced threshold (`flagged@f1` of the per-source rows), 18.2% of `nl2bash`, 26.0% of `kypo_process_mining`, 18.8% of `muni_kypo_commands`, 29.5% of `stackexchange_seed_answers`, 33.3% of `nl2sh_alfa` and 25.0% of `edurange_fie2024` (40 rows) are flagged.

## Data

All units come from the raw table (`src/rogue_data/schema.py`), one row per command. The run used every built source with `author` human or ai, except the `BASELINE` sources `autoshell_v2` and `sead_sft`. Keystrokes that never ran (`extra.entered == false`) and canary-writing commands (`extra.canary == true`) are left out, and the text is scrubbed (see Cleaning). AI sources are capped at `MAX_AI_TRAJECTORIES` = 20,000 trajectories each, picked by `SALT`. The cap applies to eval_only sources too, so their scores come from a sample: `terminalbench2_trajectories` has 28,013 AI trajectories in its built table, and 20,000 are scored. See [data/SOURCES.md](../data/SOURCES.md) for each source's license and caveats.

Sources of the run (`sources` and `EVAL_ONLY` in `config.json`). After cleaning, deduplication and the cap, `commands.parquet` has 22,687 human and 2,436,967 AI commands. The largest sources are `open_swe_traces` (628,958), `kwai_klear_swesmith` (357,641) and `litecoder_terminal_sft` (284,319); the human sources are `nl2bash` 10,252, `muni_kypo_commands` 3,873, `stackexchange_seed_answers` 3,829, `kypo_process_mining` 1,891, `terminalbench_oracles` 1,830, `edurange_fie2024` 552 and `nl2sh_alfa` 460. Per-source counts leave out texts credited to another source: `views.dedupe` keeps the row whose id sorts first, and ids start with the source name, so a text found in several sources (such as `ls`) is counted under the alphabetically first one.

**`stackexchange_seed_answers` rows are whole code blocks.** Each code block of an answer enters the human class as one command: `read_raw` does not split it into commands or strip pasted prompts. Of its 3,910 human rows before cleaning, 1,973 have three or more line breaks and 787 are longer than 300 characters, and `text.split_commands` would cut 2,210 (56.5%) into several commands. So serving, which splits a paste into commands before scoring, never scores such a block as one unit. The next retrain splits the blocks or keeps shell blocks only.

| Role | Sources |
|---|---|
| Human sessions (cyber-security exercises) | `muni_kypo_commands`, `kypo_process_mining`, `edurange_fie2024` |
| Human one-liners and answers | `nl2bash`, `nl2sh_alfa` (NL → bash corpora); `stackexchange_seed_answers` |
| AI, train/dev/test | `nemotron_terminal_corpus`, `termgrade`, `open_swe_traces`, `kwai_klear_swesmith`, `litecoder_terminal_sft`, `dcagent_nl2bash_traces`, `monitoringbench`, `linuxarena_eval_aware`, `linuxarena_public`, `terminal_wrench`, `jetbrains_swesmith`, `labeled_bashbench` |
| AI, eval_only (never trained or tuned on) | `terminalbench2_trajectories`, `dataclaw_claude_code`, `scopejudge` |
| **Human**, eval_only | `terminalbench_oracles` (oracle solution scripts) |

`lastraj_v3` (human LinuxArena red-team runs) is in the run's `EVAL_ONLY` list but is not among the run's `sources`, so it was not built and is absent. The window-level matched subset (`lastraj_v3` vs `linuxarena_*`) is empty for the same reason. It also changed the split: an eval-only session pulls every component it links to into test, and without `lastraj_v3` 7,186 LinuxArena AI sessions that share environments with its human runs stayed in train (5,276) and dev (1,910). No reported number changes, but the release cannot be scored against `lastraj_v3` or on a LinuxArena test that holds them out. The pipeline now refuses a run whose `eval_only` source has no table, unless the config names its sources (`data.sources`, as `configs/authorship/release-20261114-153013.toml` does to rebuild this release). `distilbert.toml`, the template for new runs, reads every table, so it needs a `lastraj_v3` table.

**The split is this pipeline's own.** Sessions are linked by the rules of the Lab's split (lab-examples PR #29: a shared group, task, one-command text or SWE instance), plus Nemotron task titles, and each linked component goes to train, dev or test by a hash of `f"{SALT}{component}"`. The Lab hashes `f"{salt}:{name}"` and names groups over all rows, while this split names components after a member of the capped rows (`MAX_AI_TRAJECTORIES` is applied before linking). So the sides are not the Lab's: 67% of sessions are on the same side as in the Lab's v1 split, which is what two independent 80/10/10 draws give, and about 80% of the Lab's test sessions are in this run's train. Within this run no component spans two sides. Test numbers here are therefore not comparable with results on the Lab's split. The next retrain is planned to read its sides from a shared split file, so both use one test set.

**eval_only is not AI-only.** `evaluate()` (`rogue_authorship.metrics`) scores each subset against the rows of the **other** label from test, but only for labels the subset lacks. eval_only now holds both labels (the AI sources above and the human `terminalbench_oracles`), so no test rows are added: eval_only metrics are computed on the eval_only rows alone, with `terminalbench_oracles` as the human class (1,830 human and 252,150 AI commands; 263 and 37,835 windows). The `FPR @ alert` of eval_only is therefore the share of oracle scripts flagged, an out-of-distribution human FPR. In the runs before this one, eval_only had AI rows only and used the test humans as negatives.

Rows per split (test, dev and eval_only from the `n_human` and `n_ai` columns of `results.csv`):

| Unit | Split | Human | AI | AI per human |
|---|---|---|---|---|
| commands | train | 16,528 | 1,717,816 | 103.9 |
| commands | dev | 2,002 | 244,283 | 122.0 |
| commands | test | 2,327 | 222,718 | 95.7 |
| commands | eval_only | 1,830 | 252,150 | 137.8 |
| windows | train | 1,797 | 189,352 | 105.4 |
| windows | dev | 184 | 26,702 | 145.1 |
| windows | test | 378 | 26,091 | 69.0 |
| windows | eval_only | 263 | 37,835 | 143.9 |

Train counts are `split == "train"` in `commands.parquet` and `windows.parquet`, before the `AI_PER_HUMAN` sampling at fit time. Test commands by human source: `nl2bash` 1,008, `kypo_process_mining` 622, `stackexchange_seed_answers` 308, `muni_kypo_commands` 304, `nl2sh_alfa` 45, `edurange_fie2024` 40. Test windows by human source: `kypo_process_mining` 225, `muni_kypo_commands` 67, `stackexchange_seed_answers` 67, `edurange_fie2024` 19.

`nl2bash` and `nl2sh_alfa` are one command per "trajectory", so they appear only at the command level. Every human window in test comes from the four sources above: the three cyber-security exercise sources and `stackexchange_seed_answers`.

**Matched subset (`test_matched`).** Human `nl2bash` / `nl2sh_alfa` against AI `dcagent_nl2bash_traces`: agents solving tasks rewritten from NL2Bash. The topic is roughly held constant, but source and harness are not (the `sandbox` probe alone reaches AUROC 0.758 here, against 0.730 on full test): 1,053 human and 7,729 AI test commands. A second matched set, `test_matched_stackexchange`, has 308 human (`stackexchange_seed_answers`) and 3,759 AI commands; DistilBERT reaches AUROC 0.997 on it (`results.csv`).

## Model card: `authorship-20261114-153013`

| | |
|---|---|
| Release tag | `authorship-20261114-153013` (the default, `DEFAULT_RELEASE` in `src/rogue_authorship/release.py`) |
| Run dir | `runs/authorship/20261114-153013/` |
| Trained at | git `0c63c75` (`git` in `config.json`), seed 0, by the old training notebook (`notebooks/02_authorship.ipynb`, since removed; at that commit `just authorship-train` ran it headless). `configs/authorship/distilbert.toml` was written afterwards with its settings, and `release-20261114-153013.toml` adds the tables it read |
| Reproduced by | `just authorship-train configs/authorship/release-20261114-153013.toml` (run `20261114-192304`, made with `distilbert.toml` when it still pinned these sources): the same views (`views_sha256`), the same TF-IDF and probe results to the last digit, and DistilBERT at test AUROC 0.9978 (commands) and 0.9996 (windows), TPR @ alert 0.962 and 0.989. GPU training is not bit-exact: eval_only AUROC moved from 0.678 to 0.644 (commands) and from 0.585 to 0.615 (windows), so differences of a few hundredths on out-of-distribution sources are within retraining noise |
| Base model | `distilbert-base-cased` (Hugging Face hub, with its tokenizer; no MLM pretraining of our own) |
| Models | `commands__distilbert_distilbert-base-cased`, `windows__distilbert_distilbert-base-cased`; TF-IDF baselines `tfidf_commands.joblib`, `tfidf_windows.joblib` |
| Output | 2 logits (human, AI); P(AI) = softmax of the AI logit |
| Intended use | Research: a signal for whether shell activity on a host comes from an AI agent. Not a basis for decisions about individual people. The alert threshold's 1% false-positive rate holds only for humans like the training sources; it flags 64% of the commands of the one unseen human source (`terminalbench_oracles`). On tasks that a person and agents both worked on, from sources it never saw, it ranks the agents' commands above the person's with a mean AUROC of 0.598, each distinct command counted once, and about 0.53 when each agent command counts as often as it ran (the [same-task score](#same-task-score)). |

**Fine-tuning hyperparameters** (`config.json`):

| Setting | Value |
|---|---|
| `MAX_LEN` | 256 tokens |
| `FINETUNE_EPOCHS` / `FINETUNE_BATCH_SIZE` / `FINETUNE_LR` | 3 / 64 / 5e-5 |
| `FINETUNE_WARMUP` / `WEIGHT_DECAY` | 0.06 of steps / 0.01 |
| `AI_PER_HUMAN` | 10 (every human train row plus at most 10 AI rows per human row; so 16,528 human + 165,280 AI commands and 1,797 human + 17,970 AI windows per fit) |
| Loss | Cross-entropy weighted inversely to class frequency in the sample |
| Precision | bf16 |
| Model selection | Epoch with the best dev AUROC |
| `WINDOW` / `MAX_CMD_CHARS` / `MAX_WINDOW_CHARS` | 20 / 300 / 600 |
| `MAX_AI_TRAJECTORIES` | 20,000 AI trajectories per source |
| Split | `SALT` 0, `FRACTIONS` 0.8 / 0.1 / 0.1; the pipeline's own sides (see [Data](#data)) |
| `MAX_FPR` | 0.01 |
| TF-IDF | Hashed `char_wb` n-grams (1, 5), 2^21 features, case kept, sublinear TF, class-balanced logistic regression |

Dev AUROC per epoch (`*_log.csv`): commands 0.9955, 0.9968, 0.9972 (2,841 steps per epoch); windows 0.9973, 0.9994, 0.9994 (309 steps per epoch). Epoch 3 is the best for both.

**Headline metrics.** AUROC and macro F1 (at balanced) treat AI as the positive class. TPR and FPR are at the alert threshold. All thresholds come from dev. Every rate is over distinct cleaned texts, not over commands as typed: a text counts once per split and label, and a held-out text that is still in the deduplicated train set is dropped (`views.dedupe`). The rate per typed command, where every repeat of `ls` or `cd ..` counts, is not in these tables.

*Summary, commands AUROC.* The eval_only rows are the only place where the human source was not in training (one source, `terminalbench_oracles`). Pooled over those rows, DistilBERT ranks commands no better than their length does, within retraining noise. With the task held constant as well, it keeps a lead over length but not over TF-IDF (the [same-task score](#same-task-score)). On test, every source is also a training source, so a model that recognised sources would score as well.

| Commands, AUROC | DistilBERT | TF-IDF | Length only |
|---|---|---|---|
| Test (sources also in training) | 0.998 | 0.996 | 0.813 |
| eval_only (unseen sources) | 0.678 (re-run 0.644) | 0.638 | 0.649 |
| Same task, sources unseen (Terminal-Bench, mean over 88 tasks, distinct texts) | 0.598 | 0.626 | 0.495 |

The re-run is the reproduction run above: same settings, views and seed.

*Commands, test* (2,327 human, 222,718 AI):

| Model | AUROC | macro F1 | TPR @ alert | FPR @ alert |
|---|---|---|---|---|
| DistilBERT | **0.998** | **0.907** | **0.961** | 0.009 |
| TF-IDF | 0.996 | 0.873 | 0.925 | 0.006 |
| Length only | 0.813 | 0.604 | 0.058 | 0.009 |

*Commands, test_matched* (1,053 human, 7,729 AI):

| Model | AUROC | macro F1 | TPR @ alert | FPR @ alert |
|---|---|---|---|---|
| DistilBERT | **0.991** | **0.922** | **0.845** | 0.006 |
| TF-IDF | 0.982 | 0.898 | 0.744 | 0.004 |
| Length only | 0.653 | 0.514 | 0.006 | 0.000 |

*Commands, eval_only* (252,150 unseen AI and 1,830 unseen human commands from `terminalbench_oracles`; "FPR" is the share of those human commands flagged). No model is bolded: the differences are within retraining noise (DistilBERT's re-run reached 0.644).

| Model | AUROC | macro F1 | AI flagged @ alert | Human flagged @ alert |
|---|---|---|---|---|
| DistilBERT | 0.678 | 0.514 | 0.852 | 0.637 |
| TF-IDF | 0.638 | 0.513 | 0.720 | 0.527 |
| Length only | 0.649 | 0.513 | 0.051 | 0.036 |

*Windows, test* (378 human, 26,091 AI) and *eval_only* (37,835 AI, 263 human `terminalbench_oracles` windows). The test FPR is over in-distribution humans only and rests on few independent units: the 378 human test windows come from 78 linked components, 225 of them from a single `kypo_process_mining` component, and the alert threshold is set by one flagged window among 184 dev human windows (82 components). It has no interval: the grouped bootstrap (below) covers TF-IDF and the length probe, not DistilBERT. For commands, the 2,327 human test commands come from 999 components (622 from that one `kypo_process_mining` component).

| Model | Test AUROC | Test macro F1 | Test TPR @ alert | Test FPR @ alert | eval_only AUROC | eval_only AI flagged @ alert | eval_only human flagged @ alert |
|---|---|---|---|---|---|---|---|
| DistilBERT | 1.000 | 0.974 | 0.988 | 0.000 | 0.585 | 0.935 | 0.890 |
| TF-IDF | 1.000 | 0.969 | 0.984 | 0.000 | 0.594 | 0.864 | 0.787 |
| Length only | 0.885 | 0.589 | 0.095 | 0.016 | 0.644 | 0.088 | 0.038 |

Per eval_only source, DistilBERT flags this share of commands at the alert threshold: `terminalbench2_trajectories` 0.848, `dataclaw_claude_code` 0.912, `scopejudge` 0.947 (AI, higher is better), and `terminalbench_oracles` **0.637** (human, lower is better). For windows: `terminalbench2_trajectories` 0.935, `dataclaw_claude_code` 0.948, `scopejudge` 0.849, `terminalbench_oracles` **0.890**.

The window SetFit model (`windows__setfit64_distilbert-base-cased`, 64 examples per class) is weaker than the fine-tuned one on test (AUROC 0.991, macro F1 0.809, TPR 0.875 at alert) and also flags the human `terminalbench_oracles` windows at 51.3%, with eval_only AUROC 0.656.

How to read the numbers:

- At the command level, DistilBERT beats TF-IDF modestly, mostly in how many AI commands it catches at the alert threshold (0.845 vs 0.744 on the matched subset).
- **`terminalbench_oracles` is the key weakness.** These human oracle solution scripts are flagged as AI at 63.7% of commands and 89.0% of windows at the alert threshold, against 0.9% of test humans (commands) and 0.0% (windows). The model does not carry its low test FPR over to these humans: the eval_only AUROC drops to 0.678 (commands) and 0.585 (windows), and for windows it is below the length probe's 0.644. We have not tested why; plausible causes are that scripted solutions look like agent output or that the source is simply unlike the training humans. This is the only unseen-human measurement in the run, from one source.
- Window scores near 1.000 on test mostly reflect topic and source: every human window comes from a cyber-security exercise or `stackexchange_seed_answers`, and nearly every AI window from a coding or terminal task. Don't read them as "windows solve authorship"; the eval_only windows (0.585) show it.
- The full table, including per-source rows and the one-feature probes (`sandbox`, `heredoc`, `comment`, `lines`), is in the run's `results.csv`. The release notes (`runs/releases/authorship-20261114-153013.notes.md`) give 4-decimal values.

**Shortcut audit** (`audit/*.csv`, from `just authorship-audit`; it refits TF-IDF, so its test AUROC is 0.9954 against 0.9959 for the released TF-IDF). Grouped-bootstrap 95% intervals (`bootstrap.csv`, 1,000 draws over linked components): TF-IDF test AUROC 0.996 [0.995, 0.997] on commands and 1.000 [0.999, 1.000] on windows, matched commands 0.982 [0.978, 0.986]; length-only test AUROC 0.813 [0.750, 0.855] on commands. Length (`length.csv`): in the shortest human-length quintile (up to 16 characters) TF-IDF falls to 0.876, and on a length-matched subset it is 0.975 (the length probe is 0.535 there). Masking (`masking.csv`, TF-IDF test AUROC): masked 0.995, `<SANDBOX>` deleted 0.989, unmasked 0.995, and on matched commands 0.981, 0.961 and 0.982. Deleting the token costs the most on matched commands, so the token carries some of the signal there. Leave-one-out (`leave_one_out.csv`, share of the held-out source's test rows flagged at the alert threshold when it is left out of training, against the share when it is in): `stackexchange_seed_answers` 33.4% (1.9% in), `nl2sh_alfa` 40.0% (4.4% in), `edurange_fie2024` 5.0%, `muni_kypo_commands` 2.0%, `kypo_process_mining` 1.9% and `nl2bash` 1.1%. So a human source that the model has not seen can be flagged a lot, and `nl2sh_alfa` AUROC falls from 0.987 to 0.909. Among AI harnesses, leaving out `terminus-2` lowers its detection at the alert threshold from 88.2% to 75.6%, and `claude-code` from 93.8% to 86.7%; the others stay at 86% or more. The leave-one-out audit uses the TF-IDF model; the same audit has not been run on DistilBERT.

The window model was not evaluated on a matched subset (`results.csv` has no windows `test_matched` rows).

**Previous release.** `authorship-20261024-131347` is still pinned in `RELEASES` and can be pulled (`just models-pull authorship-20261024-131347`, or `just authorship-predict --run authorship-20261024-131347`). It was trained on older data, with masks that have no left boundary, and its headline test AUROC is 0.998 on commands. Its eval_only held AI rows only, so its numbers are not comparable with eval_only here. Its tables were scrubbed when they were built, but its `config.json` predates the `SCRUBBER_VERSION` key, so `Predictor` takes the version from its `RELEASES` entry and scrubs input as for the default release; that record holds by equivalence (the rules changed after its tag, with no difference on the training texts).

## Same-task score

Every source has one label, so a model can earn the test AUROC by recognising the source (see [What the scores measure](#task-and-labels)). The same-task score compares commands that a person and agents wrote for the same task. In its Terminal-Bench family both sources are unseen, so the model cannot score by recognising a training source. Each task still pairs one human source with one agent source.

Tasks come in two families (table below), each a human source and the agent sources that worked on the same tasks.

1. For each task, take its human and AI rows from test and eval_only, never from train or dev. Keep only the tasks that have both.
2. Within each task, compute the AUROC: the chance that a random AI row of the task scores above a random human row of the same task, ties counting half.
3. Average over tasks, each task weighted equally so that a few large tasks don't dominate. The 95% interval comes from resampling tasks (`N_BOOT` = 1,000 draws).
4. Leave a family's AUROC columns empty below 5 tasks, and those of the `all` row (the mean over the tasks of both families together) below 20. Counts and flag shares are always filled.

The audit's `same_task` section computes this from a run's saved predictions, for every model:

| Family | Human rows | AI rows | One task is | Sources in training |
|---|---|---|---|---|
| `terminalbench` | `terminalbench_oracles` (reference solution scripts written by people) | `terminalbench2_trajectories` (agent runs) | a Terminal-Bench task | No: both are eval_only |
| `basharena` | `stackexchange_seed_answers` (Stack Exchange answers) | `monitoringbench`, `labeled_bashbench` (agent runs) | a BashArena task, built from one Stack Exchange question | Yes, but the rows of these questions are held out |

The `terminalbench` family is the one to read: the model was trained on neither side of it. `basharena` runs the same procedure on sources the model was trained on, for contrast.

- **Each distinct text counts once.** The rows are the run's views (`commands.parquet`, `windows.parquet`), which keep each distinct cleaned text once per split and label. So, per label, a text found in several tasks counts in at most one of them, and in none if it is also in train or was kept under another source. Agents often run the same command many times; **Counting repeats** below gives the score with repeats counted.
- **The columns.** `group_mean` (with `group_mean_lo`, `group_mean_hi`) is the mean over tasks and its interval, and `groups` the number of tasks. `pooled` is the AUROC over all same-task pairs together, so tasks with more pairs weigh more. `vs_length` and `vs_tfidf` are the model's mean minus the length probe's and minus TF-IDF's, on the same tasks and the same resamples. `human_flagged@fpr` and `ai_flagged@fpr` are the shares of human and AI rows at or above the [alert threshold](#thresholds).
- **Matching rows to tasks.** A row's `group` names its task with a namespace prefix (`<namespace>:<task>`). The prefix is dropped before matching, because this release files the oracle scripts and the agent runs of a Terminal-Bench task under different namespaces.

To compute it for a downloaded release, see [training.md § Rebuilding views](training.md#rebuilding-views-for-an-existing-run).

Released run, mean over tasks with 95% intervals. Commands:

| Family | Tasks | Human / AI commands | DistilBERT | TF-IDF | Length only | DistilBERT − length | DistilBERT − TF-IDF |
|---|---|---|---|---|---|---|---|
| `terminalbench` (sources unseen) | 88 | 750 / 234,058 | 0.598 [0.550, 0.644] | 0.626 [0.586, 0.669] | 0.495 [0.443, 0.541] | +0.103 [0.060, 0.147] | −0.028 [−0.069, 0.009] |
| `basharena` (sources trained on) | 19 | 73 / 3,759 | 0.996 [0.991, 1.000] | 0.982 [0.958, 0.999] | 0.655 [0.524, 0.775] | +0.341 [0.222, 0.472] | +0.015 [0.000, 0.033] |

Windows (up to 20 consecutive commands scored as one input; see [Input units](#input-units)):

| Family | Tasks | Human / AI windows | DistilBERT | TF-IDF | Length only | DistilBERT − length | DistilBERT − TF-IDF |
|---|---|---|---|---|---|---|---|
| `terminalbench` (sources unseen) | 69 | 99 / 28,928 | 0.558 [0.490, 0.624] | 0.675 [0.615, 0.733] | 0.585 [0.521, 0.643] | −0.027 [−0.106, 0.046] | −0.117 [−0.177, −0.059] |
| `basharena` (sources trained on) | 13 | 15 / 124 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.778 [0.620, 0.921] | +0.222 [0.079, 0.380] | 0.000 [0.000, 0.000] |

How to read it:

- **On sources it never saw, the model is weak.** With the task held fixed, DistilBERT ranks an agent's command above the person's 60% of the time, averaged over tasks, against 99.8% on test. On commands it beats length (+0.10) and is within noise of TF-IDF. On windows it does not beat length, and TF-IDF beats it (−0.117 [−0.177, −0.059]). That is one training run, but retraining with the same settings (the model card's "Reproduced by" row) moved the eval_only AUROC by only about 0.03, a quarter of that 0.117 gap.
- **Counting repeats.** With each agent command counted as often as it ran (human texts still once each), DistilBERT's Terminal-Bench value on commands falls to 0.528 [0.482, 0.575]. TF-IDF, counted the same way, scores 0.610, and the paired difference is −0.082 [−0.121, −0.042]; length falls to 0.378. This was a one-off computation for this release, not part of the audit:
  - each saved score was given to every occurrence of its text in these tasks, with 10,000 task resamples;
  - it covers the 89.7% of the agents' commands, as run, whose text has a Terminal-Bench row in the views (the rest are also in train or were kept under another eval_only source);
  - it spans the same 88 tasks.
- **On sources it was trained on.** With the questions held out but their sources seen in training (`basharena`), DistilBERT scores 0.996. The two families differ in more than training exposure (solution scripts against forum answers, other tasks and harnesses), so the gap does not measure source recognition alone. It is the pattern a model that recognises its training sources would show.
- **Flag rates.** At the alert threshold DistilBERT flags 0.9% of test humans' commands (0.0% of windows), 56.9% of the oracle scripts' commands on these Terminal-Bench tasks (91.9% of windows) and 84.8% of the agents' commands (93.6%). The flag rate moves more with the source than with the author. The 56.9% is over the 750 oracle commands in these 88 tasks; the 63.7% under Headline metrics is over all 1,830 eval_only oracle commands.
- **Few humans per task.** Of the 88 command tasks, 23 hold one human command and 42 hold five or more; 55 of the 69 window tasks hold one human window. In the pooled AUROC each task weighs its agent commands times its human commands. The 42 tasks with five or more human commands carry 92% of that weight. The 23 one-human tasks carry under 2%, and DistilBERT averages 0.40 on them. Pooled, DistilBERT reaches 0.729 on commands, but length rises too, to 0.677, so most of that rise is not specific to DistilBERT.
- **The `all` row.** `same_task.csv` also has an `all` row per model: the mean over the 107 tasks of both families together (commands, DistilBERT: 0.669 [0.620, 0.716]). It mixes in a family whose sources were trained on, so for this release read the `terminalbench` row.

## Limitations

- **Source and topic confound.** Each source has one label. The human data is cyber-security training sessions, NL2Bash one-liners and Stack Exchange answers, while the AI data is mostly coding and terminal-task agents. A model can score well by recognising the source or topic instead of the author. Only the matched subsets (commands) and the same-task families (commands and windows) hold the topic roughly constant, and each still pairs one human corpus with one containerised agent source. The window scores are especially exposed. With the task held constant and both sources unseen, DistilBERT's AUROC is 0.598 on commands and 0.558 on windows, each distinct text counted once (see [Same-task score](#same-task-score)).
- **Length.** AI commands are longer. Length alone reaches AUROC 0.813 on test commands (0.885 on test windows). The 300-character cut shortens 23.8% of AI and 4.6% of human commands (rows of `commands.parquet` whose cleaned text differs from the same text cleaned without a limit; `truncate` cuts back to whitespace, so few cut texts are exactly 300 long: 2.7% and 0.6%). By source it ranges from under 3% (`dcagent_nl2bash_traces`, `dataclaw_claude_code`) to 45% (`kwai_klear_swesmith`) and 50% (`scopejudge`) of AI commands, and is 20% of `stackexchange_seed_answers` and 15% of `terminalbench_oracles` commands but under 1% of the other human sources. So for long commands the model sees a prefix, and whether a command was cut is itself correlated with the label. The previous release's views are not kept, so it has not been recounted. On the matched subset, length drops to 0.653.
- **The `<SANDBOX>` token.** Masking removes the sandbox paths but leaves its own trace. 46.6% of AI and 2.4% of human commands contain `<SANDBOX>` (the previous release had 41.2% and 1.4%). The `sandbox` probe alone reaches AUROC 0.730 on test commands (0.758 on matched). Your own commands with `/app`, `/workspace` or `/testbed` paths are masked too, which pushes them towards AI. The masks of this release have a left boundary (`(?<![\w.~-])`), so ordinary paths such as `src/app/main.py`, `~/workspace` and `build/output` are not masked. Paths right under a home directory are, because scrubbing replaces the user name with a placeholder that ends in `>`: `/home/alice/workspace` becomes `/home/<REDACTED:home_user><SANDBOX>`; `${HOME}/app` is masked too. A fix needs a new mask version and a retrain. The previous release, `authorship-20261024-131347`, has no left boundary, and there those become `src<SANDBOX>/main.py`, `~<SANDBOX>` and `build<SANDBOX>`.
- **Digit masking.** Every digit run becomes `0`, so versions, ports, IPs, PIDs and `2>&1` are indistinguishable (`0>&0`). 70.1% of AI and 52.6% of human commands contain a masked digit (the previous release had 68% and 50%).
- **Short commands.** `ls`, `cd ..` and `ifconfig` carry almost no authorship signal. Texts that occur under both labels in train are removed from training. The most confident human-as-AI errors in `audit/errors.csv` include `apt-cache show curl`, `ls -la`, `/opt/level-0` and `cat /var/log/messages`.
- **Few human windows.** There are 184 human windows in dev and 378 in test (and 263 in eval_only), from 4 sources and 78 linked components in test. 2,622 human windows in total, including train. Window metrics and thresholds rest on very few humans and very few independent sessions.
- **The session score uses command thresholds.** The session row is the mean of the command log-odds, judged against the command alert and balanced thresholds, which were tuned for single commands. Its error rates have not been measured for the DistilBERT model.
- **Little unseen-human data.** The only human eval_only source is `terminalbench_oracles` (`lastraj_v3` was not built), and the model flags 63.7% of its commands and 89.0% of its windows as AI at the alert threshold. How well the model generalises to unseen humans is therefore poor on the one case measured, and untested elsewhere. The leave-one-out audit points the same way (`stackexchange_seed_answers` and `nl2sh_alfa` flagged at 33% and 40% when left out). The FPR on test, 0.9% of commands, holds only for humans like the training sources.
- **Probabilities are not calibrated.** `P(AI)` = 0.9 can still be a human, and the thresholds sit near 1 (alert: commands 0.9992, windows 0.9982) or near 0 (balanced: 0.0016 and 0.0018). Fine-tuning was class-balanced (10:1 sampling plus class weights), so the 122:1 ratio of AI to human commands in dev isn't the cause. Use the `alert` and `balanced` thresholds, and expect different error rates on a real host's mix of humans and agents.

## Known issues, fixed at the next retrain

The published model carries these. Each fix changes its views, split, thresholds or scrubbing, so it waits for the next retrain instead of changing this release.

- **The split is not the Lab's.** Sides come from this pipeline's own hash, not the shared split file; 67% of sessions agree with the Lab's v1 split (see [Data](#data)). Effect: test numbers are not comparable with results on the Lab's split.
- **Capping before linking.** `MAX_AI_TRAJECTORIES` is applied before sessions are linked, so which sessions are kept decides component names and sides. Effect: the split depends on the cap; no reported number is wrong for this run, but a run with another cap has another split.
- **eval_only sources are capped.** `terminalbench2_trajectories` is scored on 20,000 of its 28,013 AI trajectories (see [Data](#data)). Effect: its eval_only figures come from a sample. On synthetic tables the cap can also move sessions linked to an eval_only source into train and dev.
- **`lastraj_v3` was not built.** 7,186 LinuxArena AI sessions linked to it stayed in train (5,276) and dev (1,910) instead of test (see [Data](#data)). Effect: no number changes, but there is no LinuxArena human test.
- **Held-out deduplication.** Within a split a text is kept once per label, and a dev, test or eval_only text that is also in train (under either label) is dropped: 40,849 held-out commands. 816 train commands whose text occurs under both labels are dropped from train. Effect: held-out metrics are over texts unseen in training, and rows are not weighted by how often a command is typed.
- **Per-source credit.** A text found in several sources is kept under the alphabetically first one (see [Data](#data)). Effect: per-source rows of `results.csv` and the leave-one-out audit leave such texts out of the later sources.
- **Row filters.** `read_raw` filters only on `entered`, `canary`, `is_input` and `key_press`, so each `stackexchange_seed_answers` code block is one human command (see [Data](#data)). Effect: that source's human rows are longer and more multi-line than what serving scores.
- **`terminalbench_oracles` is outside the `terminalbench` namespace** (`data.namespaces`). Effect: none on this split, where all 1,450 `terminal_wrench` runs that share a group with an oracle script also share its task text and so go to test; the protection rests on that wording staying identical.
- **Thresholds from float32 scores.** `t_fpr` is chosen on the float32 softmax. If more than 1% of dev humans tie at exactly 1.0 the threshold becomes infinite and the alert never fires; `evaluate()` now warns. Effect: none on this release (its thresholds are finite).
- **Scrubber limits.** `SCRUBBER_VERSION` `scrub-1d306be4c3ac` misses some secret shapes, keeps the tail of a secret containing a space, `$` or `@`, rewrites some ordinary text and is not fully idempotent (the list is in `src/rogue_data/scrub.py`). Effect: the training text keeps those secrets as typed, and the same rules run when scoring.
- **One training run.** Two runs on the same views and seed differ by 0.03 on the eval_only AUROC, about DistilBERT's lead over TF-IDF there. Effect: model comparisons on eval_only are within noise; the retrain should run three seeds.
- **The `<SANDBOX>` mask after a placeholder.** See the `<SANDBOX>` token above. Effect: home-directory paths are masked as sandbox paths.

## References

- Liu, Buford. *Anomaly Detection of Command Shell Sessions based on DistilBERT: Unsupervised and Supervised Approaches.* 2023. [arXiv:2310.13247](https://arxiv.org/abs/2310.13247)
- Sanh, Debut, Chaumond, Wolf. *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.* 2019. [arXiv:1910.01108](https://arxiv.org/abs/1910.01108)
- Tunstall et al. *Efficient Few-Shot Learning Without Prompts* (SetFit). 2022. [arXiv:2209.11055](https://arxiv.org/abs/2209.11055)
