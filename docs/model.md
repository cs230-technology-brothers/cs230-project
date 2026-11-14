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
    BB --> H2["Head: author label<br/>human / AI<br/>(distilbert.toml, released)"]
```

| | Liu & Buford replication (01) | Authorship (02, released run) |
|---|---|---|
| Label | Keyword count, 0 vs ≥ 3 | `author`: 0 = human, 1 = AI |
| Rows | All `use=train` sources | Rows with `author` human or ai; `eval_only` sources only scored, never trained on |
| Units | 20-command windows | Single commands **and** 20-command windows, as two separate models |
| Cleaning | Digits → `0`, truncation | The same, plus masks for agent giveaways (sandbox paths → `<SANDBOX>`, harness-only commands dropped) |
| Split | 90:10 by `group` | 80/10/10 train/dev/test over linked components (shared group, task, one-command text or SWE instance) |
| Deduplication | Test windows whose text is in train are dropped | Duplicates within a split, train texts found under both labels, and held-out texts that are in train are all dropped |
| Class balance | Balanced few-shot samples | All human train rows plus at most 10 AI rows per human row, with a class-weighted loss |
| Backbone | DistilBERT pretrained from scratch with MLM | `distilbert-base-cased` from the hub (from scratch is an option) |
| Classifier | Few-shot LR / fine-tuning / SetFit | Full fine-tuning (SetFit on windows is an option, §9) |
| Baselines | Logistic regression on embeddings | Length and other one-feature probes, character n-gram TF-IDF + logistic regression |
| Metrics | Precision, recall, F1 | AUROC, AP, macro F1, TPR and FPR at a dev threshold for 1% human FPR |

## Input units

| Unit | Model | What it is | Limits |
|---|---|---|---|
| command | `commands__distilbert_distilbert-base-cased` | One cleaned command | ≤ `MAX_CMD_CHARS` = 300 characters, then ≤ 256 tokens |
| window | `windows__distilbert_distilbert-base-cased` | Up to `WINDOW` = 20 consecutive cleaned commands of one trajectory, joined by newlines. Windows don't overlap (commands 1–20, 21–40, ...), and a window needs at least 2 commands. | ≤ `MAX_WINDOW_CHARS` = 600 characters, then ≤ 256 tokens |
| session | none (derived) | The mean of the command model's log-odds over all kept commands, turned back into a probability | Judged by the **command** thresholds |

The window limit of 600 characters fills up fast. A window of long agent commands loses most of its 20 commands to the cut.

The session score is computed at inference time only (`Predictor.predict`, and `replay()` in notebook 04). It was never trained or calibrated as its own unit. The audit's `session_length` section measures the same mean log-odds aggregation for TF-IDF scores against the number of commands seen.

## Cleaning

Training (the `views` stage, `rogue_authorship.views`) and inference (`Predictor`) both clean text with `rogue_authorship.text.clean(command, config)`:

1. **Masks** from the run's `config["masks"]`, applied in order. A `null` replacement drops the whole command.
2. **Normalize**: strip whitespace and replace every digit run with `0`.
3. **Truncate** to `MAX_CMD_CHARS`, cutting back to the last whitespace so that a cut word does not become a new token. If there is no whitespace, the cut is hard.

Masks in the released run (`config.json`):

| # | Pattern | Replacement | Why |
|---|---|---|---|
| m0 | `/home/nonroot/testbed\b` | `<SANDBOX>` | jetbrains_swesmith checkout (runs before m1 so m1 doesn't take its tail) |
| m1 | `/testbed\b`, `/workspace\b`, `/app/<8+ hex>`, `/tmp/tmp<8 chars>` | `<SANDBOX>` | SWE harness sandboxes and temp dirs |
| m2 | `/app\b(?![.\-])` | `<SANDBOX>` | Task dir of Terminus, LinuxArena, BashArena and TermGrade containers |
| m3 | `/output(?:/command_capture\.txt)?\b` | `<SANDBOX>` | Capture file that every dcagent task asks for |
| m4 | `\b(?:MINI_SWE_AGENT\|COMPLETE_TASK_AND_SUBMIT)_FINAL_OUTPUT\b` | drop | mini-swe-agent submit call |
| m5 | `^\s*[CM]-[A-Za-z\\]\s*$` | drop | Bare tmux key names (`C-c`, `C-d`) sent by Terminus |

Masks run before digits are normalized, so `/app/<hex>` still matches.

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
| commands | 0.996406 | 0.045353 |
| windows | 0.068537 | 0.000744 |

What these values mean in practice:

- The thresholds belong to one unit and one run. Don't compare a command P(AI) with a window threshold, and don't reuse thresholds across runs.
- The scores are not calibrated (see Limitations). The command alert threshold sits near 1, and the window thresholds sit near 0. Fine-tuning was class-balanced, so the class ratio (about 52 to 1 for commands, 74 to 1 for windows) doesn't explain this.
- "1% FPR" is a target on dev. On test, the alert threshold flags 1.4% of human commands and 1.4% of human windows. Dev has only 1,656 human commands and 112 human windows, so the window alert threshold rests on about one human window.
- Balanced flags many more humans. On test commands at the balanced threshold, 8.7% of `nl2bash`, 11.5% of `kypo_process_mining` and 6.2% of `muni_kypo_commands` rows are flagged.

## Data

All units come from the raw table (`src/rogue_data/schema.py`), one row per command. The run used every built source with `author` human or ai, except the `BASELINE` sources `autoshell_v2` and `sead_sft`. Keystrokes that never ran (`extra.entered == false`) and canary-writing commands (`extra.canary == true`) are left out. See [data/SOURCES.md](../data/SOURCES.md) for each source's license and caveats.

Commands per source after cleaning and deduplication, all splits (from `report_figures/stats.md` in the workspace):

| Role | Sources (commands) |
|---|---|
| Human sessions (cyber-security exercises) | `muni_kypo_commands` (3,858), `kypo_process_mining` (1,895), `edurange_fie2024` (532) |
| Human one-liners (NL → bash corpora) | `nl2bash` (10,276), `nl2sh_alfa` (471) |
| AI, train/dev/test | `nemotron_terminal_corpus` (147,841), `termgrade` (127,183), `open_swe_traces` (117,957), `kwai_klear_swesmith` (116,410), `litecoder_terminal_sft` (89,738), `dcagent_nl2bash_traces` (81,930), `monitoringbench` (40,096), `linuxarena_eval_aware` (24,402), `linuxarena_public` (15,167), `terminal_wrench` (14,361), `jetbrains_swesmith` (9,876), `labeled_bashbench` (3,233) |
| AI, eval_only (never trained or tuned on) | `terminalbench2_trajectories` (80,359), `dataclaw_claude_code` (12,413), `scopejudge` (3,519) |

`lastraj_v3` (human LinuxArena red-team runs) is in the run's `EVAL_ONLY` list but was not built when the run was trained, so it is absent. As a result, eval_only holds AI rows only, and eval_only metrics use the **test** humans as negatives. The window-level matched subset (`lastraj_v3` vs `linuxarena_*`) is empty for the same reason.

Rows per split:

| Unit | Split | Human | AI | AI per human |
|---|---|---|---|---|
| commands | train | 13,369 | 622,863 | 46.6 |
| commands | dev | 1,656 | 84,307 | 50.9 |
| commands | test | 2,007 | 81,024 | 40.4 |
| commands | eval_only | 0 | 96,291 | |
| windows | train | 987 | 70,493 | 71.4 |
| windows | dev | 112 | 9,571 | 85.5 |
| windows | test | 287 | 9,575 | 33.4 |
| windows | eval_only | 0 | 12,283 | |

`nl2bash` and `nl2sh_alfa` are one command per "trajectory", so they appear only at the command level. Every human window comes from the three cyber-security exercise sources.

**Matched subset (`test_matched`).** Human `nl2bash` / `nl2sh_alfa` against AI `dcagent_nl2bash_traces`: agents solving tasks rewritten from NL2Bash. The topic is roughly held constant, but source and harness are not (the `sandbox` probe alone reaches AUROC 0.757 here, against 0.707 on full test): 1,056 human and 7,744 AI test commands.

## Model card: `authorship-20261024-131347`

| | |
|---|---|
| Release tag | `authorship-20261024-131347` (the default, `DEFAULT_RELEASE` in `src/rogue_authorship/release.py`) |
| Run dir | `runs/authorship/20261024-131347/` |
| Trained at | git `8591059` (data code only: notebook 02 and `rogue_authorship` were uncommitted), seed 0 |
| Base model | `distilbert-base-cased` (Hugging Face hub, with its tokenizer; no MLM pretraining of our own) |
| Models | `commands__distilbert_distilbert-base-cased`, `windows__distilbert_distilbert-base-cased`; TF-IDF baselines `tfidf_commands.joblib`, `tfidf_windows.joblib` |
| Output | 2 logits (human, AI); P(AI) = softmax of the AI logit |
| Intended use | Research: a signal for whether shell activity on a host comes from an AI agent. Not a basis for decisions about individual people. |

**Fine-tuning hyperparameters** (`config.json`):

| Setting | Value |
|---|---|
| `MAX_LEN` | 256 tokens |
| `FINETUNE_EPOCHS` / `FINETUNE_BATCH_SIZE` / `FINETUNE_LR` | 3 / 64 / 5e-5 |
| `FINETUNE_WARMUP` / `WEIGHT_DECAY` | 0.06 of steps / 0.01 |
| `AI_PER_HUMAN` | 10 (train sample: 13,369 + 133,690 commands; 987 + 9,870 windows) |
| Loss | Cross-entropy weighted inversely to class frequency in the sample |
| Precision | bf16 |
| Model selection | Epoch with the best dev AUROC |
| `WINDOW` / `MAX_CMD_CHARS` / `MAX_WINDOW_CHARS` | 20 / 300 / 600 |
| Split | `SALT` 0, `FRACTIONS` 0.8 / 0.1 / 0.1 |
| `MAX_FPR` | 0.01 |
| TF-IDF | Hashed `char_wb` n-grams (1, 5), 2^21 features, case kept, sublinear TF, class-balanced logistic regression |

Dev AUROC per epoch: commands 0.9977, 0.9983, 0.9983 (2,298 steps per epoch). Windows 0.9999, 1.0000, 1.0000 (170 steps per epoch).

**Headline metrics.** AUROC and macro F1 (at balanced) treat AI as the positive class. TPR and FPR are at the alert threshold. All thresholds come from dev.

*Commands, test* (2,007 human, 81,024 AI):

| Model | AUROC | macro F1 | TPR @ alert | FPR @ alert |
|---|---|---|---|---|
| DistilBERT | **0.998** | **0.930** | **0.975** | 0.014 |
| TF-IDF | 0.996 | 0.911 | 0.963 | 0.012 |
| Length only | 0.836 | 0.636 | 0.345 | 0.014 |

*Commands, test_matched* (1,056 human, 7,744 AI):

| Model | AUROC | macro F1 | TPR @ alert | FPR @ alert |
|---|---|---|---|---|
| DistilBERT | **0.993** | **0.932** | **0.913** | 0.011 |
| TF-IDF | 0.987 | 0.911 | 0.876 | 0.008 |
| Length only | 0.653 | 0.523 | 0.129 | 0.018 |

*Commands, eval_only* (96,291 unseen AI; negatives are the 2,007 test humans):

| Model | AUROC | macro F1 | AI flagged @ alert | FPR @ alert |
|---|---|---|---|---|
| DistilBERT | **0.992** | 0.815 | **0.916** | 0.014 |
| TF-IDF | 0.991 | **0.860** | 0.879 | 0.012 |
| Length only | 0.824 | 0.596 | 0.363 | 0.014 |

*Windows, test* (287 human, 9,575 AI) and *eval_only* (12,283 AI against the test humans):

| Model | Test AUROC | Test macro F1 | Test TPR @ alert | Test FPR @ alert | eval_only AUROC | eval_only flagged @ alert |
|---|---|---|---|---|---|---|
| DistilBERT | 1.000 | 0.993 | 0.999 | 0.014 | 0.999 | 0.990 |
| TF-IDF | 1.000 | 0.994 | 1.000 | 0.024 | 1.000 | 0.999 |
| Length only | 0.909 | 0.644 | 0.172 | 0.014 | 0.909 | 0.180 |

Per eval_only source, DistilBERT flags this share of commands at the alert threshold: `terminalbench2_trajectories` 0.905, `dataclaw_claude_code` 0.969, `scopejudge` 0.980.

How to read the numbers:

- At the command level, DistilBERT beats TF-IDF modestly, mostly in how many AI commands it catches at the alert threshold (0.913 vs 0.876 on the matched subset).
- Window scores near 1.000 mostly reflect topic and source: every human window comes from a cyber-security exercise, and nearly every AI window from a coding or terminal task. Don't read them as "windows solve authorship".
- The full table, including per-source rows and the one-feature probes (`sandbox`, `heredoc`, `comment`, `lines`), is in the run's `results.csv`. The release notes (`runs/releases/authorship-20261024-131347.notes.md`) give 4-decimal values.

This run has no SetFit results and no shortcut-audit outputs (02 §9–§10). Its window model was not evaluated on a matched subset.

## Limitations

- **Source and topic confound.** Each source has one label. The human data is cyber-security training sessions and NL2Bash one-liners, while the AI data is mostly coding and terminal-task agents. A model can score well by recognising the source or topic instead of the author. Only the matched subset (commands) holds the topic roughly constant, and it still pairs one human corpus with one containerised agent source. The window scores are especially exposed.
- **Length.** AI commands are longer. Length alone reaches AUROC 0.836 on test commands, and 15.5% of AI commands hit the 300-character cut, against 0.1% of human ones. On the matched subset, length drops to 0.653.
- **The `<SANDBOX>` token.** Masking removes the sandbox paths but leaves its own trace: `<SANDBOX>` appears in 41.2% of AI commands and 1.4% of human ones, almost all of those in `nl2sh_alfa`. The `sandbox` probe alone reaches AUROC 0.707 on test commands. Your own commands with `/app`, `/workspace` or `/testbed` paths are masked too, which pushes them towards AI. This release's masks also have no left boundary, so ordinary paths are masked as well: `src/app/main.py` becomes `src<SANDBOX>/main.py`, `~/workspace` becomes `~<SANDBOX>` and `build/output` becomes `build<SANDBOX>`. Notebook 02 has a lookbehind for the next run.
- **Digit masking.** Every digit run becomes `0`, so versions, ports, IPs, PIDs and `2>&1` are indistinguishable (`0>&0`). 68% of AI commands and 50% of human commands contain a masked digit.
- **Short commands.** `ls`, `cd ..` and `ifconfig` carry almost no authorship signal. Texts that occur under both labels in train are removed from training, and the most confident AI-as-human errors on dev and test include `ifconfig` and `ping 0.0.0.0 -c 0`.
- **Few human windows.** There are 1,386 human windows in total, 112 in dev and 287 in test, from 3 sources. Window metrics and thresholds rest on very few humans and very few independent sessions.
- **The session score uses command thresholds.** The session row is the mean of the command log-odds, judged against the command alert and balanced thresholds, which were tuned for single commands. Its error rates have not been measured for the DistilBERT model.
- **No human eval_only data.** `lastraj_v3` was not built for this run, so how well the model generalises to unseen *humans* is untested. The FPR is measured only on the test humans of the training sources.
- **Probabilities are not calibrated.** `P(AI)` = 0.9 can still be a human, and the thresholds sit near 1 (commands alert 0.996) or near 0 (windows balanced 0.0007). Fine-tuning was class-balanced (10:1 sampling plus class weights), so the 52:1 ratio in the data isn't the cause. Use the `alert` and `balanced` thresholds, and expect different error rates on a real host's mix of humans and agents.

## References

- Liu, Buford. *Anomaly Detection of Command Shell Sessions based on DistilBERT: Unsupervised and Supervised Approaches.* 2023. [arXiv:2310.13247](https://arxiv.org/abs/2310.13247)
- Sanh, Debut, Chaumond, Wolf. *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.* 2019. [arXiv:1910.01108](https://arxiv.org/abs/1910.01108)
- Tunstall et al. *Efficient Few-Shot Learning Without Prompts* (SetFit). 2022. [arXiv:2209.11055](https://arxiv.org/abs/2209.11055)
