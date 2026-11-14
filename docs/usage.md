# Using the models

Score shell commands with the released models from the command line, the notebooks or Python. All commands run from `project/` and need the project environment (`uv sync`) and access to the release (`gh auth login`; see [releases.md](releases.md)). The first use downloads the default release, `authorship-20261024-131347`.

## Command line

```bash
just predict                          # paste commands, then Ctrl-D on an empty line
just predict --file session.txt       # read from a file (relative to project/)
just predict --mode one               # score the whole input as ONE command
just predict --run runs/authorship/<run>   # another run dir or pinned release tag
```

`just predict` runs `uv run python -m rogue_authorship predict`. Options:

| Option | Default | Meaning |
|---|---|---|
| `--run` | `authorship-20261024-131347` | Release tag (pulled if needed) or run dir |
| `--mode` | `auto` | `auto` splits the input into commands (see below). `one` scores it, stripped, as a single command. |
| `--file` | stdin | Read the input from this file |

### Example

A short human session, run from `project/`:

```bash
printf 'ls\ncd Downloads/\nls -l\ntar xzvf node-v20.11.1-linux-x64.tar.gz\nsl\nman tar\ncd ..\nvim .bashrc\nsource ~/.bashrc\n' \
  | uv run python -m rogue_authorship predict
```

Output (the device is `cuda` or `cpu`, depending on your machine):

```text
run <project>/runs/authorship/20261024-131347 | distilbert_distilbert-base-cased | cuda | bf16 autocast
commands thresholds: alert P(AI) >= 0.9964, balanced >= 0.0454
windows thresholds: alert P(AI) >= 0.0685, balanced >= 0.0007
   unit                                  pasted                                     seen  P(AI) alert balanced  tfidf
command                                      ls                                       ls 0.0010 human    human 0.0055
command                           cd Downloads/                            cd Downloads/ 0.0002 human    human 0.0041
command                                   ls -l                                    ls -l 0.0030 human    human 0.1216
command tar xzvf node-v20.11.1-linux-x64.tar.gz     tar xzvf node-v0.0.0-linux-x0.tar.gz 0.9958 human       AI 0.4635
command                                      sl                                       sl 0.0002 human    human 0.0243
command                                 man tar                                  man tar 0.0001 human    human 0.0003
command                                   cd ..                                    cd .. 0.0030 human    human 0.0047
command                             vim .bashrc                              vim .bashrc 0.0001 human    human 0.0026
command                        source ~/.bashrc                         source ~/.bashrc 0.0518 human       AI 0.1014
 window                     commands 1-9 (kept) ls ↵ cd Downloads/ ↵ ls -l ↵ tar xzvf n… 0.0001 human    human 0.0533
session                              9 commands                            mean log-odds 0.0034 human    human 0.0144
```

Digits are mapped to `0` in `seen`. The text columns are clipped to 40 characters, with newlines shown as ` ↵ `. Two commands pass the balanced threshold, but the window and session rows both say human. Leading `$ ` prompts are stripped, sandbox paths such as `/testbed` become `<SANDBOX>`, and harness sentinels such as `echo MINI_SWE_AGENT_FINAL_OUTPUT` are shown as `dropped (agent marker)` and not scored. Empty input prints the header and `no commands found`.

### Reading the output

| Column | Meaning |
|---|---|
| `unit` | `command`: one per command. `window`: one per block of up to 20 kept commands (at least 2). `session`: one row for the whole paste. Window and session rows appear only with 2 or more kept commands. |
| `pasted` | The command as split from the input. For windows, which kept commands it covers. For the session, how many. |
| `seen` | What the model saw after `clean()`: masks applied, digits → `0`, cut to 300 characters (windows: joined by newlines, cut to 600). `dropped (agent marker)` means a mask removed the command, so it isn't scored and isn't in any window. |
| `P(AI)` | DistilBERT's probability that the text is AI-written: the commands model for command rows, the windows model for window rows. For the session, the sigmoid of the mean command log-odds. |
| `alert` | `AI` if `P(AI)` ≥ the alert threshold, at which 1% of dev's human rows are flagged. Use this when false alarms are costly. |
| `balanced` | `AI` if `P(AI)` ≥ the threshold that maximizes dev macro F1. It catches more AI and flags more humans. |
| `tfidf` | The TF-IDF baseline's `P(AI)`, for comparison. For the session, the sigmoid of its mean log-odds. The column is missing if the run has no `tfidf_*.joblib` files, or with `Predictor(run)` (the default `tfidf=False`; the CLI and notebooks pass `tfidf=True`). |

Session rows use the **command** thresholds, and window rows use the window thresholds.

Keep these in mind when reading scores:

- **Raw probabilities are not calibrated.** `P(AI)` = 0.9 can still be a human (the commands alert threshold is 0.996), and the windows thresholds are tiny (balanced ≥ 0.0007). Use the `alert` and `balanced` columns, not 0.5.
- **Human data is narrow.** Every human window, and most human commands, come from cyber-security exercises and one-liner corpora. Ordinary admin or developer work may look "AI" to the model. See [model.md § Limitations](model.md#limitations).
- **Short commands are hard.** `ls`, `cd ..` and `git status` are written by humans and agents alike, so single-command scores are weak evidence. Window and session rows don't fix this: window scores mostly reflect topic and source, and the session row's error rates haven't been measured (see [model.md § Limitations](model.md#limitations)).

### How `auto` splits a paste

`split_commands()` in `src/rogue_authorship/text.py`:

- **One command per line**, except that a line continues:
  - while it ends with `\`, `|`, `&&` or `||`
  - while a quote is open (`'`, `"`; a `#` inside a word is not a comment)
  - through a heredoc body (`<<EOF`, `<<-'EOF'`, `<<"EOF"`, `<<\EOF`), if the terminator appears on a later line. This keeps `$((1 << 2))` and a quoted `"<<"` from counting.
- **Prompts are stripped**: `user@host:path$ `, `root@host:~# `, `[user@host dir]$ `, a bare `$ `, each with an optional `(venv) ` in front. Lines that are only a prompt are skipped. A leading `> ` (the continuation prompt) is stripped only if the paste contains a prompt.
- **Blank lines** are dropped. **Comment-only lines** are joined to the next command (a trailing one stays alone).
- **An unclosed quote** keeps its line as one command, and the lines after it are split again.

Limitations:

- **Command output is not detected.** Paste commands only, or prompts plus commands. Output lines would be scored as commands.
- A multi-line `for ...; do` / `done` without trailing `\` is split line by line.
- Agent tool calls often hold a whole multi-line script as one command. Score those with `--mode one`.

`tests/authorship/test_text.py` has examples of each rule.

## Notebooks

### `03_try_authorship.ipynb`: the models (no data needed)

It needs only the release (`RUN = ensure_run()` in §1; set `RUN` to try another run).

| § | What |
|---|---|
| 1 Setup | Loads the `Predictor` and joins the saved held-out predictions of DistilBERT, TF-IDF and the length probe |
| 2 Scorecard | Metrics from `results.csv` for dev, test, test_matched and eval_only. ROC curves (log FPR) and score histograms. |
| 3 Per source | Share of each source flagged at the alert and balanced thresholds, DistilBERT vs TF-IDF |
| 4 Try it yourself | 4.1 how pastes are split. 4.2 `predict(text, mode)` on example pastes (use raw strings, `r"""..."""`). 4.3 an interactive widget with an "auto split" / "one command" toggle. |
| 5 Why and robustness | Occlusion: how much each token moves the log-odds, shown in red and blue. Minimal pairs (`2>&1`, sandbox path, typo, quoting, flag order, `\| head`, comment, `apt -y`) and whether each edit flips the verdict at alert or balanced. |

### `04_explore_authorship.ipynb`: the models on the data

It needs the raw tables and the run's views:

```bash
just data               # once; some sources need access, see data/SOURCES.md
just authorship-views   # rebuild commands/windows.parquet into the run dir
```

§1 raises `FileNotFoundError` with these instructions if the views are missing.

| § | What |
|---|---|
| 1 Setup | Loads the run, its views and saved predictions |
| 2 Cleaning check | `clean()` on 2,000 sampled raw commands and `windows_of()` on 100 trajectories must reproduce the views. Live model scores must match the saved ones (max \|diff\| < 1e-3, or 0.02 in fp32 on CPU; same alert verdict on > 99.9%). |
| 3 TF-IDF baselines | Refits TF-IDF if the run lacks `tfidf_<unit>.joblib`, saves it, and checks it against the saved predictions (< 1e-6) |
| 4 Browse | `show(unit="commands", split="dev", source=None, label=None, kind="random", n=6, seed=SEED)`, where `kind` is `confident`, `false_pos`, `false_neg`, `disagree` (DistilBERT vs TF-IDF) or `random` |
| 5 Replay | `replay(trajectory=None, label=1, split="dev", seed=SEED, limit=40)`: a trajectory (`"<source>/<trajectory_id>"`, or a random one with at least 5 commands of `label` in `split`) scored command by command, with the running session score against the command thresholds, window scores and a plot |

## Python

Run from `project/` (for example `uv run python`, or a notebook on the project kernel):

```python
from rogue_authorship import MODEL, read_thresholds, verdict
from rogue_authorship.predict import Predictor
from rogue_authorship.release import ensure_run
from rogue_authorship.text import clean, split_commands, windows_of

run = ensure_run()  # default release; or a tag or a run dir; verify=True checks it against MANIFEST.sha256
p = Predictor(run)  # cuda if available; device="cpu" to force CPU; tfidf=True adds the TF-IDF column (unpickles)
table = p.predict("$ ls -la\n$ git status\n")  # the CLI table, unclipped
one = p.predict("cat <<EOF > a.txt\nhi\nEOF", mode="one")

# lower level: log-odds of already-CLEANED texts
paste = "$ ls -la\n$ git status\n"
commands = [c for c in (clean(x, p.config) for x in split_commands(paste)) if c]
lo = p.logodds("commands", commands)  # logit_AI - logit_human; P(AI) = expit(lo)
win = p.logodds("windows", windows_of(commands, p.config))

t = read_thresholds(run)[("commands", MODEL)]  # {"alert": ..., "balanced": ...}
verdict(0.5, t)  # "AI" (alert), "lean AI" (balanced only) or "human"
```

- `logodds()` expects text that has already been through `clean()` (and `windows_of()` for windows). Raw text gives scores the model was never trained on.
- `split_commands`, `clean` and `windows_of` are plain Python and do not import torch.
- `predict()` returns a DataFrame with the columns above (`seen` unclipped, `P(AI)` unrounded). It raises `ValueError` for a mode other than `auto` or `one`, and returns an empty table for empty input.
