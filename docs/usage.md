# Using the models

Score shell commands with the released models from the command line, the notebooks or Python. All commands run from the repository root and need the project environment (`uv sync --group authorship`) and access to the release (`gh auth login`; see [releases.md](releases.md)). The first use downloads the default release, `authorship-20261127-135749`.

## Command line

```bash
just authorship-predict                               # paste commands, then Ctrl-D on an empty line
just authorship-predict --file session.txt            # read from a file (relative to the repository root)
just authorship-predict --mode one                    # score the whole input as ONE command
just authorship-predict --run runs/authorship/<run>   # another run dir or pinned release tag
just authorship-predict --tfidf                       # add the TF-IDF baseline's column (loads a pickle)
```

`just authorship-predict` runs `uv run --group authorship python -m rogue_authorship predict`. It refuses input over 1M characters (`MAX_PASTE_CHARS`) before it loads or downloads a model; split longer input. Options:

| Option | Default | Meaning |
|---|---|---|
| `--run` | `authorship-20261127-135749` | Release tag (pulled if needed) or run dir |
| `--mode` | `auto` | `auto` splits the input into commands (see below). `one` scores it, stripped, as a single command. |
| `--file` | stdin | Read the input from this file |
| `--tfidf` | off | Add the TF-IDF baseline's column. Its `tfidf_*.joblib` files are pickles, and the run dir is not checked against its release first, so use it only on runs you trust (see [releases.md](releases.md)). |

### Example

A short human session, run from the repository root:

```bash
printf 'ls\ncd Downloads/\nls -l\ntar xzvf node-v20.11.1-linux-x64.tar.gz\nsl\nman tar\ncd ..\nvim .bashrc\nsource ~/.bashrc\n' \
  | uv run --group authorship python -m rogue_authorship predict --tfidf
```

Output (the device is `cuda` or `cpu`, depending on your machine):

```text
run <project>/runs/authorship/20261127-135749 | distilbert_distilbert-base-cased | cuda | bf16 autocast
commands thresholds: alert P(AI) >= 0.9992, balanced >= 0.0016
windows thresholds: alert P(AI) >= 0.9982, balanced >= 0.0018
   unit                                  pasted                                     seen  P(AI) alert balanced  tfidf
command                                      ls                                       ls 0.0028 human       AI 0.0025
command                           cd Downloads/                            cd Downloads/ 0.0001 human    human 0.0005
command                                   ls -l                                    ls -l 0.0047 human       AI 0.1742
command tar xzvf node-v20.11.1-linux-x64.tar.gz     tar xzvf node-v0.0.0-linux-x0.tar.gz 0.9752 human       AI 0.5574
command                                      sl                                       sl 0.0050 human       AI 0.0088
command                                 man tar                                  man tar 0.0002 human    human 0.0000
command                                   cd ..                                    cd .. 0.0001 human    human 0.0000
command                             vim .bashrc                              vim .bashrc 0.0001 human    human 0.0018
command                        source ~/.bashrc                         source ~/.bashrc 0.0029 human       AI 0.2211
 window                     commands 1-9 (kept) ls ↵ cd Downloads/ ↵ ls -l ↵ tar xzvf n… 0.0002 human    human 0.0163
session                              9 commands                            mean log-odds 0.0022 human       AI 0.0028
```

Digits are mapped to `0` in `seen`. The text columns are clipped to 40 characters, with newlines shown as ` ↵ `. No row reaches the alert threshold. The balanced threshold is very low (0.0016), though: five of these human commands and the session row pass it, while the window row says human. Leading `$ ` prompts are stripped, sandbox paths such as `/testbed` become `<SANDBOX>`, and harness sentinels such as `echo MINI_SWE_AGENT_FINAL_OUTPUT` are shown as `dropped (agent marker)` and not scored. Empty input prints the header and `no commands found`.

### Reading the output

| Column | Meaning |
|---|---|
| `unit` | `command`: one per command. `window`: one per block of up to 20 kept commands (at least 2). `session`: one row for the whole paste. Window and session rows appear only with 2 or more kept commands. |
| `pasted` | The command as split from the input. For windows, which kept commands it covers. For the session, how many. |
| `seen` | What the model saw after `clean()`: masks applied, digits → `0`, cut to 300 characters (windows: joined by newlines, cut to 600). `dropped (agent marker)` means a mask removed the command, so it isn't scored and isn't in any window. |
| `P(AI)` | DistilBERT's probability that the text is AI-written: the commands model for command rows, the windows model for window rows. For the session, the sigmoid of the mean command log-odds. |
| `alert` | `AI` if `P(AI)` ≥ the alert threshold, at which 1% of dev's human rows are flagged. Use this when false alarms are costly. |
| `balanced` | `AI` if `P(AI)` ≥ the threshold that maximizes dev macro F1. It catches more AI and flags more humans. |
| `tfidf` | The TF-IDF baseline's `P(AI)`, for comparison. For the session, the sigmoid of its mean log-odds. The column is missing if the run has no `tfidf_*.joblib` files, or without `--tfidf` (`Predictor(run)` defaults to `tfidf=False`; notebook 02 passes `tfidf=True`). |

Session rows use the **command** thresholds, and window rows use the window thresholds.

Keep these in mind when reading scores:

- **Raw probabilities are not calibrated.** `P(AI)` = 0.9 can still be a human (the commands alert threshold is 0.9992), and the balanced thresholds are tiny (≥ 0.0016 for commands, ≥ 0.0018 for windows). Use the `alert` and `balanced` columns, not 0.5.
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
- **Long quotes.** Quotes are tracked in one pass over the lines; a quote that never closes (by the end of the paste, or within 200 lines, `MAX_QUOTED_LINES`) leaves its line as a command of its own, and the lines after it are split again. Once the text read again this way exceeds the paste's length (at least 1M characters, `REREAD_CHARS`), quotes are taken as closed for the rest of the paste, so a paste crafted to reopen a quote on every line still splits in under a second. A trailing `\` continues the command. `predict()` refuses text over 1M characters (`MAX_PASTE_CHARS`).

`tests/authorship/test_text.py` has examples of each rule.

## Notebooks

### `02_test_authorship.ipynb`: test a run (no data needed)

It needs only the release (`RUN = None` in §1 is the default release; set `RUN` to a tag or a run dir to test another run).

| § | What |
|---|---|
| 1 Load | `ensure_run(RUN)` and the `Predictor` (both units' DistilBERT models and the TF-IDF baselines) |
| 2 Scorecard | DistilBERT vs TF-IDF on test, test_matched and eval_only from `results.csv`, both units. ROC curves (log FPR) and DistilBERT's test scores with both thresholds (`plots.roc`, `plots.scores`). |
| 3 Per source | Each held-out source's AUROC and share flagged at the alert threshold. Weaknesses: human sources flagged above twice `MAX_FPR`, and the leave-one-out audit (`audit/leave_one_out.csv`, locally trained runs only). |
| 4 Try it | `predict(text, mode)` on example pastes (use raw strings, `r"""..."""`) and an interactive widget with an "auto split" / "one command" toggle |
| 5 Robustness | Minimal pairs (`2>&1`, sandbox path, typo, quoting, `\| head`, comment) and whether each edit flips the alert verdict |

To train a run, see [training.md](training.md).

## Python

Run from the repository root (for example `uv run --group authorship python`, or a notebook started with `just lab`):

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
