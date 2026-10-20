default:
    just -l

format:
    uv run ruff format

lint:
    uv run ruff format --check
    uv run ruff check
    uv run ty check

test:
    uv run pytest

# Download the pinned raw files for the given sources (default: all) into data/raw/
data-fetch *ids:
    uv run python -m rogue_data fetch {{ids}}

# Normalize the given sources (default: all) to one row per command typed into the terminal
data-build *ids:
    uv run python -m rogue_data build {{ids}}

# Freeze the live API a source reads into data/snapshots/<id>/, to commit and pin by sha256 in its module
data-snapshot +ids:
    uv run python -m rogue_data snapshot {{ids}}

# Regenerate data/SOURCES.md from the source modules and data/index/
data-table:
    uv run python -m rogue_data table

# Fetch, build and tabulate every source: the whole data pipeline from scratch
data: data-fetch data-build data-table

# Lab: build the frozen split and its leak check; --check fails on any group crossing train and test
splits config="v0" *flags:
    uv run python -m rogue_examples splits {{config}} {{flags}}

# Lab: serialize a recipe's examples exactly as the model reads them (--show N prints N of them)
examples recipe *flags:
    uv run python -m rogue_examples examples {{recipe}} {{flags}}

# Lab: generate the rule-based flip pairs and swap-invariant controls for a recipe
pairs recipe:
    uv run python -m rogue_examples pairs {{recipe}}

# Lab: every shortcut probe and the TF-IDF arms on a recipe's test packs, on CPU
audit recipe:
    uv run python -m rogue_model.baselines audit {{recipe}}

# Lab: negatives transfer and leave-one-source-out
transfer:
    uv run python -m rogue_model.baselines transfer

# Lab: the TF-IDF input sweep over the history length (0, 4, 8, 16, 32 or all earlier commands)
sweep what="inputs" *flags:
    uv run python -m rogue_model.baselines sweep {{what}} {{flags}}

# Lab: one CPU baseline arm on a recipe
baseline recipe arm seed="0":
    uv run python -m rogue_model.baselines baseline {{recipe}} {{arm}} --seed {{seed}}

# Lab: import the Oct 13 pilot numbers as metrics-only experiments
import-pilots dir="../next-steps/monitor-pilot/out":
    uv run python -m rogue_model.baselines import-pilots {{dir}}

# Lab: rebuild results/results.csv from the experiment folders
results:
    uv run python -m rogue_eval results

# Lab: print each decision's verdict; --record appends a decision to decisions/log.md
decide *args:
    uv run python -m rogue_eval decide {{args}}

# Lab: spend so far, and whether a planned sweep of this many dollars passes the $22 guard
budget plan="0":
    uv run python -m rogue_eval budget --plan {{plan}}

# Lab: paired comparison of two experiments on one test set
compare a b test_set:
    uv run python -m rogue_eval compare {{a}} {{b}} --test-set {{test_set}}
