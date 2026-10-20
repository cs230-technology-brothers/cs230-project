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
