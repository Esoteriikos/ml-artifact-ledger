# ml-artifact-ledger

A Python library and CLI that records data, model weights, config, code commit and environment as one content-addressed snapshot, so that given a model file you can get back every input that produced it and see exactly what changed since the last one.

**Status:** Level 1 of 4 (works), 2026-12-25. System D in the project roadmap.

What runs: `ledger init`, `snapshot`, `log`, `show`, `diff`, `checkout`, `uses`, `status`, and the same as a Python API. Config diffs are structural for YAML, JSON and TOML. Everything is local and offline.
What does not run yet: content-defined chunking (a changed large file is stored whole again), `verify`, remote stores, garbage collection. See `PLAN.md` for the levels.

## Quickstart

```
git clone https://github.com/Esoteriikos/ml-artifact-ledger && cd ml-artifact-ledger
uv run --group examples python examples/quickstart.py
```

The script trains a small random forest on scikit-learn's bundled digits data, snapshots data + model + config, changes one config key, retrains, snapshots again, diffs, and checks the first snapshot back out. It takes a few seconds and needs no network. Output from a run on 2026-12-25 (commit `e76f580`):

```
trained baseline: test accuracy 0.876
snapshot 5671d8f423f9 (baseline)

trained deeper: test accuracy 0.964
snapshot de3758cac9e6 (deeper)

$ ledger log
de3758cac9e6  2026-12-26T03:07:44+00:00  code=e76f580e  data=9dff9c29 model=0343b401 config=83f69e63  [deeper]
    accuracy=0.964
5671d8f423f9  2026-12-26T03:07:44+00:00  code=e76f580e  data=9dff9c29 model=f2d0cc52 config=c856535e  [baseline]
    accuracy=0.876

$ ledger diff baseline deeper
diff 5671d8f423f9 -> de3758cac9e6
data    data                         unchanged
model   model                        1 changed, 0 added, 0 removed, 0 unchanged
  ~ model/forest.joblib  315.1 KB -> 2.8 MB
config  config.yaml                  1 changed, 0 added, 0 removed, 0 unchanged
  ~ config.yaml  53 B -> 70 B
  ~ config.yaml:model.max_depth = 4 -> 12 (int)
env                                  unchanged
tags                                 +deeper -baseline

config keys changed: [('changed', 'model.max_depth', 4, 12)]

$ ledger checkout baseline --force
checked out 5671d8f423f9 into .../examples/quickstart_run
  restored  config.yaml
  restored  model/forest.joblib
  2 file(s) already matched

model after checkout matches baseline snapshot: True
done in 3.7s
```

The second `config.yaml` also gained a comment line and was rewritten by a YAML dumper. A text diff shows every line; the ledger shows the one key that changed, with its type.

### Use it in your own project

```
uv add git+https://github.com/Esoteriikos/ml-artifact-ledger      # or: pip install git+...
ledger init
ledger snapshot --data data/ --model model.pt --config train.yaml -t v1 -m "baseline"
# ... change things, retrain ...
ledger snapshot --data data/ --model model.pt --config train.yaml -t v2
ledger diff v1 v2
ledger checkout v1 --into /tmp/v1      # or in place: ledger checkout v1 --force
ledger uses <hash-prefix>              # which snapshots used this data/model/config
```

```python
import ledger

ledger.init(".")
first = ledger.snapshot(data="data", model="model.pt", config="train.yaml", tags=["v1"])
second = ledger.snapshot(data="data", model="model.pt", config="train.yaml")
d = ledger.diff(first, second)         # dict: per axis added/removed/changed_files, config keys, env
ledger.checkout(first, into="restore")
for snap in ledger.log():
    print(snap.short_id, snap.created_at, snap.tags, snap.environment.git_commit)
```

What a snapshot records: SHA-256 of every file under each axis, the axis root, git commit/branch/dirty flag of the directory holding `.ledger/`, Python version, every installed package and version, OS, CPU, hostname, tags, message, parent snapshot. Storage is `.ledger/objects/` (one copy per distinct file) and `.ledger/ledger.db` (SQLite).

## Results

No measured numbers yet. Level 2 compares snapshot time and storage growth against DVC and git-lfs on the same repository, and measures chunked storage on a 1 GB file with a 1% change; results will land in `results/` with the commands that produced them. The quickstart time above is one run on a laptop, not a benchmark.

Test count at this commit: 40 (`uv run pytest`). CI runs ruff and pytest on Linux and Windows, Python 3.12 and 3.13.

## Design

**The hard problem** (level 3) is making `verify` honest: training is rarely bit-reproducible, so "rebuilt successfully" has to be defined per artifact type with a tolerance, and the ledger must record enough (seeds, library versions, hardware) for that judgement to mean something. Level 1 lays the groundwork by recording the environment with every snapshot, not as a separate run.

Choices made at level 1:

- **One snapshot across axes.** A snapshot id is the SHA-256 of its manifest: axis hashes, parent id, time, tags and environment. DVC, MLflow and git each hold one axis; here the link between data, weights, config and code is the record itself, not a spreadsheet.
- **Config diff as trees, not text.** Files are parsed (YAML, JSON, TOML) and flattened to key paths. Reordering and comments produce nothing; `3` vs `"3"` vs `3.0` vs `true` are reported as type changes. Rejected: `difflib` on the text, which is what `git diff` gives and what hides a planted change in a reformatted file.
- **Whole-file SHA-256 into `.ledger/objects/`**, written through a temp file and rename so an interrupted snapshot cannot leave a corrupt object under a valid name. Rejected for now: BLAKE3 (a native dependency for a speed gain that does not matter until chunking) and compression (hides the storage numbers level 2 needs to measure).
- **SQLite, one file, no server.** Snapshots, per-axis roots and per-file entries with hash indexes, so "which snapshots used this hash" is a lookup, not a scan.
- **Checkout never deletes.** Files that differ from the snapshot are refused unless `--force`; files the snapshot does not know about are listed as `extra` and left alone. Restoring elsewhere (`--into`) is always safe.
- **Packages from `importlib.metadata`**, not a `pip freeze` subprocess: works the same under uv, conda and venv, and takes milliseconds.

## Limits

- One path per axis (a file or a directory). Several data files go in a directory.
- Whole-file storage: a 1-byte change in a 1 GB file stores another 1 GB. Content-defined chunking is level 2.
- Local disk only. No S3, no sharing between machines, no garbage collection yet.
- `verify` does not exist yet; a snapshot records inputs, it does not prove the model can be rebuilt from them.
- The environment recorded is that of the Python process calling `snapshot`. If training ran elsewhere (another venv, a container), that is not what gets recorded.
- File permissions and symlinks are not recorded; symlinked files are stored as their content.
- Tags are labels, not unique names. `ledger diff tag` picks the newest snapshot with that tag.
- Paths must be inside the directory holding `.ledger/`.
- Not compared with DVC or git-lfs yet, so no claim about speed or size.

## Resume names

ml-artifact-ledger, ML artifact ledger, content-addressed ML snapshots.
