# ml-artifact-ledger

A Python library and CLI that records data, model weights, config, code and environment as one content-addressed snapshot, so that given a model file you can get back every input that produced it, see exactly what changed since the last one, and prove it can be rebuilt.

## Quickstart

```
git clone https://github.com/Esoteriikos/ml-artifact-ledger && cd ml-artifact-ledger
uv run --group examples python examples/quickstart.py
```

It trains a random forest on handwritten digits twice with one setting changed, then rebuilds the first model from its record. [examples/quickstart.py](examples/quickstart.py) and the training script are 98 lines together, and CI runs them on every push. With `--container` the rebuilds happen in Docker. The main steps, with their output there:

```
$ ledger run --data data --config config.yaml --code train.py --model model -t baseline -- python train.py
$ ledger run --data data --config config.yaml --code train.py --model model -t deeper -- python train.py
$ ledger diff baseline deeper
diff fb52be545e83 -> 46679ba5369e
data    data                         unchanged
model   model                        2 changed, 0 added, 0 removed, 0 unchanged
  ~ model/forest.joblib  315.1 KB -> 2.7 MB
  ~ model/metrics.json  20 B -> 20 B
config  config.yaml                  1 changed, 0 added, 0 removed, 0 unchanged
  ~ config.yaml  49 B -> 65 B
  ~ config.yaml:model.max_depth = 4 -> 12 (int)
code    train.py                     unchanged
env                                  unchanged
tags                                 +deeper -baseline

$ ledger verify baseline
rebuilt fb52be545e83 once in ledger-verify:bda13f2ab500d32b
  identical    model/forest.joblib
  identical    model/metrics.json
  note: not installed, because no index has them: ml-artifact-ledger
identical (30.3 s)
```

The second config also gained a comment, which a text diff would list. The ledger shows the key that changed, with its type.

Then comes a third run in a shell where `MAX_DEPTH=3` was left over from an experiment. The training script prefers it to the config, so the record says depth 12 and the model has depth 3. Rebuilding finds out:

```
$ ledger verify leftover
rebuilt 850e01cc063a once in ledger-verify:bda13f2ab500d32b
  different    model/forest.joblib  (bytes differ, and the format cannot be read)
  different    model/metrics.json  (1 of 1 values are too far off, most of all accuracy (relative distance 0.09))
  note: not installed, because no index has them: ml-artifact-ledger
different (1.1 s)
```

### In your own project

```
uv add git+https://github.com/Esoteriikos/ml-artifact-ledger      # or: pip install git+...
ledger init
ledger run --data data --config train.yaml --code src --model out -t v1 -- python src/train.py
```

| To | Use |
|---|---|
| record files that already exist | `ledger snapshot --data data --model model.pt --config train.yaml -t v1` |
| see what changed | `ledger diff v1 v2` |
| rebuild a model in a container and compare | `ledger verify v1` |
| do so when training is not repeatable | `ledger verify v1 --repeats 3` or `--rtol 1e-4` |
| get the files back | `ledger checkout v1 --into restored` |
| find every model made from a dataset | `ledger uses <hash>` |
| see every version of a file | `ledger history data/train.csv` |
| learn what a config looks like from its history | `ledger schema train.yaml` |
| check a new config before spending a run on it | `ledger schema train.yaml --check new.yaml` |
| check what a running service has loaded | `ledger drift v1 http://service:8777/ledger` |
| share snapshots through S3 | `ledger push s3://bucket/models`, `ledger pull s3://bucket/models v1` |
| free space | `ledger delete v1`, `ledger gc` |
| check that everything recorded is intact | `ledger check` |

The same from Python:

```python
import ledger

led = ledger.init(".")
first = led.snapshot(data="data", model="model.pt", config="train.yaml", tags=["v1"])
second = led.snapshot(data="data", model="model.pt", config="train.yaml", tags=["v2"])
print(led.diff(first, second)["config"]["keys"])
print(led.verify("v1", repeats=3).verdict)
```

### With your framework

```python
# scikit-learn: saves the estimator, and its numbers in a form that verify can compare
from ledger.adapters import sklearn

sklearn.snapshot(estimator, "model", data="data/train.csv", tags=["v1"])

# PyTorch: saves safetensors
from ledger.adapters import torch

torch.snapshot(module, "weights/model.safetensors", data="data", config="train.yaml")

# Hugging Face: records every checkpoint the Trainer saves
from ledger.adapters.huggingface import LedgerCallback

trainer = Trainer(..., callbacks=[LedgerCallback(data="data/train.jsonl")])
```

```yaml
# Hydra: records every job, sweeps included
hydra:
  callbacks:
    ledger: {_target_: ledger.adapters.hydra.LedgerCallback, model: model.npz, data: data/train.csv}
```

A service registers what it loads, as it loads it, and `ledger drift` compares that with a snapshot:

```python
from ledger.drift import Loaded

loaded = Loaded()
weights = np.load(loaded.model("model.npz"))
settings = loaded.config("train.yaml")
loaded.serve(port=8777)
```

## Results

Every number comes from a JSON file in [`results/`](results), written by the command shown. The `benchmark` workflow runs all of them on a fresh GitHub Actions `ubuntu-latest` machine.

### Storage after a 1% change to a 1 GiB file

`uv run python results/compare_bench.py --size-mib 1024 --repeats 3`. One 1 GiB random file, 200 random files of 16 KiB and one YAML config. The change is a 1% block of the large file, one small file and one config key.

| Measure | DVC 3.68.0 | git-lfs 3.8.1 | This project | Commit |
|---|---|---|---|---|
| Store growth | 1,024.0 MiB | 1,024.0 MiB | **13.6 MiB** | `e8bc9a1` |

`uv run python results/chunking_bench.py --size-mib 1024`. The same file, stored whole and in chunks.

| Change to the file | Whole-file store | This project | Commit |
|---|---|---|---|
| 1% block rewritten | 1,024.0 MiB | 13.2 MiB (1.29%) | `e8bc9a1` |
| 1% appended | 1,034.2 MiB | 10.6 MiB (1.03%) | `e8bc9a1` |
| 1 KiB inserted at the front | 1,024.0 MiB | 0.8 MiB (0.08%) | `e8bc9a1` |

### Telling an honest record from a wrong one

`uv run python results/verify_bench.py --container`. A small network whose gradients are added up in the order threads finish, so that no two runs give the same bytes. 40 honest records, and 80 that hide a change: a setting, a seed, some labels, or one edited weight.

| How rebuilds are compared | Honest records accepted | Wrong records caught | Commit |
|---|---|---|---|
| Baseline: same bytes | 0 of 40 | 80 of 80 | `e8bc9a1` |
| `ledger verify --repeats 3` | 40 of 40 | 80 of 80 | `e8bc9a1` |

### Safety

| Claim | How it is tested, on every push |
|---|---|
| `gc` never removes a file a snapshot needs | Random sequences of edits, snapshots, deletions and collections, checked after every step |
| A killed process leaves a sound ledger | On Linux, a process is ended before every single write of `snapshot`, `checkout`, `delete` and `gc` |
| Writers to one S3 bucket do not disturb each other | Eight processes push while another deletes and collects, against MinIO; and 320 random orders of single requests |

The collection and request-order tests each have a counterpart with the safeguard taken out, which must fail.

[docs/writeup.md](docs/writeup.md) has the timings, two more kinds of training, how commands scale, what was rejected, and what is needed to use it safely.

## Design

**The hard problem** is making "it can be rebuilt" mean something. Training is rarely repeatable to the bit, so comparing one hash would call most honest models wrong.

- **One snapshot across all axes.** Its id is the SHA-256 of a manifest: the hash of each axis, parent, time, tags, environment and command. The link between data, weights, config and code is the record itself.
- **A rebuild gets only what was recorded.** An empty folder, the recorded files, the recorded packages in a container, no network. An existing output is removed first, so a command that writes nothing cannot pass.
- **The verdict says how sure it is.** `identical`, `equivalent`, `inconclusive` or `different`. Weights are compared tensor by tensor, against a tolerance you give or against how far repeated rebuilds are from each other. Pickles are never loaded.
- **Configs are compared as trees.** Comments and order do not count. A renamed key is told apart from a removed one, `3` from `"3"`, and defaults can be filled in.
- **Large files are cut where their content says so.** Chunks average about 1 MiB, so an insertion moves the cuts along with the content and only the chunks around it are new.
- **The bucket has no shared index.** Objects never change and each snapshot has a manifest of its own, written last. Nothing can be overwritten, and a half-finished push is never listed. Everything pulled is checked against its hash.
- **A service reports what it has in memory.** Files on a server only say what it would load next time. Values of keys that look like secrets are never sent.
- **No server and no setup.** One SQLite file and a folder of objects under `.ledger/`. Checkout never deletes, and never overwrites a file that differs unless told to.

## Resume names

ml-artifact-ledger, content-addressed ML snapshots.

## Licence

MIT. See [LICENSE](LICENSE).
