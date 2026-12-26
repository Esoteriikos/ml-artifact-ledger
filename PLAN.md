# Plan: ml-artifact-ledger

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

### System D: `ml-artifact-ledger` (library)

**Question:** given a model file, can you get back every input that produced it, see exactly what changed since the last one, and prove it can be rebuilt?

**One sentence:** a Python library and CLI that versions data, model weights, configuration, code commit and environment together as one content-addressed snapshot, with semantic diffs and a `verify` command that rebuilds and checks.

**Why it is not DVC or MLflow:** DVC versions data and pipelines, MLflow versions runs and models, Hydra manages configs, and git versions code. Each holds one axis; the lineage between them is reconstructed by hand. Published critiques say the same: proprietary formats, little attention to lineage, and no link between a registered model and the data and config that made it. The edge here is one ledger across all axes, config diffs that understand structure (not text), and rebuild verification. Note: lakeFS acquired DVC in Nov 2025, so the space is consolidating; check what they ship before each level.

**Parts:** content store (local disk, optional S3), SQLite ledger, snapshot model, semantic diff engine, rebuild runner, Python API, CLI, optional read-only web view.

| Level | Features |
|---|---|
| 1 Works | `ledger.snapshot(data=..., model=..., config=..., tags=...)` records hashes, git commit, pip/conda environment and hardware in one entry; `ledger diff A B` shows what changed on every axis; `ledger checkout` restores any snapshot; works offline with no server |
| 2 Measured | Content-defined chunking so a 10 GB dataset with 1% change stores 1% more; semantic config diff for YAML, JSON and TOML (renamed key vs changed value, type changes, defaults filled in); lineage graph queries (`what models used dataset v7?`); benchmark storage and speed against DVC and git-lfs on the same repo |
| 3 Hard part | `ledger verify <snapshot>` re-runs the recorded command in a container from recorded inputs and reports whether the output hash matches, with a tolerance mode for non-deterministic training; config schema inference from history (which keys ever changed, which are constant); drift check comparing a running service's loaded data, model and config against a snapshot |
| 4 Proven | Garbage collection that provably never deletes a referenced blob (property tests); concurrent writers from several machines against S3 with no corruption; crash tests mid-snapshot; adapters for PyTorch, Hugging Face, scikit-learn and Hydra; 100-line quickstart that a new user completes in ten minutes |

- **Hard problem:** making `verify` honest. Training is rarely bit-reproducible, so the library has to record seeds, library versions and hardware, and define what "rebuilt successfully" means per artifact type instead of lying with a single hash.
- **Baseline:** DVC plus MLflow plus a hand-written lineage spreadsheet, which is what most teams actually do.
- **Done when:** on a public dataset and model, one snapshot captures all axes; `diff` finds a planted config change that text diff misses; `verify` catches a planted mismatch; storage grows by the changed fraction, not the whole file; and the whole quickstart takes under ten minutes.
- **Design rules for "easy to use":** zero configuration to start (`pip install`, one call); never requires a server; never changes the user's files; every command works offline; errors say what to do next.
- **Needs:** no GPU. Builds on your `schema-compiler` ideas (schema-aware config handling) without reusing the repo.
- **Risk:** crowded space. The library must win on the three things above (one ledger, semantic diff, verify), or it becomes another DVC. Decide at level 2 whether to continue.

## Status

- Level 1 (works): done 2026-12-25. `init`, `snapshot`, `log`, `show`, `diff`, `checkout`, `uses`, `history`, `status`; Python API; structural config diff; quickstart; CI on Linux and Windows.
- Level 2 (measured): chunking, lineage queries, the 1 GiB storage measurement and the DVC / git-lfs comparison were done 2026-12-26. Left: telling a renamed config key from a removed and an added one, and filling in config defaults.
- Level 3, 4: not started.

## Decisions

- **2026-12-25, config diff moved from level 2 to level 1.** The structural YAML/JSON/TOML diff is small (one module, no dependencies beyond PyYAML) and the quickstart is not convincing without it: file-level "config changed" is what DVC already gives. Level 2 keeps the harder config pieces (renamed key vs changed value, defaults filled in).
- **2026-12-25, SHA-256 rather than BLAKE3 at level 1.** BLAKE3 needs a native wheel; SHA-256 is in the standard library and hashes at disk speed on this machine. Revisit when chunking makes hashing the bottleneck, and keep the algorithm name alongside hashes so a switch is possible.
- **2026-12-25, one path per axis.** The schema keys axes by (snapshot, axis) with one root. Lists of paths were considered and dropped: a directory does the same job and keeps `checkout` and `diff` output readable. Revisit if real use needs it.
- **2026-12-25, checkout does not delete.** The design rule "never changes the user's files" is read strictly: checkout writes the snapshot's files and refuses to overwrite differing files without `--force`; it never removes files the snapshot does not list, it reports them.
- **2026-12-26, chunk boundaries from an 8-byte window, not a gear hash.** A gear hash needs one numpy pass per bit of the mask and ran at about 12 MiB/s here. Hashing the trailing 8 bytes as one 64-bit word needs eight passes over whole words and ran at about 117 MiB/s, without a native dependency.
- **2026-12-26, chunks are separate files.** This keeps one object namespace, but opening hundreds of files dominates a restore where a virus scanner checks each open. Reading eight ahead in threads cut a 256 MiB restore from 6.3 s to 1.9 s on a Windows laptop. Packing chunks together is the next step if restores need to be faster.
- **2026-12-26, benchmarks run on GitHub Actions.** Timings on the development laptop varied by a factor of three with its other load. A fresh runner gave repeats within about 10% for this library and anyone can rerun it.
- **2026-12-26, level 2 result.** After a 1% change to a 1 GiB file the store grows by 1.3%, against 100% for DVC and git-lfs. Both are faster at every step. The cheapest gain is to skip files whose size and modification time have not changed; hashing and chunking in one read would come next.
