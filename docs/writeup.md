# One record for data, weights, config, code and environment

## The question

Given a model file, can you get back every input that produced it, and see exactly what changed since the last one?

The usual answer is spread over several tools. DVC or git-lfs holds the data, MLflow holds the run, git holds the code, and the link between them is a naming convention or a spreadsheet. This library writes the link down as the record itself: one snapshot, identified by the hash of everything in it.

## What the measurements say

One run on a GitHub Actions `ubuntu-latest` machine at commit `ec0e87c`. The files are random bytes. Times are the median of three runs, with the range in brackets. Every restored file was checked by hash. The raw samples are in `results/compare.json` and `results/chunking.json`.

| Step | DVC | git-lfs | This project |
|---|---|---|---|
| First record, seconds | 4.17 (3.61 to 4.28) | 2.30 (2.29 to 2.31) | 6.64 (6.34 to 6.80) |
| Record again, nothing changed, seconds | 0.52 (0.51 to 0.58) | 0.03 (0.03 to 0.03) | 1.27 (1.26 to 1.29) |
| Record after the change, seconds | 4.96 (4.52 to 6.08) | 2.41 (2.31 to 2.72) | 6.25 (6.21 to 6.30) |
| Restore the first version, seconds | 1.55 (1.49 to 2.74) | 2.43 (2.23 to 2.50) | 4.52 (4.42 to 4.63) |
| Store size after first record | 1,027.1 MiB | 1,027.2 MiB | 1,027.5 MiB |
| Store growth after the change | 1,024.0 MiB | 1,024.0 MiB | 13.6 MiB |

**Storage is the win.** After a 1% change to a 1 GiB file the store grows by 13.6 MiB, against a second full copy for DVC and git-lfs.

**Speed is the cost.** DVC and git-lfs were faster at every step:

- Recording reads a large file twice, once to hash it and once to find chunk boundaries.
- Recording again with nothing changed hashes every file. DVC and git-lfs skip files whose size and modification time are the same.
- Restoring reads hundreds of chunk files and checks the result by hash.

**The saving depends on the shape of the change.** Edits in one place cost about their own size. Edits spread over the whole file touch most chunks:

| Change to a 1 GiB file | Whole-file store | Chunked store |
|---|---|---|
| 100 single bytes changed at random | 1,024.0 MiB | 172.4 MiB (16.84%) |
| 1000 single bytes changed at random | 1,024.0 MiB | 766.3 MiB (74.84%) |

## What was rejected

- **A gear rolling hash for chunk boundaries.** It needs one numpy pass per bit of the mask and ran at about 12 MiB/s on a laptop. Hashing the trailing 8 bytes as one 64-bit word ran at about 117 MiB/s on the same machine, with no native dependency.
- **BLAKE3.** It needs a native wheel, and SHA-256 was not the slow part.
- **A text diff for configs.** It lists comments and reordered lines, and it does not notice that `3` became `"3"`.
- **Deleting unknown files on checkout.** They are listed and left alone.
- **Timing on a laptop.** The same step varied by a factor of three with other load. Repeats on a fresh runner stayed within about 10% for this library.

## Limits

- One path per axis (a file or a directory). Several data files go in a directory.
- Local disk only. No S3, no sharing between machines, no garbage collection.
- A snapshot records inputs; it does not rebuild the model or check that it can be rebuilt.
- The environment recorded is that of the Python process calling `snapshot`. If training ran elsewhere (another venv, a container), that is not what gets recorded.
- File permissions and symlinks are not recorded; symlinked files are stored as their content.
- Tags are labels, not unique names. `ledger diff tag` picks the newest snapshot with that tag.
- Paths must be inside the directory holding `.ledger/`.
- Chunking helps when a change is local (a block rewritten, bytes appended or inserted). Many small edits spread across a large file touch most chunks and store most of the file again.
- Files under 8 MiB are stored whole; a changed small file costs its full size.
- Every snapshot hashes every file it is given, even files that have not changed since the last one.
- Recording and restoring are slower than DVC and git-lfs; see the timings above.
