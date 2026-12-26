# One record for data, weights, config, code and environment

## The question

Given a model file, can you get back every input that produced it, see exactly what changed since the last one, and prove it can be rebuilt?

The usual answer is spread over several tools. DVC or git-lfs holds the data, MLflow holds the run, git holds the code, and the link between them is a naming convention or a spreadsheet. This library writes the link down as the record itself: one snapshot, identified by the hash of everything in it. `ledger verify` then tests the record by rebuilding the model from nothing else.

## How it was measured

All numbers are from one run of the `benchmark` workflow on GitHub Actions `ubuntu-latest` machines, one machine per script. The code is that of commit `e8bc9a1`; the result files name `a2442b9`, the same code before it was merged. The raw samples are in `results/`. Large files are random bytes. Every restored file was checked by hash. In the comparison each step starts three seconds after the last on a synced disk, for every tool.

## Storage and speed against DVC and git-lfs

One 1 GiB file, 200 files of 16 KiB and a config. The change is a 1% block of the large file, one small file and one config key. Seconds are the median of three runs, with the range in brackets.

| Step | DVC 3.68.0 | git-lfs 3.8.1 | This project |
|---|---|---|---|
| First record, seconds | 2.28 (2.23 to 2.70) | 1.87 (1.84 to 1.96) | 6.07 (6.03 to 7.08) |
| Record again, nothing changed, seconds | 0.46 (0.43 to 0.46) | 0.02 (0.02 to 0.03) | 0.18 (0.17 to 0.18) |
| Record after the change, seconds | 2.15 (2.14 to 2.31) | 1.81 (1.79 to 1.91) | 2.50 (2.41 to 2.63) |
| Restore the first version, seconds | 0.76 (0.73 to 0.76) | 1.30 (1.25 to 1.33) | 6.46 (6.32 to 6.71) |
| Store size after first record | 1,027.1 MiB | 1,027.2 MiB | 1,027.6 MiB |
| Store growth after the change | 1,024.0 MiB | 1,024.0 MiB | 13.6 MiB |

After that change the store grows by 13.6 MiB, against a second full copy for DVC and git-lfs.

Single bytes changed all over the 1 GiB file, as the opposite of one block:

| Change to a 1 GiB file | Whole-file store | Chunked store |
|---|---|---|
| 100 single bytes changed at random | 1,024.0 MiB | 172.4 MiB (16.84%) |
| 1000 single bytes changed at random | 1,024.0 MiB | 766.3 MiB (74.84%) |

## Can `verify` tell an honest record from a wrong one?

A small network is trained in three ways. *Repeatable*: the same settings give the same bytes. *Thread order*: gradients are added up in the order threads finish, so rounding differs on every run. *Unseeded*: the order of the rows is not recorded.

For each there are 40 honest records, and 80 wrong ones that hide a change: learning rate +10% or +1%, one epoch more, ten times the weight decay, another seed, 1% of the labels, one label, or one weight edited by 0.01 afterwards. Each cell shows honest records accepted, then wrong records accepted. The best result is all, then 0.

| How rebuilds are compared | Repeatable | Thread order | Unseeded |
|---|---|---|---|
| Same bytes | 40/40, 0/80 | 0/40, 0/80 | 0/40, 0/80 |
| Within 1e-6 | 40/40, 0/80 | 40/40, 0/80 | 0/40, 0/80 |
| Within 1e-3 | 40/40, 0/80 | 40/40, 0/80 | 0/40, 0/80 |
| Within 1e-1 | 40/40, 70/80 | 40/40, 70/80 | 40/40, 70/80 |
| Spread of 3 rebuilds | 40/40, 0/80 | 40/40, 0/80 | 40/40, 42/80 |
| Spread of 5 rebuilds | 40/40, 0/80 | 40/40, 0/80 | 40/40, 47/80 |

Comparing bytes rejects every honest record as soon as rounding differs. A tolerance of 1e-3 separates honest from wrong in the first two kinds, and 1e-1 accepts most wrong records in all three. The spread of three rebuilds accepted every honest record in all three kinds and caught every wrong one in the first two. For unseeded training the outcome depends on the change:

| Change, unseeded training, 3 rebuilds | Wrong records accepted, of 10 |
|---|---|
| Learning rate +10% | 0 |
| Learning rate +1% | 10 |
| One epoch more | 9 |
| Weight decay x10 | 3 |
| Other seed for the first weights | 0 |
| 1% of labels changed | 0 |
| One label changed | 10 |
| One weight +0.01 afterwards | 10 |

In a container, `verify` took 10.3 s for a small numpy script with 4 recorded packages, and 0.3 s once the image was there.

## How it scales

5,000 files of 4 KiB, recorded 200 times with 5 files changed each time. Milliseconds.

| Command | Time |
|---|---|
| First snapshot | 1,466 |
| Snapshots 2 to 11, median | 195 |
| Last 10 snapshots, median | 276 |
| Log | 3 |
| Diff | 20 |
| Uses | 105 |
| History of one file | 62 |
| Schema | 26 |
| Gc, nothing to remove | 176 |
| Check | 2,115 |

The files take 23 MiB and the database 353 MiB, which is 370 bytes for each file in each snapshot.

## Is it safe?

**Collection never removes a file a snapshot needs.** A property test runs random sequences of edits, snapshots, deletions and collections, and reads every file of every remaining snapshot after each step. Another test runs three writers and a collector in separate processes.

**A killed process leaves a sound ledger.** A child process is ended with no cleanup right before its first write, then its second, and so on through the whole operation, for `snapshot`, `checkout`, `delete` and `gc`. After each, old snapshots must read back, no half snapshot may exist, and the next snapshot must work. On Linux every write is tried; on Windows, where starting a process is slow, twelve per operation.

The first version of this test passed with a collector that was wrong on purpose. The test copied its project folder for every run, which gave the files new inodes, so the ledger read all of them again and never relied on an old record. That is why the wrong collector is now part of the suite, and must fail.

**Writers to one bucket do not disturb each other.** Eight processes, each with its own ledger, push to MinIO while a ninth deletes and collects; a fresh ledger then pulls everything and checks it. A second test decides the order of single requests at random, with pauses longer than a lease, and checks after each request that every listed snapshot is complete. With the leases taken out, the same orders lose objects.

## What was rejected

- **A gear rolling hash for chunk boundaries.** It needs one numpy pass per bit of the mask and ran at about 12 MiB/s on a laptop. Hashing the trailing 8 bytes as one 64-bit word ran at about 117 MiB/s on the same machine, with no native dependency.
- **BLAKE3.** It needs a native wheel, and SHA-256 was not the slow part.
- **A text diff for configs.** It lists comments and reordered lines, and does not say that `3` became `"3"` rather than `4`.
- **One fixed tolerance for `verify`.** Any number is right for one model and wrong for the next, as the table above shows. The default is exact, and looser rules are asked for.
- **Comparing accuracy instead of weights.** A model trained on slightly different data often has the same accuracy.
- **Deleting unknown files on checkout.** They are listed and left alone.
- **A shared index in the bucket.** Every writer would have to change it, and a crash could leave it wrong. Listing is slower and cannot be wrong.
- **Dropping the flush to disk to record faster.** Storing 16 small files at a time made it cost nothing measurable.
- **Timing on a laptop.** The same step varied by a factor of three with other load.

## Requirements and safe use

- Python 3.12 or newer. `ledger verify` needs Docker, unless `--here` is given.
- Record the seed of a training run, so that `verify` can compare its weights closely.
- `verify` runs the command in the snapshot. For snapshots pulled from other people, use the container and not `--here`.
- A pushed snapshot includes the host name, the package list and the command.
- The S3 service must support `If-None-Match` on uploads, SHA-256 checksums, and listings that include every finished write.
- Turn on versioning for the bucket if `ledger remote gc` runs on a machine that may be suspended while it works.
- Data, model, config and code are each one file or folder inside the directory that holds `.ledger/`.
