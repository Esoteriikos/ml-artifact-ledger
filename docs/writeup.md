# One record for data, weights, config, code and environment

## The question

Given a model file, can you get back every input that produced it, see exactly what changed since the last one, and prove it can be rebuilt?

The usual answer is spread over several tools. DVC or git-lfs holds the data, MLflow holds the run, git holds the code, and the link between them is a naming convention or a spreadsheet. This library writes the link down as the record itself: one snapshot, identified by the hash of everything in it. `ledger verify` then tests the record by rebuilding the model from nothing else.

## How it was measured

All numbers are from one run of the `benchmark` workflow on GitHub Actions `ubuntu-latest` machines, one machine per script. The code is that of commit `e8bc9a1`; the result files name `a2442b9`, the same code before it was merged. The raw samples are in `results/`. Large files are random bytes. Every restored file was checked by hash. In the comparison each step starts three seconds after the last on a synced disk, for every tool.

## Storage and speed against DVC and git-lfs

One 1 GiB file, 200 files of 16 KiB and a config. Seconds are the median of three runs, with the range in brackets.

| Step | DVC 3.68.0 | git-lfs 3.8.1 | This project |
|---|---|---|---|
| First record, seconds | 2.28 (2.23 to 2.70) | 1.87 (1.84 to 1.96) | 6.07 (6.03 to 7.08) |
| Record again, nothing changed, seconds | 0.46 (0.43 to 0.46) | 0.02 (0.02 to 0.03) | 0.18 (0.17 to 0.18) |
| Record after the change, seconds | 2.15 (2.14 to 2.31) | 1.81 (1.79 to 1.91) | 2.50 (2.41 to 2.63) |
| Restore the first version, seconds | 0.76 (0.73 to 0.76) | 1.30 (1.25 to 1.33) | 6.46 (6.32 to 6.71) |
| Store size after first record | 1,027.1 MiB | 1,027.2 MiB | 1,027.6 MiB |
| Store growth after the change | 1,024.0 MiB | 1,024.0 MiB | 13.6 MiB |

**Storage is the win.** After a 1% change the store grows by 13.6 MiB, against a second full copy.

**Speed is the cost.** Recording a new or changed large file takes longer than with either (6.07 s against 2.28 and 1.87; 2.50 s against 2.15 and 1.81). Restoring takes 8 times as long as with DVC. Recording again with nothing changed takes 0.18 s, between git-lfs and DVC. Recording computes a hash for the file and for each chunk, and looks for chunk boundaries. Restoring opens hundreds of chunk files and checks the result.

**The saving depends on the shape of the change.** Edits in one place cost about their own size. Edits spread over the whole file touch most chunks:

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

Comparing bytes rejects every honest record as soon as rounding differs. A tolerance of 1e-3 is right for the first two kinds and rejects every honest record of the third; 1e-1 is loose enough for the third and then accepts most wrong records everywhere. The spread of three rebuilds never rejected an honest record, and caught every wrong one in the first two kinds. When training is unseeded it accepted 42 of 80 wrong ones: a change that moves the weights less than chance does cannot be seen by looking at the weights. Five rebuilds do not help, since they measure the same noise better and do not make it smaller. The remedy is to record the seed.

Wrong records accepted by the rule with three rebuilds when training is unseeded, by kind of change, out of 10:

| Change | Accepted |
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

The files take 23 MiB and the database 353 MiB, because each snapshot lists all of its files. That is 370 bytes for each file in each snapshot, whether it changed or not. For folders with very many small files the database outgrows the data; packing them into fewer files avoids that.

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

## Limits

- `verify` can only be as sharp as training is repeatable. If rebuilds differ by more than a mistake does, the mistake is hidden. Record the seed.
- A pickle can only be compared byte by byte. The scikit-learn adapter writes the numbers beside it for this reason.
- A GPU driver is not part of the environment that is recorded or rebuilt, and containers are started without a GPU.
- `verify` runs the command in the snapshot. For snapshots pulled from other people, use the container and not `--here`.
- Crash tests end processes. They do not cut the power, and rely on the disk doing what a flush asks.
- The writers in the S3 test are processes on one machine, talking to MinIO. MinIO is no longer maintained; its last release is built from source for the test. AWS itself was not used.
- Leases assume that a request arrives within 6 minutes of being sent, which the client's timeouts ensure. A collector whose process is suspended between its last check and sending a deletion breaks that assumption. A versioned bucket makes such a loss recoverable.
- Pushes and collections wait for each other. A collector that runs without a pause can hold up pushes: the same test with eight writers took between 19 and 121 seconds, depending on who got the lease first.
- Host names, package lists and commands are part of a snapshot, so pushing one shares them.
- One path per axis, a file or a folder, inside the directory that holds `.ledger/`.
- File permissions are not recorded, and symlinked files are stored as their content.
- Tags are labels and not unique. A tag means the newest snapshot that has it.
- Files under 8 MiB are stored whole, so a changed small file costs its full size.
