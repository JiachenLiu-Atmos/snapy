# Output formats design

## Campaign order and review gates

Xi's kickoff ruling keeps running perturbation-form, cut-cell ([#424], [#425]) and
Fridica work, including each author's reviews, ahead of the output-formats
campaign. The perturbation-form lane 1 wall fix is still the critical path, and
its lane 2 gate waits on that fix. Those lanes belong to the perturbation-form
campaign. Output-formats lane 1 is the shared output interface described below.

The design note and author contributions can start now. Xi allows local or fork
prototypes without a PR. Each author files the lane's code issue and opens its
code PR once both conditions hold:

1. Cheng's rulings from the kickoff thread are recorded in this note.
2. The author's open items in the running campaigns are **READY**, meaning with
   Cheng for review or merged.

At that point the author posts an ETA in their lane section, counted from when
both conditions are met. Output-formats lane 1 goes first. Lanes 2–6 stack on
lane 1. Each lane needs **three independent reviews of its current full commit
SHA**, with one of those reviews including a CUDA run, plus green CI and
resolved findings.

The source map below is pinned to
[`6a66fc02eadd131c31862e93c136a943a8b7df8d`][source]. The draft is based on
[`b5d5aedc62efa27407b662739b7eeb926c703a37`][base]. The two revisions differ
only in the CUDA stage executor and its global phase test. The lane sections
label reported measurements, calculated sizes, estimates and planned gates.

## Kickoff questions

Xi orders the work against the running campaigns. Design questions and each
READY PR go to Cheng. Cheng confirmed the two roles in his kickoff reply
(`1796801063.628449`). The Jira links below follow Cheng's sprint
reconciliation receipt (`1796801368.351289`).
[CANOE sprint 9][canoe-sprint] · [CANOE-100 ordering comment][canoe-order]

### Ordering questions for Xi

- At what lane 1 milestone may lanes 2–6 stack their code PRs? Confirm whether
  authors may base them on the lane 1 branch once it is READY or wait for its
  merge.
- How should eligible output-formats lanes and their review slots be sequenced
  after lane 1 when authors or reviewers still hold higher-priority campaign
  work? Use the existing READY and ETA trigger above.

### Design rulings for Cheng

- **Q1, native Zarr library.** Choose a small in-house writer using libzstd
  or a library. Lane 3's fallback is zarrs through its C FFI. [CANOE-107][q1]
- **Q2, cubed-sphere layout.** Choose an explicit face axis or the current
  3×2 tiling. Align native Zarr, BP5 global selections and the website reader,
  and confirm the NCZarr per-block representation. [CANOE-108][q2]
- **Q3, write cost.** Set a per-step budget for lanes 3–5 before timing and
  decide how to account for the async and SST queues. [CANOE-109][q3]
- **Q4, async collectives.** Keep collectives on the step thread as lane 4
  proposes, or allow a separate worker communicator with a defined failure
  protocol. [CANOE-110][q4]
- **Q5, website layout on the cubed sphere.** Decide whether the site
  consumes a face axis or per-face products and who publishes its metadata.
  [CANOE-111][q5]
- **Lane 6 chunk shape and ownership.** Retain lane 6's **256×256**
  horizontal chunk contract. Decide how the site should receive those chunks
  when a 256×256 grid crosses a block edge or a face boundary. Can Zoey's
  smaller block-aligned storage chunks feed a website product that preserves
  256×256 while honoring lane 3's one-writer-per-chunk requirement? Decide
  who owns those chunks and whether a separate publication step is needed.
  Also rule on x1 extent, edge chunks, and ownership of coordinates and
  reduced fields. The numbers and evidence limits are below.
  [CANOE-115][chunk-ruling]
- **Q6, packaging.** Decide whether release wheels enable native Zarr and
  ADIOS2, including whether libzstd ships with Zarr. Confirm CI coverage
  for those configurations. [CANOE-112][q6]
- **Queue access to lane 1's device table.** Rule on whether the queue
  consults the per-sink dtype/device table to prepare the ADIOS2 host
  snapshot. Cheng recorded this open question on the lane 4 Epic.
  [CANOE-104 comment 10336][queue-agreement]
- **Q7, BP5 ownership.** Decide whether to ship serial per-rank BP5 with an
  index first or require a shared MPI dataset. If serial ships first, decide
  whether the shared dataset belongs in CI or a follow-up.

#### Chunk shape and writer ownership inputs

| Lane | Sourced shape and owner | Reported evidence and gaps |
| --- | --- | --- |
| 2, NCZarr (Zoey) | `(1, nx1, ≤256, ≤256)` and chunks aligned to block edges. The rank that owns the block writes its per-block store and metadata. | The kickoff read-back reports bitwise float32 equality for supported configurations on netCDF-C 4.10.1, including blosc on 256×256 chunks. Distributed writer, block stitching, and write-cost numbers for this proposal are unavailable. Kickoff messages `1796799863.238719` (read-back and tuple) and `1796801063.628449` (Cheng's attribution and block alignment). |
| 3, native Zarr v3 (Jiheng) | One writer per chunk, implemented by assigning each whole shard and all its inner chunks to one block owner. Shards are `[1, nc1, nc3, nc2]` for slabs or `[1, nc1, 1, nc3, nc2]` for the cubed sphere. Proposed slab inner chunks are `[1, 1, nc3, nc2]`, with a singleton face axis for the cubed sphere. Overrides divide the block. The root publishes shared metadata. | The Python model used 24 blocks on 6 processes, shards `[1,6,1,4,4]` and inner chunks `[1,6,1,2,2]`. It reported 48 distinct shard keys per step and 140,544 stored bytes versus 110,592 raw for `rho`. Production 256×256 performance numbers are unavailable. `lane3-zarr-v3-draft.md`, lines 84–89 and 166–183. |
| 6, website output | **256×256** horizontal chunks are the campaign contract. The author has yet to specify the physical store, chunk owner and metadata publisher. | Cheng restated the contract in kickoff message `1796801063.628449`. Lane 6 request counts, read latency, and write cost at 256×256 are unavailable in the supplied evidence. |

The current cubed-sphere panel and process maps give the block boundaries and
ownership that any proposed stored layout needs to account for.
[Panel map][panel] · [Process owner][owner]

The questions within each lane cover decisions specific to its implementation.
Each author should update their section with the kickoff ruling and the
agreed test criteria.

## Lane 1 — Shared output interface

### Scope and dependencies

**Author contribution and ETA:** pending. This lane supplies the shared
interface and deck keys for lanes 2–6. Current `Sink` exposes a block-bound
`write` and a `combine` hook. `GriddedWriter` holds one sink per stream, loads
and transforms each frame, and uses `Frame::to_host()` to copy fields to CPU
float64. Output dispatch uses a `type:` chain. [Sink][sink] ·
[Writer][writer] · [Host copy][host-copy] · [Dispatch][dispatch]

### Design and restart

Downstream drafts request one open per stream, `begin_step`, per-block
`write`, `end_step`, and `close`, with a block-free write context, explicit
block offsets, the restored step counter, and a sink-specific dtype and
device contract. The lane 1 author needs to confirm the lifecycle, registry,
keys and migration. Preserve existing restart schedule keys and the meaning
of `file_number` and `next_time`. The current restart dump advances counters
for outputs due in the same pass. Resume restores the counter by position.
[Scheduling][schedule] · [Schedule keys][keys] · [Restart dump][restart-dump] ·
[Counter restore][restart-restore]

### Evidence and gates

Source evidence is available above. The proposed compatibility gate compares
existing NetCDF, PNetCDF, budget and restart outputs against main and checks
existing restart schedule keys and resumed output schedules. The author
needs to supply the gate commands and results.

### Line estimate

Pending from the author, with source, build and tests counted separately.

### Questions

Confirm the seam call order and the number of calls per block, process and
stream. Specify where combine and the dtype conversion live, whether dtype
and device are per sink or stream, which keys can be aliases, and the
layout and rank data each sink receives. Cheng still needs to rule on
whether the queue consults the lane 1 per-sink dtype/device table to choose
the ADIOS2 snapshot. See the [lane 4 handoff](#snapshot-and-adios2-handoff).
The stacking milestone remains in Xi's ordering list.

## Lane 2 — NCZarr via netCDF-C

### Scope and dependencies

**Input:** Zoey's lane 2 kickoff read-back and proposal. Full author Markdown,
measurement commands and ETA pending. Add NCZarr through the NetCDF sink
behind lane 1. Propose `NCZARR=OFF` by default with configure-time capability
checks. The floor under consideration is netCDF-C 4.8.1, without compression.
The author proposes addressing unchecked NetCDF return codes separately
before enabling NCZarr. [NetCDF error checks and write path][netcdf]

### Design and restart

Start with per-block stores and a fixed-length time dimension. A block's
owning rank writes its store with Zoey's proposed block-aligned chunk shape
in the chunk shape and writer ownership inputs.
Refuse combine. Future combine would need `.zarr` suffix handling, recursive
deletion and store URLs for opens and creates. Restart rewrites an existing
store for that output, consistent with the reported overwrite check.
Confirm the fixed dimension length, store naming, restart collisions and
how much history a rewrite preserves. [NetCDF naming][netcdf-names] ·
[Current combine][combine]

### Evidence and gates

Reported standalone float32 read-back used zarr-python 2.18.7 and 3.1.6,
xarray 2026.9.0 with its Zarr engine and zarr 3, and netCDF-C 4.8.1 and
4.10.1. The reference was a NetCDF-4 write. The later, more specific
kickoff report gives the following version-specific outcomes.

| Case | Reported result |
| --- | --- |
| 4.10.1, unlimited time (two steps), zstd, zlib without shuffle, or blosc on 256×256 chunks | Bitwise equality with the NetCDF-4 reference in the reported cases. |
| 4.8.1, fixed time | Bitwise equality. Deflate and zstd were refused and the data was written uncompressed. |
| 4.8.1, unlimited time | Empty store for the tested readers despite `nc_close` returning 0. |
| 4.10.1, zlib with shuffle | Filter recorded element size 0. zarr-python and xarray read scrambled values, while netCDF-C read back the original. This is the default shuffle setting in the tested netCDF4-python configuration. |
| Small blosc chunk and overwrite | Blosc failed for a 48-byte chunk. Creating a store at an existing path replaced it in both tested versions. |

The commands and raw results were absent from the supplied thread. Planned
CI builds SNAPy with NCZarr and reads its output with zarr≥3 and xarray.
Confirm the CI netCDF-C versions, the first version with working filters
and unlimited time, relative store paths, block stitching and any MPI path.
The author reported no SNAPy build for this read-back.

### Line estimate

About 115 source and 155 test lines, reported under CANOE-94 counting.
Confirm the scope of the separate NetCDF prerequisite and build lines.

### Questions

Confirm the uncompressed compatibility floor, configure probe, fixed-time
and restart strategy, compression and shuffle defaults, and whether
per-block-only delivery satisfies the reader contract. The full author's
question list is pending. Shared chunk and ownership decisions go to Cheng.

## Lane 3 — Native Zarr v3

### Scope and dependencies

**Author:** Jiheng. **ETA:** pending. Proposed `type: zarr` writes one v3 store
per stream with float32 fields, zstd and sharding by default, with float64
as an option. Lane 1 supplies the stream lifecycle, offsets, step counter,
key validation and the direct host-float32 path. Jiheng identified how the
existing sink and combine hook could support the core mechanism. Xi's
ordering still puts the lane 1 seam first. Proposed `ZARR=OFF` by default.
Current PNetCDF defaults to on for Linux and off for Apple. [Sink][sink] ·
[Writer][writer] · [Build options][build-options]

### Design and restart

Use `<output_dir>/<basename>.<file_id>.zarr/` with arrays per field and
coordinate, `dimension_names`, axis, units and long name metadata, and NaN
fill for unwritten data. Keep `[time, x1, x3, x2]` for slabs and propose
`[time, x1, face, x3, x2]` for the cubed sphere, leaving panel coordinates
unshifted and representing lon and lat as `[face, x3, x2]`. A 3×2 ruling
changes the index mapping without changing single-writer ownership. Write
float64 time, comparing its float32 cast against the default NetCDF time.
For fields missing an axis, use the blocks at index zero along that axis.
Static coordinates use the matching edge blocks. [Panel map][panel] ·
[Range and axes][axes] · [NetCDF dimensions and metadata][netcdf-layout]

Use one block-interior shard per time and face, with the proposed inner chunk
in the chunk shape and writer ownership inputs. `shards: block` is the default.
Smaller shards and overridden `chunks` must divide the block.
Keep one writer for each chunk by assigning
each whole shard to one block owner, with no root gather. Proposal for v1 is
to refuse unsupported keys
by name, including oversized shards, ghosts, face-grid fields, slices and
sums that break alignment, other codecs, and the ADIOS2 `engine` option. Proposed `compression` values
are `zstd` (the library default level), `zstd:<level>`, and `none`.
Decide whether to alias `double_precision` to `precision: float64`. Keep the
sink's internal end-of-step publication independent of the user combine
option.

Each block writes its shards by temporary file and rename. After the final
block of each process checks in, the ranks rendezvous and the root writes
the time chunk, atomically replaces each array's metadata and publishes
`time/zarr.json` last. Shared root failures propagate through the existing
status reduction. A reader using `len(time)` as its committed length can
slice arrays to that extent. A plain xarray open during successive renames
can encounter inconsistent lengths. A single consolidated metadata update
is an alternative pending a ruling and has v3 compatibility limits.
[Root rendezvous][root-combine] · [Zarr v3 metadata][zarr-spec]

A fresh run recreates the stream. After resume at restored `file_number=n`,
the root requires a time array with at least `n` steps and
`time[n-1] ≤` the resumed write time. It makes steps beyond `n` invisible
by shrinking metadata and overwrites retry shards whole. A store behind
the restart counter would raise an error naming the stream and counts.
The time check cannot catch every reorder of outputs because the counter
is restored by position. [Restart dump][restart-dump] ·
[Counter restore][restart-restore]

### Evidence and gates

**Reported Python model.** Jiheng modelled two float32 variables, six
8×8 panels, 24 blocks, six processes and four blocks per process. The model
used zarr-python 3.1.6, xarray 2026.9.0, shards `[1,6,1,4,4]`, inner chunks
`[1,6,1,2,2]` and zstd level 3. The author reported the following results
from a 456-line prototype script. Its invocation was not supplied.

| Check | Reported result |
| --- | --- |
| Shard ownership and encoding | 48 distinct keys per step, and 288/288 shard files identical to zarr-python with Morton-ordered inner chunks. C-order gave 0/288 byte-identical files with the same decoded values. Float32 values matched a NetCDF-4 `f4` write bit for bit by comparing unsigned 32-bit views. |
| Concurrent reader, 300 steps | Zero incomplete newest steps in 41 and 38 opens. The publish-before-write control exposed incomplete steps in 25/61 and 17/36 opens. |
| Crash and resume | Failed after writing step 9 without publishing it. Nine steps were visible with 48 orphan shards. Resuming from counter 7 produced 12 strictly increasing times from 0 to 5.5, with values matching each attempt's expected steps. |
| Size and xarray | The small `rho` chunks occupied 140,544 bytes versus 110,592 raw, despite zstd. xarray opened the plain and consolidated stores with sizes `{time:12, x1:6, face:6, x3:8, x2:8}`, float32 and attributes. |

The model did not measure SNAPy write cost, native distributed I/O or NFS and
Lustre visibility. Proposed gates cover CPU and CUDA NetCDF bitwise read-back,
xarray metadata, shard ownership in slab and cubed-sphere layouts with
multi-block processes, deterministic publication ordering with an injected
pause, restart with a store ahead of or behind the saved counter, and
existing output and schedule compatibility. Proposed distributed runs use
`torchrun` with 2 and 4 processes (including two blocks per process) and 6 and 3
for the six-panel runs. The proposed CI row enables `ZARR` and adds libzstd,
zarr≥3 and xarray. Measure write cost against Q3 after its budget is set.
[Parallel test registration][parallel-tests]

### Line estimate

Jiheng estimates 380–460 net sink and build lines for the proposed
in-house v3 writer (about 250 common), and 350–500 test lines. The
alternatives were estimated at 360–440 (zarrs FFI), 390–480 (TensorStore)
and 330–410 (libzarr), including build changes. The in-house option keeps
the library dependency to libzstd and uses an explicit shard encoder and
rename protocol. The FFI estimate assumes per-step handle recreation
without a resize API. TensorStore would require a C++20 boundary and has
untested reopen cost. The libzarr filesystem adapter would need an atomic
store wrapper. [FFI header][zarrs-header] · [TensorStore requirements][tensorstore] ·
[libzarr adapter][libzarr]

At the pinned source map revision, Jiheng reported baseline counts of 225
for `netcdf.cpp`, 178 for `pnetcdf.cpp` and 58 for `combine_netcdf.cpp`.
The draft used `grep -v '^\s*$' | grep -v '^\s*//' | wc -l` on each file.
The proposal counts net non-blank, non-comment lines under source and CMake
with tests and docs separate. The reported baseline command omits blank and
line-comment-only rows. [NetCDF][netcdf] · [PNetCDF][pnetcdf] · [Combine][combine]

### Questions

Resolve Q1, Q2 and Q6 and the default inner chunk with lane 6. Decide on the
committed-length reader rule or consolidated metadata, float64 time,
truncation errors and reordered schedules, v1 face-grid refusal or a
boundary shard, and precision-key compatibility. Verification of yaml-cpp
parsing the emitted JSON and filesystem visibility on NFS and Lustre is
pending.

## Lane 4 — Asynchronous output queue

### Scope and dependencies

**Author:** Xinyue. **ETA:** pending. Queue rank-local NetCDF and NCZarr
writes and native Zarr shards. ADIOS2 can use the proposed host path when
its write and `EndStep` are rank-local. Restart, budget, PNetCDF and
sinks that require device tensors run synchronously in the proposed
first version. The lane needs lane 1's
block-free context, lifecycle, dtype and device declaration, and a split
between rank-local I/O and collectives. The queue is off at depth zero.
`make_outputs` currently writes synchronously before resetting stats and
advancing counters. [Step loop][schedule] · [Writer][writer] ·
[PNetCDF][pnetcdf] · [Budget reduction][budget]

### Design and restart

Use one bounded FIFO and one I/O worker per process across all local
blocks and streams. Proposed block option `output_queue_depth` defaults to
zero, with depth two suggested for testing. The step thread blocks when
full and tracks the count and duration of blocked pushes. Each item owns
a host snapshot in reusable pinned buffers, an immutable write context,
an options snapshot, the time and the pre-increment `file_number`. Build
grid metadata once per stream if fixed. The step thread runs callbacks,
captures the state before stats reset or subsequent graph replay, casts
to the sink dtype and completes the copy on its current stream. The
worker touches neither CUDA nor live block data. The phase separation is
needed because output fields can be live views and single-block capture
uses global mode. Thread safety of metadata reads and stability of the
grid are hypotheses to confirm. [Live views][views] · [Reset stats][reset] ·
[Graph capture mode][capture] · [Coordinate setup][coordinates]

#### Snapshot and ADIOS2 handoff

Sihe and Xinyue propose using the pinned host snapshot with the ADIOS2
queue enabled. The step thread casts to float32 on the GPU unless
`precision: float64` was requested, completes the copy to pinned host
memory before enqueueing, and gives the worker that snapshot. Worker
`Put` and `EndStep` use host memory. With the queue off, device-direct
`Put` runs on the step thread in a CUDA-enabled ADIOS2 build. See the
[lane 5 CUDA paths](#adios2-cuda-paths). Whether the queue consults the
lane 1 per-sink dtype/device table to choose the snapshot remains a
Cheng ruling. See the kickoff exchange (`1796800824.501599` and
`1796800898.848159`). [CANOE-104 comment 10336][queue-agreement]

#### Collective ordering and drains

Under Q4 option A, the step thread runs all inter-rank collectives, including
Gloo, UCX, pinc and any MPI. Following local writes, it runs the deferred
NetCDF rendezvous at the next push or drain. The root worker merges the parts
and the step thread shares failures across ranks. The merge can appear one
output interval later than today or at a drain. Native Zarr uses rank-local
shard writes and root metadata publication after a step-thread rendezvous.
An alternative is a dedicated worker communicator with matching collective
ordering, cancellation and failure propagation, and `MPI_THREAD_MULTIPLE`
where real MPI is used. [Process group][process-group] ·
[Root rendezvous][root-combine] · [Current merge][combine]

Drain before a restart dump, at the end of a pass that dumped a restart,
at finalize before process-group shutdown, and at explicit `flush_outputs()`.
The step thread retains the existing counter and schedule-key semantics.
A worker failure stops later writes and is surfaced at the next push or
drain with rank, stream, path, number and time. Share failures in the
step-thread rendezvous so all ranks can exit. On stack unwinding the
destructor finishes local work where possible, with collective calls and
throwing reserved for the normal step-thread path. [Restart dump][restart-dump] ·
[Schedule keys][keys] · [Block finalize][block-finalize] ·
[Mesh finalize][mesh-finalize]

### Evidence and gates

**Reported copy timings.** Xinyue reports medians of 10 runs on a
Quadro RTX 4000 with torch 2.10.0+cu128 for a 270 MB float64 tensor.

| Copy | Median |
| --- | ---: |
| Pageable CPU float64 copy | 38.0 ms |
| Pinned CPU float64 copy | 20.6 ms |
| Device float32 cast then pinned CPU copy | 11.4 ms |
| Device clone | 1.5 ms |

For Straka at 1024×4096 with eight fields and ghosts, the draft calculates
`8 × 1030 × 4102 × 8 = 270,403,840` bytes (about 258 MiB) per float64 item
or about 129 MiB per float32 item. The calculated float64 payload is about
774 MiB at depth two with one item in flight. The source deck and the
copy test describe a payload envelope and microbenchmark. End-to-end
timings, memory at run time, the device clone hand-off and CI library
behavior still need validation. Xinyue also reports equal SHA-256 for two
identical-content NETCDF4 files written two seconds apart using
python-netCDF4 1.7.5, netCDF-C 4.10.1 and HDF5 2.2.0. The copy bench
invocation and hash command were absent from the draft. [Straka deck][straka-deck]

**Planned gates.** Compare the file lists at depth zero and two, then use `cmp` on
output payloads or on shard bytes and metadata. If CI's NetCDF library
varies in encoding, compare dimensions, attributes and values bitwise.
Exercise two ranks and multi-block runs, restart and flush semantics,
finalize cleanup, and rank-wide failure with a 60 s timeout. For a depth-one
queue with 20 pushes and a 50 ms mock sink, require all 20 contiguous
outputs and at least one blocked push. Run CUDA graph and eager comparisons
with one and several blocks, FP32 and FP64, and a dt change that forces
recapture. Capture equivalence with the CUDA-free worker remains a
hypothesis pending the [lane 5 equal-values gate](#adios2-cuda-equal-values-gate)
covering both ADIOS2 paths. For Q3, time Straka 1024×4096 with output
disabled, synchronous output and queued output at every step and at deck
cadence. Record medians
over 50 steps after 10 warm-up steps with `torch.cuda.synchronize()` around
timing, plus snapshot and blocked-push times. The draft proposes a one-GPU
and a two-rank run. [Output barrier test][barrier-test] ·
[Capture test][capture-test]

### Line estimate

About 300–415 source lines and 300–400 test lines. The estimate uses added
minus removed from `git diff --numstat <lane1-head>...HEAD` by directory
and excludes generated option includes from the source count. A worker
communicator could add about 100–150 source lines. Final counts depend on
how much write context and dtype work lands in lane 1.

### Questions

Resolve Q4 and Q3, the seam and lifetime of the block-free context, whether
dtype and device are declared per sink or stream, queue option placement,
and where root failure propagation and combine live. Confirm when Zarr
metadata publication and BP5 `EndStep` are collective, and what output
visibility drivers can rely on between drains. The
[lane 5 CUDA paths](#adios2-cuda-paths) give the proposed answer for
GPU-backed ADIOS2 output. Queue access to the lane 1 device table remains
open. [CANOE-104 comment 10336][queue-agreement]

## Lane 5 — ADIOS2

**Author:** Sihe. **ETA:** pending. The BP5 and SST proposals come from
Sihe’s two kickoff posts and the recovered standalone lane 5 section.

### Scope and dependencies

Use one `Adios2Sink` behind the lane 1 output seam. PR 1 adds the BP5 file
engine. PR 2 adds the SST streaming engine to the same sink. A deck selects
`type: adios2` and `engine: BP5` or `engine: SST`. BP5 is the proposed default,
and `engine_params` holds engine-specific parameters.
[CANOE-105 BP5][bp5-epic] · [CANOE-113 SST][sst-epic]

Lane 5 depends on the lane 1 sink lifecycle, per-sink dtype/device table,
and `precision` and `engine` deck keys. The proposed lifecycle is one open
per output stream, `begin_step(time)`, one deferred `Put` per field for
each block's selection, `end_step`, and `close` at finalization.

Require ADIOS2 2.10 or later. Add an `ADIOS2` build option, off by default, using the optional-output pattern from PNETCDF with `find_package(ADIOS2)` and `-DADIOS2OUTPUT`. A build without ADIOS2 would reject `type: adios2` at setup and name the unavailable format. Sihe reported that ADIOS2 was absent in the development environment and identified the serial PyPI `adios2` 2.13 wheel for readers and prototyping. The planned C++ sink CI job would build against ADIOS2 built from source with SNAPy’s `ADIOS2=ON`.

### Design and restart

#### ADIOS2 CUDA paths

Sihe and Xinyue's proposal uses the [lane 4 snapshot](#snapshot-and-adios2-handoff)
for a queued, rank-local ADIOS2 write. The step thread casts on the GPU to
float32 unless the stream requests `precision: float64`, then copies into
pinned host memory before enqueueing. The worker passes host memory to
`Put` and retains the snapshot through `EndStep`. With the queue disabled
and `ADIOS2_USE_CUDA` enabled, the step thread passes device memory to
`Put` as `MemorySpace::GPU` and completes `EndStep` on that thread.
The stream's requested precision applies to both paths. Whether the queue
reads the lane 1 per-sink dtype/device table is still open with Cheng.
[CANOE-104 comment 10336][queue-agreement]

#### PR 1 — BP5 file output

Follow the shared layout from lanes 2 and 3. Each field has one variable with logical global shape `[x1, x3, x2]` and block `Start` and `Count` derived from `output_block_location`. The Q2 ruling determines the cubed-sphere layout. A face-axis ruling would use lane 3’s layout verbatim. The alternative is the existing 3×2 panel layout. Slices, sums, columns, and scalars (kinds `p`, `f`, `z`, and `s`) use the corresponding lower-rank variables. Write x1, x2, x3 and face coordinates as global arrays once at step 0, store `time` as a per-step global scalar, and carry the axis and units text from `axis_text` as attributes. The proposal would reject `include_ghost_zones` to avoid overlapping writes. Ghost-zone handling is pending confirmation.

**Q7 — BP5 writer ownership is pending.** BP5 writes one `.bp` dataset per communicator. Sihe cites Jiheng’s finding that SNAPy ranks communicate through the Torch process group. An MPI-initialized SNAPy run for this design is unconfirmed. Sihe proposes shipping serial BP5 first, with each rank writing `<stream>.r<rank>.bp` and recording `start`, `count`, and `global_shape` attributes. An `index.json` would list the rank streams so the reader could assemble the logical global array directly from the stored selections, without a separate combine step. The alternative is one BP5 dataset per stream with every rank writing at its global offset. That requires an MPI-enabled ADIOS2 build, an MPI-initialized run, and a communicator whose ranks are mapped to SNAPy’s process-group world ranks. The ruling would decide whether the MPI form belongs in a CI-only job or a follow-up if the serial form ships first.

`begin_step` calls `BeginStep`. For deferred `Put`, the sink retains the frame tensors until `EndStep` returns. The expected BP5 visibility rule is that the step index is published last, so readers see complete steps. Confirm how readers detect a common complete step across the rank datasets. `close` calls `Close` to flush the index. The sink would rethrow ADIOS2 exceptions as `std::runtime_error` with the rank, stream, and step.

On BP5 restart, open with `Mode::Append` and take the existing step count from the engine. Keep the writer schedule (`file_number` and `next_time`) and the existing restart schedule keys. `adios2` would be an additional `file_type`. Report any stored steps after the restart time, keep them in the dataset, and have readers deduplicate by `time`.

#### PR 2 — SST streaming

Select `SetEngine("SST")` in the same sink and use the proposed defaults below.

| Engine parameter | Proposed default | Intended behavior |
| --- | --- | --- |
| `RendezvousReaderCount` | `0` | Open succeeds without waiting for a reader. |
| `QueueLimit` | `3` | Bound the queue to three steps. |
| `QueueFullPolicy` | `Discard` | A slow reader sees gaps in `time` while the writer keeps advancing. |
| `ReserveQueueLimit` | `1` | A late reader receives the latest available step. |
| `MarshalMethod` | `BP5` | Use the same step payload as the BP5 file engine. |
| `DataTransport` | `WAN` | Use the proposed WAN transport setting. |

The intended behavior is for the writer to continue if a reader exits and for `Close` to return at finalization even when no reader is attached. The proposed queue payload budget is `QueueLimit` × per-step payload. The queue cost and size must be evaluated against Q3. The proposed example attaches to a running Straka deck with `OpenTimeoutSecs` and prints the time and per-field minima and maxima for each received step. `examples/adios2_sst_reader.py` is Sihe’s Python option. The reader language for CI, Python bindings or C++, remains pending.

### Evidence and gates

**Source evidence.** At the cited commit, `Frame::to_host()` copies to CPU float64, `axis_text` provides axis metadata, and `output_block_location` maps cubed-sphere panels into a 3×2 layout. The source also shows the Torch process-group path and the existing restart schedule fields. This supports the proposed reuse of the layout and restart fields and the need for a direct float32 host path. `src/output/writer_core.cpp` [line 69](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.cpp#L69), [line 258](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.cpp#L258), and [line 274](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.cpp#L274). `src/layout/process_group.cpp` [line 239](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/layout/process_group.cpp#L239). `src/output/restart.cpp` [line 114](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/restart.cpp#L114) and `src/mesh/meshblock_restart.cpp` [line 106](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/mesh/meshblock_restart.cpp#L106).

**Planned gates.** The proposal supplies no executed ADIOS2 gate results. The comparisons and timing below describe the planned checks and their expected outcomes.

| Gate | Planned check |
| --- | --- |
| BP5 read-back and layout | In CI, write the two-block Straka deck and six-panel cubed-sphere deck with ADIOS2 and NetCDF side by side. Inspect BP5 with `bpls` and read with the ADIOS2 Python reader. Compare every variable bit for bit with NetCDF at float32 and under `precision: float64`. Use `bpls -D` to check for exactly one expected selection per writing block per step (with the proposed one-block-per-rank gate) and compare the assembled global array with the combined NetCDF output. For serial BP5, assemble using `index.json`. |
| CUDA | Run the [ADIOS2 equal-values gate](#adios2-cuda-equal-values-gate) with the queued host path and the synchronous device-direct path. |
| SST read-back | Run a ten-step Straka writer and reader as separate processes and compare the reader’s steps with BP5 output from the same run. |
| SST reader absence, failure, and backpressure | Measure on the L40S. With no reader, expect completion within noise of BP5 wall time. Kill the reader after step 3 and check that the writer finishes. Have a reader sleep for ten times the step time and check for gaps through `time` and for unchanged writer step time. |
| Existing output and restart | Compare NetCDF, PnetCDF, budget, and restart outputs for the test decks against main. Check that existing restart schedule keys stay unchanged. |
| Write cost (Q3) | Measure per-step wall time for Straka at 1024×4096 with BP5 on and off and with SST on and off. Set the write-cost threshold for lanes 3–5 before timing and report the results against it before adopting it as a gate. |

For the float64 comparison, the NetCDF reference at the cited revision uses `double_precision: true` to write `NC_DOUBLE`. [src/output/netcdf.cpp, line 108](https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/netcdf.cpp#L108).

#### ADIOS2 CUDA equal-values gate

Capture equivalence remains a hypothesis. In a build with
`ADIOS2_USE_CUDA`, run the same deck in eager and CUDA graph modes, with
the queue enabled for host snapshots and disabled for device-direct
writes. For both float32 and float64 output, require equal simulation
states between eager and graph at each step and bitwise-equal read-back
values across all four runs at the same precision. Exercise
single-block global-mode capture and a change in dt that forces
recapture. Verify that queued `Put` and `EndStep` use host memory on the
worker and that synchronous `Put` receives a device pointer on the step
thread. Results are pending.

### Line estimate

All counts are Sihe’s estimates. The CANOE-94 source metric counts net lines under `src`, omits blank and comment-only lines, and excludes tests and documentation. Sihe’s PR 1 subtotal includes the CMake estimate. If the CMake changes land outside `src`, the proposed source subtotal under the literal metric is about 245 lines, with about 25 additional build lines.

| Scope | Estimated source and build lines | Estimated test lines |
| --- | --- | --- |
| PR 1 — BP5 | `src/output/adios2.cpp` ≈220, registry and dispatch ≈10, deck keys ≈15, CMake option and discovery ≈25. Total ≈270 including CMake. | ≈180 |
| PR 2 — SST | Engine selection and parameters ≈60. The reader under `examples/` is outside the count. | ≈120 |
| Single-file MPI BP5, if ruled in | ≈40 additional source lines. | Pending scope |

### Questions

1. **Q7 — BP5 ownership.** Should serial per-rank BP5 with `index.json` be the READY form? Decide whether and where to take up single-file MPI BP5.
2. **Q3 — Write cost.** Set the acceptable per-step write cost for lanes 3–5 before timing and assess the proposed SST queue budget against it.
3. **SST example reader.** Choose Python bindings or C++ for the CI reader. [CANOE-114][sst-reader]
4. **Q2 — Cubed-sphere layout.** Decide between adopting lane 3’s face-axis layout verbatim and retaining the 3×2 panel layout.
5. **Ghost zones.** Confirm whether to reject `include_ghost_zones` for ADIOS2 because of overlapping global selections.

## Lane 6 — Website output

### Scope and dependencies

**Author contribution and ETA:** pending. Lane 6 stacks on lane 1 and has
a **256×256 horizontal chunk contract**, confirmed by Cheng in the kickoff
thread. The available proposal summary and lane 3 attachment identify the
per-face option. The author needs to confirm the product, format, reader
and intended deployment.

### Design and restart

Specify how the site receives the required 256×256 chunks and whether it
reads native Zarr with a face axis, per-face products, or another
representation. Confirm who writes each chunk and publishes metadata,
whether readers stitch per-block NCZarr, and what time or manifest
boundary marks a complete step. Supply restart and overwrite behavior
and how a browser reader handles partial output, cache invalidation and
changes in layout.

### Evidence and gates

Lane 6 measurements and commands are pending. Lane 3's local Python model
provides a compression overhead example and a publication test. Website
read latency, request counts, write cost at 256×256 and acceptance
thresholds are unavailable. The author needs to supply representative
reads and dataset sizes.

### Line estimate

Pending from the author, with source, build and tests counted separately.

### Questions

Resolve Q5 and the chunk-shape ruling with Cheng while preserving the
256×256 contract. Specify the product's face and block mapping, read
patterns, how its publisher interacts with lanes 2–4, and any release or
hosting requirements. [CANOE-111][q5] · [CANOE-115][chunk-ruling]

## Author inputs still needed

- **Lane 1:** authored interface, deck key and compatibility section,
  regression evidence, estimates and ETA.
- **Lane 2:** full section, exact read-back commands and raw receipts,
  CI versions, reader and restart details, and ETA.
- **Lanes 3–5:** confirm the lane-specific questions and supply any missing
  measurement commands and ETAs when Xi's trigger is met.
- **Lane 6:** authored section, confirmed file delivery, read workloads,
  store and publication design, planned gates, estimates and ETA.

[#424]: https://github.com/chengcli/snapy/pull/424
[#425]: https://github.com/chengcli/snapy/pull/425
[canoe-sprint]: https://fridica.atlassian.net/issues/?jql=sprint%20%3D%209
[canoe-order]: https://fridica.atlassian.net/browse/CANOE-100?focusedCommentId=10339
[queue-agreement]: https://fridica.atlassian.net/browse/CANOE-104?focusedCommentId=10336
[bp5-epic]: https://fridica.atlassian.net/browse/CANOE-105
[q1]: https://fridica.atlassian.net/browse/CANOE-107
[q2]: https://fridica.atlassian.net/browse/CANOE-108
[q3]: https://fridica.atlassian.net/browse/CANOE-109
[q4]: https://fridica.atlassian.net/browse/CANOE-110
[q5]: https://fridica.atlassian.net/browse/CANOE-111
[q6]: https://fridica.atlassian.net/browse/CANOE-112
[sst-epic]: https://fridica.atlassian.net/browse/CANOE-113
[sst-reader]: https://fridica.atlassian.net/browse/CANOE-114
[chunk-ruling]: https://fridica.atlassian.net/browse/CANOE-115
[source]: https://github.com/chengcli/snapy/commit/6a66fc02eadd131c31862e93c136a943a8b7df8d
[base]: https://github.com/chengcli/snapy/commit/b5d5aedc62efa27407b662739b7eeb926c703a37
[panel]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.cpp#L274-L294
[owner]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/layout/layout.hpp#L68-L77
[sink]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.hpp#L50-L60
[writer]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.cpp#L192-L215
[host-copy]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.cpp#L69-L76
[dispatch]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/mesh/meshblock.cpp#L165-L178
[schedule]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/mesh/meshblock_output.cpp#L33-L46
[keys]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/output_type.cpp#L14-L42
[restart-dump]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/restart.cpp#L89-L116
[restart-restore]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/mesh/meshblock_restart.cpp#L103-L107
[netcdf]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/netcdf.cpp#L28-L60
[netcdf-names]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/netcdf.cpp#L71-L83
[netcdf-layout]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/netcdf.cpp#L108-L195
[combine]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/combine_netcdf.cpp#L33-L68
[pnetcdf]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/pnetcdf.cpp#L64-L185
[build-options]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/CMakeLists.txt#L11-L18
[axes]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.cpp#L217-L272
[root-combine]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/writer_core.cpp#L296-L355
[parallel-tests]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/tests/CMakeLists.txt#L302-L307
[zarr-spec]: https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html
[zarrs-header]: https://github.com/zarrs/zarrs_ffi/blob/ce141aaa09f850ccb9db461549cd7324f89ff243/zarrs.h#L402-L450
[tensorstore]: https://github.com/google/tensorstore/blob/495a771c5e8f277dcfddb9297f8b4aeabdf1fe1d/docs/installation.rst#L205-L249
[libzarr]: https://github.com/kharchenkolab/libzarr/blob/18e538c51697785506401a760892d0e2f4534b9c/include/libzarr/adapters/filesystem_store.hpp#L92-L100
[budget]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/diagnostics/budget.cpp#L263-L270
[views]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/load_hydro_output_data.cpp#L40-L77
[reset]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/output/output_type.cpp#L159-L170
[capture]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/mesh/stage_executor.cpp#L1072-L1073
[coordinates]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/coord/coordinate.cpp#L358-L363
[process-group]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/layout/process_group.cpp#L127-L132
[block-finalize]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/mesh/meshblock_output.cpp#L54-L96
[mesh-finalize]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/src/mesh/mesh.cpp#L558-L561
[barrier-test]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/tests/test_output_barrier.cpp#L62-L82
[capture-test]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/tests/test_mesh_capture.cpp#L140-L170
[straka-deck]: https://github.com/chengcli/snapy/blob/6a66fc02eadd131c31862e93c136a943a8b7df8d/examples/straka.yaml#L50-L55
