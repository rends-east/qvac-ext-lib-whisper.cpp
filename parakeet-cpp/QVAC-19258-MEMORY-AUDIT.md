# QVAC-19258 — Parakeet-cpp memory audit (work in progress)

This file is the working notebook for the QVAC-19258 audit. Anything an
agent or developer needs to retake this work without prior context is in
here: scope, what we already discovered on macOS, the open questions, and
the exact next steps to run on Linux.

## TL;DR (status as of 2026-05-27, end of macOS session)

- Branch: `QVAC-19258/audit-parakeet-cpp-memory` (this repo, upstream
  `tetherto/qvac-ext-lib-whisper.cpp`).
- The audit harness `test/test_memory_lifecycle.cpp` is in place and
  registered with CTest (label `memory`), plus a new global CMake
  option `PARAKEET_SANITIZE=address|undefined|leak|thread` (semicolon
  list).
- macOS arm64 result on CTC transcribe (50 cycles, RelWithDebInfo, CPU
  backend): drift is **0.20 MiB / iter and plateaus** after ~15 cycles.
  `leaks --atExit` reports **0 leaks** at process exit.
- The initial alarm (7 MiB / iter under ASAN) turned out to be **ASAN
  overhead inflating per-allocation footprint**, not a real leak.
- After the first Engine is destroyed, ~50 MiB stays resident
  permanently. We have **strong evidence (live allocs reachable, 0
  leaks)** that this is global cache state (Metal MTLLibrary, ggml
  backend registry, OpenMP TLS, Accelerate framework, ggml quant
  tables), not leaked memory.
- Open question that mac cannot answer: **which cache holds those 50
  MiB exactly**. macOS LSAN is unavailable on arm64; Valgrind is
  unavailable on arm64; `leaks` is incompatible with ASAN. Linux LSAN
  + Valgrind will give us the call stacks we need.
- Other open paths: model swap (CTC ↔ TDT), the streaming sessions,
  cancel-mid-call, destroy-without-finalize, and the TDT / EOU /
  Sortformer code paths. The harness already supports every mode; we
  just have not run them at scale yet.

## Ticket scope (QVAC-19258)

> [Parakeet] Evaluate and fix memory issues in parakeet-cpp
>
> Audit `parakeet-cpp` for memory leaks, incomplete teardown, and high
> peak RSS/VRAM during inference. Fix confirmed issues and document
> expected memory behavior.

The library lives in this repo (`parakeet-cpp/`). Consumers: the
`qvac` monorepo's `packages/transcription-parakeet` (Node/Bare addon).

Three deliverables expected:
1. Audit + harness — confirm or refute the leak / peak claims with data.
2. Fixes — separate PRs for any confirmed bug, each with regression
   tests.
3. Documentation — expected memory footprint, cache retention policy,
   threading and lifetime contracts.

## Branch state (what is on this branch)

Two files touched, both intentional:

- `parakeet-cpp/CMakeLists.txt` — adds the `PARAKEET_SANITIZE` cache
  variable. When non-empty it injects `-fsanitize=<list>` through
  `add_compile_options` + `add_link_options` globally (libparakeet +
  bundled ggml + tests + executables), plus `-fno-omit-frame-pointer
  -g` and `-O1` when no `CMAKE_BUILD_TYPE` is set, so stack traces and
  leak attribution are usable. Empty disables.
- `parakeet-cpp/test/test_memory_lifecycle.cpp` — the harness. Single
  binary, six `--mode` values:
  - `transcribe` — load Engine, transcribe wav, destroy. Repeat N
    times. Default for CTC / TDT / EOU.
  - `stream` — load Engine, `stream_start`, feed PCM in chunks, call
    `finalize()`, destroy.
  - `diarize` — load Sortformer Engine, `diarize(wav)`, destroy.
  - `swap` — alternate between `--model` and `--swap-model` on each
    iteration. Forces full unload + reload of weights.
  - `cancel` — start `transcribe` on a worker thread, call `cancel()`
    50 ms later from main, join, destroy.
  - `destroy-no-finalize` — `stream_start`, feed PCM, drop the session
    without `finalize()`. Documented to drop the tail, must not leak.

  Per cycle the harness samples RSS (mach `task_basic_info` on Apple,
  `/proc/self/status` on Linux, `GetProcessMemoryInfo` on Windows),
  calls `release_allocator_pages()` (mac
  `malloc_zone_pressure_relief`, Linux `malloc_trim(0)`, Windows
  `SetProcessWorkingSetSize`), re-samples RSS, and prints a verbose
  per-iter line with `pre`, `post_raw`, `post_relief`, `released`,
  and `delta` vs the previous iter. Drift is measured from the
  first post-warmup sample (default `--warmup 2`) to the last sample.

  Eight CTest registrations under the `memory` label (CTC / TDT /
  EOU transcribe, Sortformer diarize, CTC stream / cancel /
  destroy-no-finalize, CTC↔TDT swap), each at 20 cycles by default.

## Findings to date (macOS, M1 Ultra)

All runs use the q8_0 GGUFs from the qvac monorepo, symlinked into
`parakeet-cpp/models/`. Sample audio is `test/samples/jfk.wav`
(transcription) or `diarization-sample-16k.wav` (Sortformer). CPU
backend (`n_gpu_layers=0`), Metal still registers in the
`ggml-backend` registry but is never used to dispatch.

### Run 1: Debug + ASAN, CTC transcribe, 5 cycles
Smoke run that validated wiring. ASAN reported no errors. RSS drift
~135 MiB over 5 cycles. Looked alarming. **In retrospect, ~80% of
that drift is ASAN shadow memory / redzones, not a real leak.**

### Run 2: Debug + ASAN, CTC transcribe, 20 cycles, warmup=2
```
drift_after_warmup = 121.70 MiB over 18 cycles  (7.159 MiB/iter)
post_destroy_last  = 401.42 MiB
post_load_peak     = 420.77 MiB
```
Pattern: monotonic-with-noise. Occasional dips of 40-50 MiB but the
ceiling kept climbing. Still mostly ASAN inflation.

### Run 3: Debug + ASAN, CTC transcribe, 10 cycles, with allocator
pressure relief after each destroy
```
released (every iter) = 0.00 MiB
```
The macOS jemalloc-style allocator returned zero pages to the
kernel when asked. **This rules out "allocator retention".** The
memory really is referenced by live pointers at the time we sample.

### Run 4: RelWithDebInfo (no ASAN), CTC transcribe, 10 cycles
```
drift_after_warmup = 5.09 MiB over 8 cycles  (0.73 MiB/iter)
post_destroy_last  = 79.67 MiB
post_load_peak     = 79.67 MiB
```
**Dropped from 7 MiB/iter to 0.7 MiB/iter just by removing ASAN.**
Confirms most of the earlier number was sanitizer overhead.

### Run 5: RelWithDebInfo, CTC transcribe, 50 cycles, warmup=2
```
drift_after_warmup = 9.50 MiB over 48 cycles  (0.202 MiB/iter)
post_destroy_last  = 73.62 MiB
post_load_peak     = 73.62 MiB
```
**The reveal.** Drift per-iter falls as we sample longer — that means
it is NOT monotonic. Looking at the per-iter trace:
```
iter  2: post=64.12 MiB
iter 14: post=72.34 MiB   <- last real growth
iter 21..28: post=72.44 MiB (delta=+0.00 for 7 consecutive iters)
iter 29: post=73.55 MiB   <- isolated +1.11 spike (jemalloc large-pool?)
iter 30..49: post in [73.55, 73.62] (deltas in microMiB)
```
**Steady-state, with occasional sub-MiB spikes.** Caches saturate
around iter ~15 and the system plateaus.

### Run 6: `leaks --atExit` on the RelWithDebInfo build, 5 cycles
```
Process 62855: 3859 nodes malloced for 679 KB
Process 62855: 0 leaks for 0 total leaked bytes.
```
Apple `leaks` traverses the live heap from the roots and reports
anything not reachable from any pointer. **Zero. Every live alloc is
referenced.**

### What the ~50 MiB sitting after the first destroy actually is

Pre-load RSS is ~8 MiB. After the first `transcribe → destroy` cycle
the RSS sits at ~57 MiB and never drops below that for the rest of the
process lifetime. The GGUF weights themselves come in via `mmap`, so
`gguf_free()` calls `munmap` and removes them from RSS. The 50 MiB
that stay are global process state, our best-effort breakdown:

| Component                                  | ~size   | Liberable?                                |
| ------------------------------------------ | ------- | ----------------------------------------- |
| Metal MTLLibrary (the 10 s cold compile)   | 10-15 MiB | Not while the process lives (Apple)     |
| `ggml-backend` device registry             | 5 MiB   | Theoretically yes, ggml has no unregister API yet |
| OpenMP thread pool + TLS                   | 5-10 MiB | `omp_destroy_lock` is global, rarely used |
| Accelerate / BLAS framework dyld state     | 10 MiB  | Loaded into dyld cache; not unloadable    |
| ggml internal quant tables + scratch       | 5 MiB   | `ggml_quantize_free()` releases this      |
| Heap fragmentation (jemalloc)              | 5 MiB   | `malloc_zone_pressure_relief` already returned 0 |

The teardown path in `src/parakeet_ctc.cpp::ParakeetCtcModel::Impl::~Impl()`
itself looks correct on inspection: encoder graph cache cleared,
`weights_buffer` freed, `ctx` + `gguf` freed, then `backend_blas`,
`backend_gpu`, `backend_cpu` freed. `Engine`'s `Impl` is owned by
`std::unique_ptr<Impl>`, but `ParakeetCtcModel::impl` is a
`std::shared_ptr<Impl>` — a future audit step is to confirm nothing
else (graph caches, `Engine` move/copy semantics, downstream
`*RuntimeWeights`) keeps a stray reference.

## What we still need to know (the questions Linux will answer)

1. **Which global cache exactly owns those 50 MiB?**
   LSAN at process exit will print every "still reachable" allocation
   with the full call stack to `malloc`. We will see whether the
   biggest chunks come from `ggml_backend_load_all`, `ggml_metal_init`
   (won't fire on Linux — useful negative control), the OpenMP runtime,
   or somewhere in `parakeet_ctc.cpp` we missed.

2. **Does the plateau hold under model swap?**
   The macOS data only covers `--mode transcribe` with one model. The
   stress test for lifetime is `--mode swap` alternating CTC and TDT
   — different weights, different decoder paths (TDT runtime, LSTM
   state), different `prepare_runtime` calls. If the plateau holds
   there, the lifecycle is genuinely clean.

3. **Do the streaming sessions release everything?**
   `--mode stream` (finalize then destroy) and especially
   `--mode destroy-no-finalize` (the documented "session dropped
   without finalize, tail audio lost" path) should leak nothing.

4. **Does `cancel()` mid-call leave any state?**
   `--mode cancel`. The threading contract in `engine.h` says
   `cancel()` is safe from any thread; we want to confirm that the
   cancelled call's intermediate buffers are released when the worker
   returns.

5. **Do the GPU backends (Vulkan / OpenCL) behave the same?**
   macOS only exercises Metal (and only at init time, never at
   dispatch since `n_gpu_layers=0` was used). On Linux with a GPU we
   should re-run with `--n-gpu-layers 99` against Vulkan and / or
   OpenCL.

6. **Does `GGML_BACKEND_DL=ON` (dynamic backend .so loading) behave
   the same?** This is the mode Android and Linux production builds
   ship with. macOS uses static linking. Vulkan / OpenCL .so unload
   semantics could differ.

## Linux work plan (paso a paso)

Tooling that becomes available on Linux:

- **LSAN** (LeakSanitizer) — works in tandem with ASAN on x86_64 and
  aarch64. Prints "still reachable" + "definitely lost" with stacks.
- **Valgrind / Memcheck / Massif** — works on x86_64 fully; arm64
  works for most cases. Massif graphs peak heap by allocation site
  over time, complementary to RSS-based drift.
- **OpenMP / glibc heap profiling** — `MALLOC_TRACE`, `mtrace`.
- **Vulkan + OpenCL** GPU backends (if the box has a GPU).
- **`GGML_BACKEND_DL=ON`** by default on Linux non-Apple builds, so we
  exercise the dynamic-.so loading path automatically.

### 0. Pull the branch
```
git clone https://github.com/tetherto/qvac-ext-lib-whisper.git
cd qvac-ext-lib-whisper/parakeet-cpp
git fetch origin QVAC-19258/audit-parakeet-cpp-memory
git checkout QVAC-19258/audit-parakeet-cpp-memory
```

### 1. ggml subtree + model fixtures
```
bash scripts/setup-ggml.sh
mkdir -p models
# Either copy from the qvac monorepo if you have it locally,
# or download q8_0 GGUFs from the registry / S3 mirror that the
# qvac packages/transcription-parakeet uses. Required files:
#   models/parakeet-ctc-0.6b.q8_0.gguf
#   models/parakeet-tdt-0.6b-v3.q8_0.gguf
#   models/parakeet_realtime_eou_120m-v1.q8_0.gguf
#   models/diar_sortformer_4spk-v1.q8_0.gguf
```

### 2. Sanitizer build (ASAN + LSAN + UBSAN, CPU-only)
```
cmake -S . -B build-asan \
  -DCMAKE_BUILD_TYPE=Debug \
  -DPARAKEET_SANITIZE='address;undefined' \
  -DPARAKEET_BUILD_TESTS=ON \
  -DPARAKEET_BUILD_EXAMPLES=OFF \
  -DPARAKEET_BUILD_EXECUTABLES=OFF
cmake --build build-asan --target test-memory-lifecycle -j$(nproc)
```
Notes:
- LSAN is enabled by default by ASAN at runtime on Linux. Do NOT set
  `detect_leaks=0` like we had to on mac. Use
  `LSAN_OPTIONS='print_suppressions=0,report_objects=1'`
  to get one block per leak.
- If you also want UBSAN (worth catching things like the
  `static_cast<size_t>(int)` casts in the encoder paths), the build
  above already includes it. Add `'thread'` instead if you want TSAN
  for the `cancel()` race investigation, but TSAN is mutually
  exclusive with ASAN — separate build dir.

### 3. RelWithDebInfo baseline (matches what we ran on mac)
```
cmake -S . -B build-rel \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DPARAKEET_BUILD_TESTS=ON \
  -DPARAKEET_BUILD_EXAMPLES=OFF \
  -DPARAKEET_BUILD_EXECUTABLES=OFF
cmake --build build-rel --target test-memory-lifecycle -j$(nproc)
```

### 4. The actual runs

For every run save the output to `/tmp/memlife.<mode>.<build>.log` so
we can diff and graph across platforms.

CTC transcribe 50 cycles, RelWithDebInfo (matches mac Run 5):
```
./build-rel/test-memory-lifecycle \
  --model models/parakeet-ctc-0.6b.q8_0.gguf \
  --wav test/samples/jfk.wav \
  --mode transcribe --cycles 50 --warmup 2 \
  --rss-drift-mb-max 10000 --verbose \
  | tee /tmp/memlife.transcribe-ctc.rel.linux.log
```

CTC transcribe ASAN+LSAN, 10 cycles (fewer because ASAN is slower):
```
LSAN_OPTIONS='print_suppressions=0,report_objects=1' \
ASAN_OPTIONS='detect_leaks=1,abort_on_error=0,halt_on_error=0' \
  ./build-asan/test-memory-lifecycle \
    --model models/parakeet-ctc-0.6b.q8_0.gguf \
    --wav test/samples/jfk.wav \
    --mode transcribe --cycles 10 --warmup 2 \
    --rss-drift-mb-max 10000 --verbose \
    > /tmp/memlife.transcribe-ctc.asan.linux.log 2>&1
```
The LSAN report at exit is the prize. Look at the head:
```
==12345== LeakSanitizer: detected memory leaks
Direct leak of 9876 byte(s) in 3 object(s) allocated from:
    #0 0x...  malloc ...
    #1 0x...  ggml_backend_load_all ...
    #2 0x...  parakeet::ensure_backends_loaded ...
    ...
SUMMARY: AddressSanitizer: 9876 byte(s) leaked in 3 allocation(s).
```
"Direct leak" = orphaned. "Indirect leak" = reachable from a leaked
object. "Still reachable" (printed only with `--print-stacks=true`
explicitly) = our suspected global cache. We want all three buckets
in the log.

Swap stress (the test the macOS work did not cover):
```
./build-rel/test-memory-lifecycle \
  --model models/parakeet-ctc-0.6b.q8_0.gguf \
  --swap-model models/parakeet-tdt-0.6b-v3.q8_0.gguf \
  --wav test/samples/jfk.wav \
  --mode swap --cycles 40 --warmup 2 \
  --rss-drift-mb-max 10000 --verbose \
  | tee /tmp/memlife.swap.rel.linux.log
```
If this also plateaus, we have very strong evidence the lifecycle
is clean. If it keeps climbing, we have a swap-specific leak — likely
in `tdt_prepare_runtime` (called per Engine construction for TDT
GGUFs), `eou_prepare_runtime`, or in the cache key in
`encoder_graphs` (which may not invalidate across models).

Streaming + destroy-no-finalize:
```
./build-rel/test-memory-lifecycle \
  --model models/parakeet-ctc-0.6b.q8_0.gguf \
  --wav test/samples/jfk.wav \
  --mode stream --cycles 30 --warmup 2 --verbose \
  | tee /tmp/memlife.stream-ctc.rel.linux.log

./build-rel/test-memory-lifecycle \
  --model models/parakeet-ctc-0.6b.q8_0.gguf \
  --wav test/samples/jfk.wav \
  --mode destroy-no-finalize --cycles 30 --warmup 2 --verbose \
  | tee /tmp/memlife.destroy-no-finalize.rel.linux.log
```

Cancel:
```
./build-rel/test-memory-lifecycle \
  --model models/parakeet-ctc-0.6b.q8_0.gguf \
  --wav test/samples/jfk.wav \
  --mode cancel --cycles 30 --warmup 2 --verbose \
  | tee /tmp/memlife.cancel.rel.linux.log
```

TDT / EOU / Sortformer transcribe-diarize (each 20 cycles):
```
for m in tdt eou; do
  ./build-rel/test-memory-lifecycle \
    --model models/parakeet-${m}* --wav test/samples/jfk.wav \
    --mode transcribe --cycles 20 --warmup 2 --verbose \
    | tee /tmp/memlife.transcribe-${m}.rel.linux.log
done

./build-rel/test-memory-lifecycle \
  --model models/diar_sortformer_4spk-v1.q8_0.gguf \
  --wav test/samples/diarization-sample-16k.wav \
  --mode diarize --cycles 20 --warmup 2 --verbose \
  | tee /tmp/memlife.diarize-sortformer.rel.linux.log
```

### 5. Optional: Massif (heap peak attribution)
```
valgrind --tool=massif \
  --pages-as-heap=yes \
  --massif-out-file=/tmp/massif.transcribe-ctc.out \
  ./build-rel/test-memory-lifecycle \
    --model models/parakeet-ctc-0.6b.q8_0.gguf \
    --wav test/samples/jfk.wav \
    --mode transcribe --cycles 10 --warmup 1
ms_print /tmp/massif.transcribe-ctc.out | head -200
```

### 6. Optional: GPU backends (only if the box has a GPU)
```
# Vulkan
cmake -S . -B build-rel-vk \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGGML_VULKAN=ON \
  -DPARAKEET_BUILD_TESTS=ON
cmake --build build-rel-vk --target test-memory-lifecycle -j$(nproc)
./build-rel-vk/test-memory-lifecycle \
  --model models/parakeet-ctc-0.6b.q8_0.gguf \
  --wav test/samples/jfk.wav \
  --mode transcribe --cycles 30 --warmup 2 \
  --n-gpu-layers 99 --verbose \
  | tee /tmp/memlife.transcribe-ctc.vk.linux.log
```
Same for `-DGGML_OPENCL=ON` if available.

## What to report back

For each run, paste back:
- The full `memory-lifecycle:` summary block (last ~10 lines).
- The per-iter trace if it shows anything not flat.
- For ASAN+LSAN runs, the LSAN report (everything between
  `==XXXXX== LeakSanitizer: detected memory leaks` and the final
  `SUMMARY:`).
- For Massif, the `ms_print` head with the snapshots table.

Key questions to score each run against:
- Does drift plateau the way mac transcribe did, or does it grow
  monotonically?
- Do the LSAN call stacks for "still reachable" point at our code
  (`parakeet::*`) or at upstream (`ggml_*`, `omp_*`, `vk_*`, ...)?
- Is the peak RSS in line with model size + a fixed cache overhead?

## Decisions still pending (do not need to be made before running Linux)

1. Add a `parakeet::shutdown()` API that releases the bits that ggml
   does expose (`ggml_quantize_free`, plus whatever LSAN identifies on
   Linux as our own). Expected payoff ~5-10 MiB. Low risk.
2. Document a "reuse the Engine, do not load/destroy per request"
   contract in `include/parakeet/engine.h`. Probably the highest-value
   change regardless of the rest of the audit.
3. Decide whether the `std::shared_ptr<Impl>` on `ParakeetCtcModel`
   should become a `unique_ptr`. Audit any helper that takes a copy of
   `model.impl` and see if it can take a raw pointer or reference
   instead.
4. Add an opt-in CTest invocation with sanitizers in CI (e.g. a
   nightly job that runs `ctest -L memory` on a sanitizer build) so
   regressions are caught early.

## Raw runs on macOS for cross-checking

Hardware: M1 Ultra, macOS 26.5. Commit
`f8af247e` (master) + this branch.

Run 5 (RelWithDebInfo, CTC transcribe, 50 cycles, warmup=2),
abbreviated:
```
iter   0 [warm]: pre=8.78 MiB   post=57.36 MiB   delta=+0.00 MiB
iter   1 [warm]: pre=57.36 MiB  post=62.34 MiB   delta=+4.98 MiB
iter   2 [meas]: pre=62.34 MiB  post=64.12 MiB   delta=+1.78 MiB
iter   3 [meas]: pre=64.12 MiB  post=64.22 MiB   delta=+0.09 MiB
iter   5 [meas]: pre=64.28 MiB  post=65.36 MiB   delta=+1.08 MiB
iter  13 [meas]: pre=65.50 MiB  post=69.08 MiB   delta=+3.58 MiB
iter  14 [meas]: pre=69.08 MiB  post=72.34 MiB   delta=+3.27 MiB
iter  21..28 [meas]: 72.44 MiB (delta=+0.00 for 7 consecutive iters)
iter  29 [meas]: pre=72.44 MiB  post=73.55 MiB   delta=+1.11 MiB
iter  30..49 [meas]: 73.55..73.62 MiB (deltas in microMiB)

memory-lifecycle: rss_post_destroy_after_warmup = 64.12 MiB
memory-lifecycle: rss_post_destroy_last         = 73.62 MiB
memory-lifecycle: rss_post_load_peak            = 73.62 MiB
memory-lifecycle: rss_drift_after_warmup        = 9.50 MiB over 48 cycles (0.202 MiB/iter)
memory-lifecycle: PASS
```

`leaks --atExit` on the same build, 5 cycles:
```
Process 62855: 3859 nodes malloced for 679 KB
Process 62855: 0 leaks for 0 total leaked bytes.
```

Run 3 (Debug + ASAN, CTC transcribe, 10 cycles, with allocator pressure
relief), abbreviated:
```
iter   0..9: released = 0.00 MiB (every cycle)
delta sequence (post-relief): +0.00, +62.75, +6.97, +22.20, +16.61,
                              +23.33, +22.83, +16.44, +7.44, -8.44 MiB
```
The pressure relief returning zero is the data point that rules out
allocator retention and motivates the LSAN run on Linux.
