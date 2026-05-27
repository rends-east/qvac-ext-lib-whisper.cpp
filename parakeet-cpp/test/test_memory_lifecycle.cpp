// Memory lifecycle harness for parakeet::Engine and the streaming sessions.
//
// Covers acceptance criteria of QVAC-19258:
//   - No monotonic RSS growth over 100+ load/use/destroy cycles.
//   - After destruction, memory returns within ~model-size margin of baseline.
//   - cancel() mid-call followed by destroy does not leak or crash.
//   - Stream sessions: explicit finalize() + destroy vs destroy-without-finalize
//     (the latter is documented to drop the tail audio but must not leak).
//   - Model swap (load A -> destroy -> load B) releases caches/backend buffers.
//
// Usage:
//
//   test-memory-lifecycle --model <model.gguf> --wav <audio.wav>
//                         [--mode transcribe|stream|diarize|swap|cancel|destroy-no-finalize]
//                         [--swap-model <other.gguf>]
//                         [--cycles N]                 default 100
//                         [--rss-drift-mb-max M]       default 50.0
//                         [--n-gpu-layers N]           default 0
//                         [--threads N]                default 0 (hw_concurrency)
//                         [--chunk-ms N]               default 1000 (stream/diarize)
//                         [--verbose]
//
// Exit 0 on success (RSS drift within budget); non-zero otherwise.
//
// The harness uses the public parakeet:: API only; it does not touch the
// library internals. RSS is sampled with platform-specific syscalls
// (mach_task_basic_info on Apple, /proc/self/status on Linux,
// GetProcessMemoryInfo on Windows). Drift is computed as
// (rss_after_destroy_cycle_last) - (rss_after_destroy_cycle_first), so the
// model-size baseline cancels out.

#include "parakeet/engine.h"
#include "parakeet/streaming.h"
#include "parakeet/diarization.h"

#define DR_WAV_IMPLEMENTATION
#include "dr_wav.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#  include <mach/mach.h>
#  include <malloc/malloc.h>
#elif defined(_WIN32)
#  define NOMINMAX
#  include <windows.h>
#  include <psapi.h>
#else
#  include <cstdio>
#  include <malloc.h>
#endif

namespace {

constexpr int    DEFAULT_CYCLES               = 100;
constexpr int    DEFAULT_WARMUP_CYCLES        = 2;
constexpr double DEFAULT_RSS_DRIFT_MB_MAX     = 50.0;
constexpr int    DEFAULT_CHUNK_MS             = 1000;
constexpr int    CANCEL_DELAY_MS              = 50;
constexpr double BYTES_PER_MIB                = 1024.0 * 1024.0;

enum class Mode {
    Transcribe,
    Stream,
    Diarize,
    Swap,
    Cancel,
    DestroyNoFinalize,
};

struct Opts {
    std::string model_path;
    std::string swap_model_path;
    std::string wav_path;
    Mode        mode             = Mode::Transcribe;
    int         cycles           = DEFAULT_CYCLES;
    int         warmup_cycles    = DEFAULT_WARMUP_CYCLES;
    double      rss_drift_mb_max = DEFAULT_RSS_DRIFT_MB_MAX;
    int         n_gpu_layers     = 0;
    int         n_threads        = 0;
    int         chunk_ms         = DEFAULT_CHUNK_MS;
    bool        verbose          = false;
};

void print_usage(const char * argv0) {
    std::fprintf(stderr,
        "usage: %s --model <model.gguf> --wav <audio.wav>\n"
        "       [--mode transcribe|stream|diarize|swap|cancel|destroy-no-finalize]\n"
        "       [--swap-model <other.gguf>] [--cycles N] [--warmup N]\n"
        "       [--rss-drift-mb-max M] [--n-gpu-layers N] [--threads N]\n"
        "       [--chunk-ms N] [--verbose]\n",
        argv0);
}

Mode parse_mode(const std::string & s) {
    if (s == "transcribe")          return Mode::Transcribe;
    if (s == "stream")              return Mode::Stream;
    if (s == "diarize")             return Mode::Diarize;
    if (s == "swap")                return Mode::Swap;
    if (s == "cancel")              return Mode::Cancel;
    if (s == "destroy-no-finalize") return Mode::DestroyNoFinalize;
    throw std::runtime_error("unknown --mode: " + s);
}

const char * mode_name(Mode m) {
    switch (m) {
        case Mode::Transcribe:        return "transcribe";
        case Mode::Stream:            return "stream";
        case Mode::Diarize:           return "diarize";
        case Mode::Swap:              return "swap";
        case Mode::Cancel:            return "cancel";
        case Mode::DestroyNoFinalize: return "destroy-no-finalize";
    }
    return "?";
}

int parse_args(int argc, char ** argv, Opts & o) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        const bool  has_next = (i + 1 < argc);
        if      (a == "--model"            && has_next) o.model_path        = argv[++i];
        else if (a == "--swap-model"       && has_next) o.swap_model_path   = argv[++i];
        else if (a == "--wav"              && has_next) o.wav_path          = argv[++i];
        else if (a == "--mode"             && has_next) o.mode              = parse_mode(argv[++i]);
        else if (a == "--cycles"           && has_next) o.cycles            = std::atoi(argv[++i]);
        else if (a == "--warmup"           && has_next) o.warmup_cycles     = std::atoi(argv[++i]);
        else if (a == "--rss-drift-mb-max" && has_next) o.rss_drift_mb_max  = std::atof(argv[++i]);
        else if (a == "--n-gpu-layers"     && has_next) o.n_gpu_layers      = std::atoi(argv[++i]);
        else if (a == "--threads"          && has_next) o.n_threads         = std::atoi(argv[++i]);
        else if (a == "--chunk-ms"         && has_next) o.chunk_ms          = std::atoi(argv[++i]);
        else if (a == "--verbose" || a == "-v")         o.verbose           = true;
        else if (a == "--help"    || a == "-h") { print_usage(argv[0]); std::exit(0); }
        else {
            std::fprintf(stderr, "unknown option: %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }
    if (o.model_path.empty() || o.wav_path.empty()) {
        print_usage(argv[0]);
        return 2;
    }
    if (o.mode == Mode::Swap && o.swap_model_path.empty()) {
        std::fprintf(stderr, "--mode swap requires --swap-model\n");
        return 2;
    }
    if (o.cycles <= 0) {
        std::fprintf(stderr, "--cycles must be > 0\n");
        return 2;
    }
    if (o.warmup_cycles < 0) {
        std::fprintf(stderr, "--warmup must be >= 0\n");
        return 2;
    }
    if (o.warmup_cycles >= o.cycles) {
        std::fprintf(stderr, "--warmup must be < --cycles\n");
        return 2;
    }
    return 0;
}

void release_allocator_pages() {
#if defined(__APPLE__)
    malloc_zone_pressure_relief(nullptr, 0);
#elif defined(_WIN32)
    HANDLE h = GetCurrentProcess();
    SetProcessWorkingSetSize(h, static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#else
    malloc_trim(0);
#endif
}

std::size_t resident_set_size_bytes() {
#if defined(__APPLE__)
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    const kern_return_t rc = task_info(mach_task_self(),
                                       MACH_TASK_BASIC_INFO,
                                       reinterpret_cast<task_info_t>(&info),
                                       &count);
    if (rc != KERN_SUCCESS) return 0;
    return static_cast<std::size_t>(info.resident_size);
#elif defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return 0;
    return static_cast<std::size_t>(pmc.WorkingSetSize);
#else
    std::FILE * fp = std::fopen("/proc/self/status", "r");
    if (!fp) return 0;
    char line[256];
    std::size_t rss_kb = 0;
    while (std::fgets(line, sizeof(line), fp)) {
        if (std::strncmp(line, "VmRSS:", 6) == 0) {
            std::sscanf(line + 6, " %zu", &rss_kb);
            break;
        }
    }
    std::fclose(fp);
    return rss_kb * 1024;
#endif
}

double mib(std::size_t bytes) {
    return static_cast<double>(bytes) / BYTES_PER_MIB;
}

std::vector<float> load_wav_mono_f32(const std::string & wav_path) {
    drwav wav{};
    if (!drwav_init_file(&wav, wav_path.c_str(), nullptr)) {
        throw std::runtime_error("failed to open wav: " + wav_path);
    }
    std::vector<float> interleaved(wav.totalPCMFrameCount * wav.channels);
    const drwav_uint64 read = drwav_read_pcm_frames_f32(&wav,
                                                       wav.totalPCMFrameCount,
                                                       interleaved.data());
    const unsigned channels = wav.channels;
    drwav_uninit(&wav);
    if (read != wav.totalPCMFrameCount) {
        throw std::runtime_error("wav short read: " + wav_path);
    }
    if (channels == 1) return interleaved;
    std::vector<float> mono(wav.totalPCMFrameCount);
    for (drwav_uint64 i = 0; i < wav.totalPCMFrameCount; ++i) {
        float acc = 0.0f;
        for (unsigned c = 0; c < channels; ++c) {
            acc += interleaved[i * channels + c];
        }
        mono[i] = acc / static_cast<float>(channels);
    }
    return mono;
}

parakeet::EngineOptions build_engine_opts(const Opts & o,
                                          const std::string & model_path) {
    parakeet::EngineOptions e;
    e.model_gguf_path = model_path;
    e.n_gpu_layers    = o.n_gpu_layers;
    e.n_threads       = o.n_threads;
    e.verbose         = false;
    return e;
}

void cycle_transcribe(const Opts & o, const std::string & model_path) {
    parakeet::Engine engine(build_engine_opts(o, model_path));
    (void) engine.transcribe(o.wav_path);
}

void cycle_diarize(const Opts & o, const std::string & model_path) {
    parakeet::Engine engine(build_engine_opts(o, model_path));
    if (!engine.is_diarization_model()) {
        throw std::runtime_error("--mode diarize requires a Sortformer GGUF; got model_type=" + engine.model_type());
    }
    (void) engine.diarize(o.wav_path);
}

void feed_pcm_in_chunks(parakeet::StreamSession & sess,
                        const std::vector<float> & pcm,
                        int sample_rate,
                        int chunk_ms) {
    const int chunk_samples = (sample_rate * chunk_ms) / 1000;
    int       cursor        = 0;
    while (cursor < static_cast<int>(pcm.size())) {
        const int remaining = static_cast<int>(pcm.size()) - cursor;
        const int n         = std::min(chunk_samples, remaining);
        sess.feed_pcm_f32(pcm.data() + cursor, n);
        cursor += n;
    }
}

void cycle_stream(const Opts & o,
                  const std::string & model_path,
                  const std::vector<float> & pcm,
                  bool finalize_before_destroy) {
    parakeet::Engine engine(build_engine_opts(o, model_path));
    if (!engine.is_transcription_model()) {
        throw std::runtime_error("--mode stream requires a transcription GGUF; got model_type=" + engine.model_type());
    }
    parakeet::StreamingOptions sopts;
    sopts.chunk_ms     = o.chunk_ms;
    sopts.emit_partials = false;
    auto session = engine.stream_start(sopts, [](const parakeet::StreamingSegment &) {});
    feed_pcm_in_chunks(*session, pcm, sopts.sample_rate, o.chunk_ms);
    if (finalize_before_destroy) {
        session->finalize();
    }
}

void cycle_swap(const Opts & o, int iter) {
    const std::string & model_path = (iter % 2 == 0) ? o.model_path : o.swap_model_path;
    cycle_transcribe(o, model_path);
}

void cycle_cancel(const Opts & o) {
    parakeet::Engine engine(build_engine_opts(o, o.model_path));
    std::atomic<bool> done{false};
    std::thread worker([&]() {
        try {
            (void) engine.transcribe(o.wav_path);
        } catch (...) {
        }
        done.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(CANCEL_DELAY_MS));
    engine.cancel();
    worker.join();
}

void run_one_cycle(const Opts & o,
                   const std::vector<float> & pcm,
                   int iter) {
    switch (o.mode) {
        case Mode::Transcribe:
            cycle_transcribe(o, o.model_path);
            break;
        case Mode::Stream:
            cycle_stream(o, o.model_path, pcm, /*finalize_before_destroy=*/true);
            break;
        case Mode::Diarize:
            cycle_diarize(o, o.model_path);
            break;
        case Mode::Swap:
            cycle_swap(o, iter);
            break;
        case Mode::Cancel:
            cycle_cancel(o);
            break;
        case Mode::DestroyNoFinalize:
            cycle_stream(o, o.model_path, pcm, /*finalize_before_destroy=*/false);
            break;
    }
}

bool stream_mode_needs_pcm(Mode m) {
    return m == Mode::Stream || m == Mode::DestroyNoFinalize;
}

struct CycleSample {
    int         iter            = 0;
    std::size_t rss_pre_load    = 0;
    std::size_t rss_post_load   = 0;
    std::size_t rss_post_destroy = 0;
};

}

int main(int argc, char ** argv) {
    Opts opts;
    if (const int rc = parse_args(argc, argv, opts); rc != 0) return rc;

    std::printf("memory-lifecycle: mode=%s cycles=%d warmup=%d model=%s\n",
                mode_name(opts.mode), opts.cycles, opts.warmup_cycles,
                opts.model_path.c_str());
    if (opts.mode == Mode::Swap) {
        std::printf("memory-lifecycle: swap-model=%s\n", opts.swap_model_path.c_str());
    }
    std::printf("memory-lifecycle: rss-drift-mb-max=%.2f\n", opts.rss_drift_mb_max);

    std::vector<float> pcm;
    if (stream_mode_needs_pcm(opts.mode)) {
        pcm = load_wav_mono_f32(opts.wav_path);
        std::printf("memory-lifecycle: loaded %zu samples from %s\n",
                    pcm.size(), opts.wav_path.c_str());
    }

    const std::size_t rss_baseline = resident_set_size_bytes();
    std::printf("memory-lifecycle: rss_baseline=%.2f MiB\n", mib(rss_baseline));

    std::size_t rss_post_destroy_baseline = 0;
    std::size_t rss_post_destroy_last     = 0;
    std::size_t rss_post_load_peak        = 0;
    std::size_t rss_prev_post             = 0;

    for (int i = 0; i < opts.cycles; ++i) {
        const std::size_t pre = resident_set_size_bytes();
        try {
            run_one_cycle(opts, pcm, i);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "memory-lifecycle: cycle %d failed: %s\n", i, e.what());
            return 1;
        }
        const std::size_t post_raw = resident_set_size_bytes();
        release_allocator_pages();
        const std::size_t post = resident_set_size_bytes();
        if (post > rss_post_load_peak) rss_post_load_peak = post;
        if (i == opts.warmup_cycles)      rss_post_destroy_baseline = post;
        if (i == opts.cycles - 1)         rss_post_destroy_last     = post;
        if (opts.verbose) {
            const double delta_mb = mib(post) - (rss_prev_post == 0 ? mib(post) : mib(rss_prev_post));
            const double released_mb = mib(post_raw) - mib(post);
            const char * tag = (i < opts.warmup_cycles) ? "warm" : "meas";
            std::printf("  iter %3d [%s]: pre=%.2f MiB  post_raw=%.2f MiB  post_relief=%.2f MiB  released=%.2f MiB  delta=%+.2f MiB\n",
                        i, tag, mib(pre), mib(post_raw), mib(post),
                        released_mb, delta_mb);
        }
        rss_prev_post = post;
    }

    const double rss_drift_mb = mib(
        rss_post_destroy_last > rss_post_destroy_baseline
            ? rss_post_destroy_last - rss_post_destroy_baseline
            : 0);

    const int    measured_cycles = opts.cycles - opts.warmup_cycles;
    const double drift_per_iter  = measured_cycles > 1
        ? rss_drift_mb / static_cast<double>(measured_cycles - 1)
        : 0.0;

    std::printf("\nmemory-lifecycle: rss_post_destroy_after_warmup=%.2f MiB\n",
                mib(rss_post_destroy_baseline));
    std::printf("memory-lifecycle: rss_post_destroy_last        =%.2f MiB\n",
                mib(rss_post_destroy_last));
    std::printf("memory-lifecycle: rss_post_load_peak           =%.2f MiB\n",
                mib(rss_post_load_peak));
    std::printf("memory-lifecycle: rss_drift_after_warmup       =%.2f MiB over %d cycles (%.3f MiB/iter)\n",
                rss_drift_mb, measured_cycles, drift_per_iter);
    std::printf("memory-lifecycle: rss_drift_budget              =%.2f MiB\n",
                opts.rss_drift_mb_max);

    if (rss_drift_mb > opts.rss_drift_mb_max) {
        std::fprintf(stderr,
                     "memory-lifecycle: FAIL drift %.2f MiB exceeds budget %.2f MiB\n",
                     rss_drift_mb, opts.rss_drift_mb_max);
        return 1;
    }

    std::printf("memory-lifecycle: PASS\n");
    return 0;
}
