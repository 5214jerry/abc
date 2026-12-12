#include "gpu_sim.h"

#include "misc/util/abc_namespaces.h"
#include "aig/miniaig/miniaig.h"
#include <cuda_profiler_api.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using namespace aig_sim;
namespace fs = std::filesystem;

constexpr std::array<std::size_t, 5> kPatternCounts{64, 512, 4096, 32768, 131072};
constexpr std::uint64_t kSeed = 20261202;
constexpr std::size_t kRepeats = 9;
// V0 costs about 1.5 ns per gate and pattern; above this many gate-patterns one run
// takes minutes. hyp at 131,072 patterns (2.8e10) still runs, so EPFL sweeps are complete.
constexpr double kScalarWorkLimit = 3e10;
// Pattern-only and gate x pattern keep every node value of the batch on the device.
// They are skipped when that would exceed this share of the free device memory.
constexpr double kLevelizedMemoryShare = 0.6;

struct Mode {
    std::string_view name;
    GpuKernel kernel;
    bool pinned;  // Host batches in page-locked memory.
};

constexpr std::array<Mode, 4> kModes{{{"pattern", GpuKernel::PatternOnly, false},
                                      {"gate", GpuKernel::GatePattern, false},
                                      {"tiled", GpuKernel::Tiled, false},
                                      {"tiled_pinned", GpuKernel::Tiled, true}}};

const Mode& FindMode(std::string_view name) {
    for (const auto& mode : kModes) {
        if (mode.name == name) {
            return mode;
        }
    }
    throw std::invalid_argument("Mode must be pattern, gate, tiled or tiled_pinned");
}

AigCircuit ReadCircuit(const fs::path& path) {
    auto filename = path.string();
    const std::unique_ptr<Mini_Aig_t, decltype(&Mini_AigStop)> aig(Mini_AigerRead(filename.data(), 0), Mini_AigStop);
    if (!aig || Mini_AigRegNum(aig.get()) != 0 || !Mini_AigIsNormalized(aig.get())) {
        throw std::runtime_error("Expected a normalized combinational binary AIGER file: " + filename);
    }

    AigCircuit circuit;
    circuit.input_count = static_cast<std::uint32_t>(Mini_AigPiNum(aig.get()));
    circuit.gates.reserve(Mini_AigAndNum(aig.get()));
    circuit.outputs.reserve(Mini_AigPoNum(aig.get()));
    int id = 0;
    Mini_AigForEachAnd(aig.get(), id) {
        circuit.gates.push_back({static_cast<Literal>(Mini_AigNodeFanin0(aig.get(), id)),
                                 static_cast<Literal>(Mini_AigNodeFanin1(aig.get(), id))});
    }
    Mini_AigForEachPo(aig.get(), id) {
        circuit.outputs.push_back(static_cast<Literal>(Mini_AigNodeFanin0(aig.get(), id)));
    }
    return circuit;
}

struct CircuitShape {
    std::size_t depth = 0;
    std::size_t median_width = 0;
    std::size_t max_width = 0;
};

CircuitShape MeasureShape(const AigCircuit& circuit) {
    const std::size_t first_gate = std::size_t{1} + circuit.input_count;
    std::vector<std::size_t> node_levels(first_gate + circuit.gates.size());
    std::vector<std::size_t> widths;
    for (std::size_t i = 0; i < circuit.gates.size(); ++i) {
        const auto gate = circuit.gates[i];
        const auto level = 1 + std::max(node_levels[gate.left >> 1], node_levels[gate.right >> 1]);
        node_levels[first_gate + i] = level;
        if (widths.size() < level) {
            widths.resize(level);
        }
        ++widths[level - 1];
    }
    if (widths.empty()) {
        return {};
    }
    const auto middle = widths.begin() + widths.size() / 2;
    std::nth_element(widths.begin(), middle, widths.end());
    return {widths.size(), *middle, *std::max_element(widths.begin(), widths.end())};
}

PackedBatch MakeInputs(const AigCircuit& circuit, std::size_t patterns) {
    PackedBatch batch{patterns, std::vector<PatternWord>(circuit.input_count * PackedWordCount(patterns))};
    std::mt19937_64 random(kSeed);
    for (auto& word : batch.words) {
        word = random();
    }
    return batch;
}

bool ReadBit(const PackedBatch& batch, std::size_t signal, std::size_t pattern) {
    const auto word = batch.words[signal * PackedWordCount(batch.pattern_count) + pattern / kPatternsPerWord];
    return (word >> (pattern % kPatternsPerWord)) & 1u;
}

void VerifySamples(const AigCircuit& circuit, const PackedBatch& inputs, const PackedBatch& outputs) {
    const std::size_t first_gate = std::size_t{1} + circuit.input_count;
    std::vector<unsigned char> values(first_gate + circuit.gates.size());
    const auto read = [&](Literal literal) {
        return (values[literal >> 1] != 0) != ((literal & 1u) != 0);
    };
    for (const auto pattern : {std::size_t{0}, inputs.pattern_count / 2, inputs.pattern_count - 1}) {
        for (std::size_t pi = 0; pi < circuit.input_count; ++pi) {
            values[pi + 1] = ReadBit(inputs, pi, pattern);
        }
        for (std::size_t i = 0; i < circuit.gates.size(); ++i) {
            const auto gate = circuit.gates[i];
            values[first_gate + i] = read(gate.left) && read(gate.right);
        }
        for (std::size_t po = 0; po < circuit.outputs.size(); ++po) {
            if (ReadBit(outputs, po, pattern) != read(circuit.outputs[po])) {
                throw std::runtime_error("GPU output differs from scalar simulation at PO " + std::to_string(po) +
                                         ", pattern " + std::to_string(pattern));
            }
        }
    }
}

// Interim single-threaded CPU baselines for speedup reporting, until Member A's V0
// and V1 land. Like a GPU Run, each reads the packed input batch, writes the packed
// output batch and leaves output padding bits zero.

// V0, serial scalar: one pattern at a time, one byte per node.
void SimulateScalar(const AigCircuit& circuit, const PackedBatch& inputs, PackedBatch& outputs) {
    const std::size_t first_gate = std::size_t{1} + circuit.input_count;
    const std::size_t words = PackedWordCount(inputs.pattern_count);
    std::vector<unsigned char> values(first_gate + circuit.gates.size());  // Node 0 stays false.
    outputs.pattern_count = inputs.pattern_count;
    outputs.words.assign(circuit.outputs.size() * words, 0);
    for (std::size_t pattern = 0; pattern < inputs.pattern_count; ++pattern) {
        const std::size_t word = pattern / kPatternsPerWord;
        const unsigned bit = pattern % kPatternsPerWord;
        for (std::size_t pi = 0; pi < circuit.input_count; ++pi) {
            values[pi + 1] = (inputs.words[pi * words + word] >> bit) & 1u;
        }
        for (std::size_t i = 0; i < circuit.gates.size(); ++i) {
            const auto gate = circuit.gates[i];
            values[first_gate + i] = (values[gate.left >> 1] ^ (gate.left & 1u)) &
                                     (values[gate.right >> 1] ^ (gate.right & 1u));
        }
        for (std::size_t po = 0; po < circuit.outputs.size(); ++po) {
            const Literal literal = circuit.outputs[po];
            outputs.words[po * words + word] |= PatternWord{(values[literal >> 1] ^ (literal & 1u)) & 1u} << bit;
        }
    }
}

// V1, bit-parallel: 64 patterns per word, the whole AIG for one word at a time, so
// the node values stay in cache.
void SimulateBitParallel(const AigCircuit& circuit, const PackedBatch& inputs, PackedBatch& outputs) {
    const std::size_t first_gate = std::size_t{1} + circuit.input_count;
    const std::size_t words = PackedWordCount(inputs.pattern_count);
    const std::size_t tail_bits = inputs.pattern_count % kPatternsPerWord;
    std::vector<PatternWord> values(first_gate + circuit.gates.size());  // Node 0 stays false.
    const auto value = [&](Literal literal) { return values[literal >> 1] ^ (PatternWord{0} - (literal & 1u)); };
    outputs.pattern_count = inputs.pattern_count;
    outputs.words.resize(circuit.outputs.size() * words);
    for (std::size_t word = 0; word < words; ++word) {
        for (std::size_t pi = 0; pi < circuit.input_count; ++pi) {
            values[pi + 1] = inputs.words[pi * words + word];
        }
        for (std::size_t i = 0; i < circuit.gates.size(); ++i) {
            const auto gate = circuit.gates[i];
            values[first_gate + i] = value(gate.left) & value(gate.right);
        }
        const PatternWord mask = word + 1 == words && tail_bits != 0 ? (PatternWord{1} << tail_bits) - 1 :
                                                                       ~PatternWord{0};
        for (std::size_t po = 0; po < circuit.outputs.size(); ++po) {
            outputs.words[po * words + word] = value(circuit.outputs[po]) & mask;
        }
    }
}

struct CpuMode {
    std::string_view name;
    void (*simulate)(const AigCircuit&, const PackedBatch&, PackedBatch&);
};

constexpr std::array<CpuMode, 2> kCpuModes{{{"cpu_v0", SimulateScalar}, {"cpu_v1", SimulateBitParallel}}};

// Keeps one batch in both pageable and pinned host memory so every mode sees the
// same bits. Output buffers persist across runs, as a caller streaming batches of
// one size would keep them; fresh vectors would add page faults to every run.
class BatchBuffers {
public:
    BatchBuffers(const AigCircuit& circuit, std::size_t patterns)
        : inputs_(MakeInputs(circuit, patterns)), pinned_inputs_(inputs_.words.size()),
          pinned_outputs_(circuit.outputs.size() * PackedWordCount(patterns)) {
        std::copy(inputs_.words.begin(), inputs_.words.end(), pinned_inputs_.data());
    }

    const PackedBatch& inputs() const noexcept { return inputs_; }

    GpuBatchResult Run(GpuSimulator& simulator, const Mode& mode) {
        const auto info = mode.pinned ?
            simulator.Run(inputs_.pattern_count, pinned_inputs_.data(), pinned_outputs_.data(), mode.kernel) :
            simulator.Run(inputs_, mode.kernel, outputs_);
        return {{inputs_.pattern_count, {}}, info.timings, info.launch};
    }

    // Outputs of the last run in the given mode.
    PackedBatch Outputs(const Mode& mode) const {
        if (!mode.pinned) {
            return outputs_;
        }
        return {inputs_.pattern_count, {pinned_outputs_.data(), pinned_outputs_.data() + pinned_outputs_.size()}};
    }

private:
    PackedBatch inputs_;
    PackedBatch outputs_;
    PinnedWords pinned_inputs_;
    PinnedWords pinned_outputs_;
};

void PrintHeader() {
    std::cout << "circuit,inputs,outputs,ands,depth,median_level_width,max_level_width,patterns,mode,repeat,"
                 "launches,chunks,words_per_tile,blocks,threads,scratch_slots,shared_scratch,device_bytes,"
                 "setup_ms,h2d_ms,kernel_ms,d2h_ms,device_ms,host_launch_ms,host_wait_ms,tune_ms,wall_ms\n";
    std::cout << std::fixed << std::setprecision(6);
}

void PrintRow(const std::string& name, const AigCircuit& circuit, CircuitShape shape, std::size_t patterns,
              std::string_view mode, std::size_t repeat, double setup_ms, const GpuBatchResult& result) {
    const auto& timing = result.timings;
    const auto& launch = result.launch;
    std::cout << name << ',' << circuit.input_count << ',' << circuit.outputs.size() << ',' << circuit.gates.size()
              << ',' << shape.depth << ',' << shape.median_width << ',' << shape.max_width << ',' << patterns << ','
              << mode << ',' << repeat << ',' << timing.kernel_launches << ',' << timing.chunks << ','
              << launch.words_per_tile << ',' << launch.blocks << ',' << launch.threads_per_block << ','
              << launch.scratch_slots << ',' << launch.shared_scratch << ',' << launch.device_bytes << ','
              << setup_ms << ',' << timing.h2d_ms << ',' << timing.kernel_ms << ',' << timing.d2h_ms << ','
              << timing.device_ms << ',' << timing.host_launch_ms << ',' << timing.host_wait_ms << ','
              << timing.tune_ms << ',' << timing.wall_ms << '\n';
}

// Device bytes the levelized kernels need for one batch: every node value plus the outputs.
double LevelizedBytes(const AigCircuit& circuit, std::size_t patterns) {
    const double nodes = 1.0 + circuit.input_count + circuit.gates.size() + circuit.outputs.size();
    return nodes * PackedWordCount(patterns) * sizeof(PatternWord);
}

double FreeDeviceBytes() {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        throw std::runtime_error("cudaMemGetInfo failed");
    }
    return static_cast<double>(free_bytes);
}

struct CircuitEntry {
    fs::path path;
    std::string name;  // EPFL stem, or family/name from a manifest.
};

void SweepCircuit(const CircuitEntry& entry, double device_budget) {
    const auto& name = entry.name;
    std::cerr << "Sweep " << name << '\n';
    const auto circuit = ReadCircuit(entry.path);
    GpuSimulator simulator(circuit);
    const auto shape = MeasureShape(circuit);
    for (const auto count : kPatternCounts) {
        // The tiled modes reuse value slots and always run; the levelized ones need room for all values.
        std::vector<const Mode*> modes;
        for (const auto& mode : kModes) {
            if (mode.kernel == GpuKernel::Tiled || LevelizedBytes(circuit, count) <= device_budget) {
                modes.push_back(&mode);
            } else {
                std::cerr << "  skip " << mode.name << " at " << count << " patterns: needs "
                          << LevelizedBytes(circuit, count) / (1 << 20) << " MiB\n";
            }
        }
        BatchBuffers batch(circuit, count);
        for (int warmup = 0; warmup < 2; ++warmup) {
            batch.Run(simulator, *modes[0]);
            const auto reference = batch.Outputs(*modes[0]);
            if (warmup == 0) {
                VerifySamples(circuit, batch.inputs(), reference);
            }
            for (std::size_t i = 1; i < modes.size(); ++i) {
                batch.Run(simulator, *modes[i]);
                if (batch.Outputs(*modes[i]).words != reference.words) {
                    throw std::runtime_error("GPU mode " + std::string(modes[i]->name) + " disagrees with " +
                                             std::string(modes[0]->name) + " for " + name + " at " +
                                             std::to_string(count));
                }
            }
        }
        for (std::size_t repeat = 0; repeat < kRepeats; ++repeat) {
            // Rotate the launch order to reduce systematic warm-cache and clock bias.
            for (std::size_t i = 0; i < modes.size(); ++i) {
                const auto& mode = *modes[(repeat + i) % modes.size()];
                const auto result = batch.Run(simulator, mode);
                PrintRow(name, circuit, shape, count, mode.name, repeat + 1, simulator.setup_ms(), result);
            }
        }
        std::cout << std::flush;
    }
}

// Manifest filters; an empty list accepts every value.
struct Selection {
    std::vector<std::string> subsets;
    std::vector<std::string> families;
    std::vector<std::string> size_classes;
    std::size_t max_ands = 0;  // 0: no limit.

    bool empty() const noexcept { return subsets.empty() && families.empty() && size_classes.empty() && !max_ands; }
};

std::vector<std::string> Split(const std::string& text, char separator) {
    std::vector<std::string> parts;
    std::stringstream stream(text);
    for (std::string part; std::getline(stream, part, separator);) {
        if (!part.empty()) {
            parts.push_back(part);
        }
    }
    return parts;
}

bool Accepts(const std::vector<std::string>& allowed, const std::string& value) {
    return allowed.empty() || std::find(allowed.begin(), allowed.end(), value) != allowed.end();
}

// Reads build/aig_bench/manifest.csv (written by bench/characterize.py). Paths are
// relative to the manifest; the subsets column holds space-separated tags.
std::vector<CircuitEntry> ReadManifest(const fs::path& manifest, const Selection& selection) {
    std::ifstream input(manifest);
    std::string line;
    if (!input || !std::getline(input, line)) {
        throw std::runtime_error("Cannot read manifest " + manifest.string());
    }
    if (!line.empty() && line.back() == '\r') {  // Python's csv module ends rows with CRLF.
        line.pop_back();
    }
    const auto header = Split(line, ',');
    const auto column = [&](const char* name) {
        const auto found = std::find(header.begin(), header.end(), name);
        if (found == header.end()) {
            throw std::runtime_error(std::string("Manifest has no column ") + name);
        }
        return static_cast<std::size_t>(found - header.begin());
    };
    const auto family = column("family"), name = column("name"), path = column("path");
    const auto size_class = column("size_class"), ands = column("ands");
    const auto subsets = selection.subsets.empty() ? 0 : column("subsets");

    std::vector<CircuitEntry> circuits;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        // Keep empty fields so column indices stay aligned.
        std::vector<std::string> fields;
        std::stringstream stream(line);
        for (std::string field; std::getline(stream, field, ',');) {
            fields.push_back(field);
        }
        fields.resize(header.size());
        bool in_subset = selection.subsets.empty();
        for (const auto& tag : Split(fields[subsets], ' ')) {
            in_subset = in_subset || Accepts(selection.subsets, tag);
        }
        if (in_subset && Accepts(selection.families, fields[family]) &&
            Accepts(selection.size_classes, fields[size_class]) &&
            (!selection.max_ands || std::stoull(fields[ands]) <= selection.max_ands)) {
            circuits.push_back({manifest.parent_path() / fields[path], fields[family] + '/' + fields[name]});
        }
    }
    return circuits;
}

// DATASET is the EPFL repository (arithmetic/ and random_control/) or a suite manifest.
std::vector<CircuitEntry> ListCircuits(const fs::path& dataset, const Selection& selection) {
    std::vector<CircuitEntry> circuits;
    if (fs::is_regular_file(dataset)) {
        circuits = ReadManifest(dataset, selection);
    } else {
        if (!selection.empty()) {
            throw std::invalid_argument("Circuit filters need a manifest.csv dataset");
        }
        for (const auto* category : {"arithmetic", "random_control"}) {
            for (const auto& entry : fs::directory_iterator(dataset / category)) {
                if (entry.is_regular_file() && entry.path().extension() == ".aig") {
                    circuits.push_back({entry.path(), entry.path().stem().string()});
                }
            }
        }
        std::sort(circuits.begin(), circuits.end(),
                  [](const auto& a, const auto& b) { return a.path < b.path; });
    }
    if (circuits.empty()) {
        throw std::runtime_error("No circuits selected from " + dataset.string());
    }
    std::cerr << "Selected " << circuits.size() << " circuits from " << dataset.string() << '\n';
    return circuits;
}

void Sweep(const fs::path& dataset, const Selection& selection) {
    const auto circuits = ListCircuits(dataset, selection);
    const double device_budget = kLevelizedMemoryShare * FreeDeviceBytes();
    PrintHeader();
    for (const auto& entry : circuits) {
        SweepCircuit(entry, device_budget);
    }
}

// Times the CPU baselines on the batches of the GPU sweep. Each must match the GPU
// tiled outputs word for word (the sweep checks tiled against the other GPU kernels).
// A mode repeats kRepeats times, or at least three times and until two seconds have
// been spent, whichever comes first. V0 is skipped above kScalarWorkLimit.
void CpuSweep(const fs::path& dataset, const Selection& selection) {
    const auto circuits = ListCircuits(dataset, selection);
    PrintHeader();
    for (const auto& entry : circuits) {
        const auto& name = entry.name;
        std::cerr << "CPU sweep " << name << '\n';
        const auto circuit = ReadCircuit(entry.path);
        const auto shape = MeasureShape(circuit);
        GpuSimulator simulator(circuit);
        for (const auto count : kPatternCounts) {
            const auto inputs = MakeInputs(circuit, count);
            const auto reference = simulator.Run(inputs, GpuKernel::Tiled).outputs;
            for (const auto& mode : kCpuModes) {
                if (mode.simulate == SimulateScalar &&
                    static_cast<double>(circuit.gates.size()) * count > kScalarWorkLimit) {
                    std::cerr << "  skip " << mode.name << " at " << count << " patterns\n";
                    continue;
                }
                PackedBatch outputs;
                mode.simulate(circuit, inputs, outputs);  // Warm-up.
                if (outputs.words != reference.words) {
                    throw std::runtime_error(std::string(mode.name) + " disagrees with GPU tiled for " +
                                             name + " at " + std::to_string(count));
                }
                double spent_ms = 0.0;
                for (std::size_t repeat = 0; repeat < kRepeats && (repeat < 3 || spent_ms < 2000.0); ++repeat) {
                    const auto start = std::chrono::steady_clock::now();
                    mode.simulate(circuit, inputs, outputs);
                    const double ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                    spent_ms += ms;
                    GpuBatchResult result{};
                    result.timings.kernel_ms = ms;
                    result.timings.wall_ms = ms;
                    PrintRow(name, circuit, shape, count, mode.name, repeat + 1, 0.0, result);
                }
                std::cout << std::flush;
            }
        }
    }
}

void CheckProfiler(cudaError_t status, const char* name) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(status));
    }
}

void Profile(const fs::path& path, std::size_t count, const Mode& mode, std::size_t repeats) {
    const auto circuit = ReadCircuit(path);
    const auto shape = MeasureShape(circuit);
    const auto name = path.stem().string();
    GpuSimulator simulator(circuit);
    BatchBuffers batch(circuit, count);
    for (int warmup = 0; warmup < 2; ++warmup) {
        batch.Run(simulator, mode);
    }

    std::vector<GpuBatchResult> samples;
    samples.reserve(repeats);
    CheckProfiler(cudaProfilerStart(), "cudaProfilerStart");
    for (std::size_t i = 0; i < repeats; ++i) {
        samples.push_back(batch.Run(simulator, mode));
    }
    CheckProfiler(cudaProfilerStop(), "cudaProfilerStop");

    PrintHeader();
    for (std::size_t i = 0; i < samples.size(); ++i) {
        PrintRow(name, circuit, shape, count, mode.name, i + 1, simulator.setup_ms(), samples[i]);
    }
}

// Times the tiled kernel over tile widths and block sizes, then the automatic choice,
// so the autotuner can be checked against an exhaustive search. tune_ms is the
// autotuning time paid by the first run of each setting.
void Tune(const fs::path& path, std::size_t count) {
    const auto circuit = ReadCircuit(path);
    const auto name = path.stem().string();
    GpuSimulator simulator(circuit);
    BatchBuffers batch(circuit, count);
    const Mode& mode = FindMode("tiled_pinned");
    const auto median_run = [&] {
        std::vector<GpuBatchResult> runs;
        for (int i = 0; i < 7; ++i) {
            runs.push_back(batch.Run(simulator, mode));
        }
        std::sort(runs.begin(), runs.end(), [](const auto& a, const auto& b) {
            return a.timings.kernel_ms < b.timings.kernel_ms;
        });
        return runs[runs.size() / 2];
    };
    std::cout << "circuit,patterns,choice,words_per_tile,threads,blocks,shared_scratch,scratch_slots,kernel_ms,"
                 "device_ms,tune_ms\n" << std::fixed << std::setprecision(4);
    const auto print = [&](std::string_view choice, const GpuBatchResult& first, const GpuBatchResult& result) {
        std::cout << name << ',' << count << ',' << choice << ',' << result.launch.words_per_tile << ','
                  << result.launch.threads_per_block << ',' << result.launch.blocks << ','
                  << result.launch.shared_scratch << ',' << result.launch.scratch_slots << ','
                  << result.timings.kernel_ms << ',' << result.timings.device_ms << ','
                  << first.timings.tune_ms << '\n';
    };
    const std::size_t words = PackedWordCount(count);
    for (std::size_t lanes = 1; lanes < 2 * words; lanes *= 2) {
        for (const unsigned threads : {32u, 64u, 128u, 256u, 512u, 1024u}) {
            for (const auto scratch : {TiledScratch::Shared, TiledScratch::Global}) {
                try {
                    simulator.set_tiled_options({lanes, threads, 0, 1, scratch});
                    const auto first = batch.Run(simulator, mode);
                    print("manual", first, median_run());
                } catch (const std::runtime_error&) {
                    // Slots too large for shared memory at this width.
                }
            }
        }
    }
    simulator.set_tiled_options({});
    const auto first = batch.Run(simulator, mode);
    print("auto", first, median_run());
}

std::size_t ParsePositive(std::string_view text) {
    std::size_t value = 0;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value == 0) {
        throw std::invalid_argument("Expected a positive integer: " + std::string(text));
    }
    return value;
}

// Parses the options after DATASET: --subset, --family and --size-class take
// comma-separated lists; --max-ands takes a count.
Selection ParseSelection(int argc, char** argv, int first) {
    Selection selection;
    for (int i = first; i < argc; i += 2) {
        const std::string_view option = argv[i];
        if (i + 1 >= argc) {
            throw std::invalid_argument("Missing value for " + std::string(option));
        }
        const std::string value = argv[i + 1];
        if (option == "--subset") {
            selection.subsets = Split(value, ',');
        } else if (option == "--family") {
            selection.families = Split(value, ',');
        } else if (option == "--size-class") {
            selection.size_classes = Split(value, ',');
        } else if (option == "--max-ands") {
            selection.max_ands = ParsePositive(value);
        } else {
            throw std::invalid_argument("Unknown option " + std::string(option));
        }
    }
    return selection;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 3 && std::string_view(argv[1]) == "sweep") {
            Sweep(argv[2], ParseSelection(argc, argv, 3));
        } else if (argc >= 3 && std::string_view(argv[1]) == "cpu") {
            CpuSweep(argv[2], ParseSelection(argc, argv, 3));
        } else if (argc == 6 && std::string_view(argv[1]) == "profile") {
            Profile(argv[2], ParsePositive(argv[3]), FindMode(argv[4]), ParsePositive(argv[5]));
        } else if (argc == 4 && std::string_view(argv[1]) == "tune") {
            Tune(argv[2], ParsePositive(argv[3]));
        } else {
            std::cerr << "Usage: gpu_benchmark sweep EPFL_DIR|MANIFEST.csv [FILTERS]\n"
                         "       gpu_benchmark cpu EPFL_DIR|MANIFEST.csv [FILTERS]\n"
                         "       gpu_benchmark profile FILE.aig PATTERNS pattern|gate|tiled|tiled_pinned REPEATS\n"
                         "       gpu_benchmark tune FILE.aig PATTERNS\n"
                         "Filters (manifest only): --subset core --family epfl,itc99 --size-class large,huge "
                         "--max-ands N\n";
            return 2;
        }
    } catch (const std::exception& error) {
        std::cerr << "GPU benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
