// Build from the repository root with:
// nvcc -std=c++17 -O2 tools/aig_sim/gpu_sim.cu tools/aig_sim/tests/gpu_correctness.cpp -o gpu_correctness

#include "../gpu_sim.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <initializer_list>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace {

using namespace aig_sim;

constexpr Literal Lit(std::uint32_t node, bool complemented = false) {
    return (node << 1) | static_cast<Literal>(complemented);
}

bool PackedBit(const PackedBatch& batch, std::size_t signal, std::size_t pattern) {
    const auto word = batch.words[signal * PackedWordCount(batch.pattern_count) + pattern / kPatternsPerWord];
    return ((word >> (pattern % kPatternsPerWord)) & 1u) != 0;
}

// A V0-style oracle evaluates one Boolean pattern at a time.
PackedBatch ScalarOutputs(const AigCircuit& circuit, const PackedBatch& inputs) {
    const auto words_per_signal = PackedWordCount(inputs.pattern_count);
    PackedBatch outputs{inputs.pattern_count, std::vector<PatternWord>(circuit.outputs.size() * words_per_signal)};
    const std::size_t first_gate = 1 + circuit.input_count;
    std::vector<unsigned char> values(first_gate + circuit.gates.size(), 0);
    const auto read = [&](Literal literal) {
        return (values[literal >> 1] != 0) != ((literal & 1u) != 0);
    };

    for (std::size_t pattern = 0; pattern < inputs.pattern_count; ++pattern) {
        for (std::size_t input = 0; input < circuit.input_count; ++input) {
            values[input + 1] = PackedBit(inputs, input, pattern);
        }
        for (std::size_t i = 0; i < circuit.gates.size(); ++i) {
            const auto gate = circuit.gates[i];
            values[first_gate + i] = read(gate.left) && read(gate.right);
        }
        for (std::size_t output = 0; output < circuit.outputs.size(); ++output) {
            if (read(circuit.outputs[output])) {
                outputs.words[output * words_per_signal + pattern / kPatternsPerWord] |=
                    PatternWord{1} << (pattern % kPatternsPerWord);
            }
        }
    }
    return outputs;
}

PackedBatch RandomInputs(const AigCircuit& circuit, std::size_t count, std::uint64_t seed) {
    PackedBatch inputs{count, std::vector<PatternWord>(circuit.input_count * PackedWordCount(count))};
    std::mt19937_64 random(seed);
    for (auto& word : inputs.words) {
        word = random();  // This also exercises inputs with nonzero padding.
    }
    return inputs;
}

void Require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void CheckOutputs(const PackedBatch& actual, const PackedBatch& expected,
                  std::size_t output_count, const std::string& context) {
    Require(actual.pattern_count == expected.pattern_count, context + ": wrong output pattern count");
    Require(actual.words.size() == expected.words.size(), context + ": wrong output buffer size");
    const auto words_per_signal = PackedWordCount(expected.pattern_count);
    const auto trailing_bits = expected.pattern_count % kPatternsPerWord;
    for (std::size_t output = 0; output < output_count; ++output) {
        for (std::size_t p = 0; p < expected.pattern_count; ++p) {
            if (PackedBit(actual, output, p) != PackedBit(expected, output, p)) {
                throw std::runtime_error(context + ": mismatch at PO " + std::to_string(output) +
                                         ", pattern " + std::to_string(p));
            }
        }
        if (trailing_bits != 0) {
            const auto last_word = actual.words[(output + 1) * words_per_signal - 1];
            Require((last_word >> trailing_bits) == 0, context + ": nonzero output padding");
        }
    }
}

void CheckTimings(const GpuTimings& timing, const std::string& context) {
    for (double ms : {timing.h2d_ms, timing.kernel_ms, timing.d2h_ms, timing.device_ms, timing.host_launch_ms,
                      timing.host_wait_ms, timing.tune_ms, timing.wall_ms}) {
        Require(std::isfinite(ms) && ms >= 0.0, context + ": invalid timing");
    }
}

// Each entry forces a tiled code path: automatic choice; global slots; one word per
// tile with blocks looping over many tiles; tiles wider than small batches; pipelined
// chunks; and global slots, looping blocks and chunks together.
const TiledOptions kTiledVariants[] = {
    {},
    {0, 0, 0, 1, TiledScratch::Global},
    {1, 32, 3, 1, TiledScratch::Shared},
    {256, 64, 0, 1, TiledScratch::Auto},
    {2, 64, 0, 3, TiledScratch::Shared},
    {1, 64, 2, 4, TiledScratch::Global},
};

void CheckAll(GpuSimulator& sim, const AigCircuit& circuit, const PackedBatch& inputs,
              const char* name, std::size_t depth) {
    const PackedBatch expected = ScalarOutputs(circuit, inputs);
    const std::string suffix = " / " + std::to_string(inputs.pattern_count) + " patterns";
    for (const auto kernel : {GpuKernel::PatternOnly, GpuKernel::GatePattern}) {
        const std::string context = std::string(name) +
            (kernel == GpuKernel::PatternOnly ? " / pattern-only" : " / gate x pattern") + suffix;
        const auto actual = sim.Run(inputs, kernel);
        CheckOutputs(actual.outputs, expected, circuit.outputs.size(), context);
        const std::size_t launches = expected.words.empty() ? 0 :
            (kernel == GpuKernel::PatternOnly ? 1 : depth + 1);
        Require(actual.timings.kernel_launches == launches, context + ": wrong kernel launch count");
        CheckTimings(actual.timings, context);
    }

    PinnedWords pinned_inputs(inputs.words.size());
    PinnedWords pinned_outputs(expected.words.size());
    std::copy(inputs.words.begin(), inputs.words.end(), pinned_inputs.data());
    // Kernels share the device output buffer, so an output the tiled kernel misses
    // would keep a correct value from an earlier run. Simulating complemented inputs
    // first leaves wrong values there instead.
    PackedBatch poison = inputs;
    for (auto& word : poison.words) {
        word = ~word;
    }
    for (std::size_t variant = 0; variant < std::size(kTiledVariants); ++variant) {
        const TiledOptions& options = kTiledVariants[variant];
        sim.set_tiled_options(options);
        const std::string context = std::string(name) + " / tiled variant " + std::to_string(variant) + suffix;
        sim.Run(poison, GpuKernel::PatternOnly);
        // Only pinned batches are chunked, and only when asked.
        const auto check_chunks = [&](const GpuTimings& timing, const GpuLaunchInfo& launch, bool pinned,
                                      const std::string& where) {
            Require(timing.kernel_launches == timing.chunks, where + ": wrong kernel launch count");
            if (expected.words.empty()) {
                Require(timing.chunks == 0, where + ": an empty batch ran");
                return;
            }
            const std::size_t tiles = (PackedWordCount(inputs.pattern_count) + launch.words_per_tile - 1) /
                                      launch.words_per_tile;
            const bool ok = !pinned || options.max_chunks <= 1 || tiles == 1 ? timing.chunks == 1 :
                            timing.chunks >= 2 && timing.chunks <= options.max_chunks;
            Require(ok, where + ": wrong chunk count");
        };
        const auto actual = sim.Run(inputs, GpuKernel::Tiled);
        CheckOutputs(actual.outputs, expected, circuit.outputs.size(), context);
        check_chunks(actual.timings, actual.launch, false, context);
        CheckTimings(actual.timings, context);

        // Stale ones would hide unwritten outputs.
        std::fill(pinned_outputs.data(), pinned_outputs.data() + pinned_outputs.size(), ~PatternWord{0});
        sim.Run(poison, GpuKernel::PatternOnly);
        const auto info = sim.Run(inputs.pattern_count, pinned_inputs.data(), pinned_outputs.data(), GpuKernel::Tiled);
        const PackedBatch pinned{inputs.pattern_count,
                                 {pinned_outputs.data(), pinned_outputs.data() + pinned_outputs.size()}};
        CheckOutputs(pinned, expected, circuit.outputs.size(), context + " / pinned");
        check_chunks(info.timings, info.launch, true, context + " / pinned");
        CheckTimings(info.timings, context + " / pinned");
    }
    sim.set_tiled_options({});

    // The overload that reuses an output batch must resize it and overwrite stale words.
    for (const auto kernel : {GpuKernel::GatePattern, GpuKernel::Tiled}) {
        PackedBatch reused{0, std::vector<PatternWord>(expected.words.size() + 3, ~PatternWord{0})};
        const auto info = sim.Run(inputs, kernel, reused);
        CheckOutputs(reused, expected, circuit.outputs.size(), std::string(name) + " / reused outputs" + suffix);
        CheckTimings(info.timings, std::string(name) + " / reused outputs" + suffix);
    }
}

AigCircuit WideCircuit() {
    AigCircuit circuit{8, {}, {}};
    for (std::uint32_t i = 0; i < 513; ++i) {
        circuit.gates.push_back({Lit(1 + i % 8, (i & 64u) != 0), Lit(1 + i / 8 % 8, (i & 128u) != 0)});
        circuit.outputs.push_back(Lit(circuit.input_count + 1 + i, i % 3 == 0));
    }
    return circuit;
}

// Mixes fanins from recent nodes, which builds depth, with fanins from anywhere,
// which keeps values alive across many levels and stresses tiled slot reuse.
AigCircuit RandomCircuit(std::uint32_t inputs, std::size_t gates, std::size_t outputs, std::uint64_t seed) {
    AigCircuit circuit{inputs, {}, {}};
    std::mt19937_64 random(seed);
    const auto pick = [&](std::size_t nodes) {
        const std::size_t recent = std::min<std::size_t>(nodes, 8);
        const std::size_t node = random() % 4 != 0 ? nodes - 1 - random() % recent : random() % nodes;
        return Lit(static_cast<std::uint32_t>(node), random() & 1u);
    };
    for (std::size_t i = 0; i < gates; ++i) {
        const std::size_t nodes = 1 + inputs + i;
        circuit.gates.push_back({pick(nodes), pick(nodes)});
    }
    for (std::size_t i = 0; i < outputs; ++i) {
        circuit.outputs.push_back(pick(1 + inputs + gates));
    }
    return circuit;
}

std::size_t Depth(const AigCircuit& circuit) {
    std::vector<std::size_t> levels(1 + circuit.input_count + circuit.gates.size(), 0);
    std::size_t depth = 0;
    for (std::size_t i = 0; i < circuit.gates.size(); ++i) {
        const auto gate = circuit.gates[i];
        auto& level = levels[1 + circuit.input_count + i];
        level = 1 + std::max(levels[gate.left >> 1], levels[gate.right >> 1]);
        depth = std::max(depth, level);
    }
    return depth;
}

template <typename Function>
void RequireInvalidArgument(const Function& action, const char* message) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

void TestInvalidCircuits() {
    RequireInvalidArgument([] { GpuSimulator sim({1, {{Lit(2), Lit(1)}}, {Lit(2)}}); },
                           "A gate that reads itself was accepted");
    RequireInvalidArgument([] { GpuSimulator sim({1, {}, {Lit(2, true)}}); },
                           "An out-of-range output was accepted");
    RequireInvalidArgument([] { GpuSimulator sim({UINT32_MAX, {}, {}}); },
                           "An unencodable node ID was accepted");
}

void TestMultilevel() {
    // Level-1 nodes 4 and 6 and level-2 nodes 5 and 9 are interleaved in topological order.
    const AigCircuit circuit{
        3,
        {{Lit(1), Lit(2, true)}, {Lit(4), Lit(3)}, {Lit(1, true), Lit(3)},
         {Lit(5, true), Lit(6)}, {Lit(7), Lit(0, true)}, {Lit(4, true), Lit(0)},
         {Lit(8, true), Lit(3, true)}},
        {Lit(0), Lit(0, true), Lit(1), Lit(2, true), Lit(4), Lit(5, true), Lit(6), Lit(7),
         Lit(8, true), Lit(9), Lit(10), Lit(10, true)}};

    GpuSimulator sim(circuit);
    Require(std::isfinite(sim.setup_ms()) && sim.setup_ms() >= 0.0, "Invalid circuit setup timing");
    CheckAll(sim, circuit, {8, {0xaa, 0xcc, 0xf0}}, "exhaustive multilevel", 5);

    RequireInvalidArgument([&] { sim.Run({1, {0, 0}}, GpuKernel::PatternOnly); },
                           "An undersized input batch was accepted");
    RequireInvalidArgument([&] { sim.Run({1, {0, 0, 0, 0}}, GpuKernel::GatePattern); },
                           "An oversized input batch was accepted");
    RequireInvalidArgument([&] { sim.set_tiled_options({3}); }, "A non-power-of-two tile width was accepted");
    RequireInvalidArgument([&] { sim.set_tiled_options({0, 48}); }, "A partial-warp block size was accepted");

    // Exercise both word and 256-thread block boundaries, then reuse the buffers with smaller batches.
    constexpr std::size_t block_patterns = 256 * kPatternsPerWord;
    std::uint64_t seed = 0;
    for (std::size_t count : {std::size_t{0}, std::size_t{1}, kPatternsPerWord - 1, kPatternsPerWord,
                              kPatternsPerWord + 1, block_patterns - 1, block_patterns,
                              block_patterns + 1, kPatternsPerWord + 1, std::size_t{1}}) {
        CheckAll(sim, circuit, RandomInputs(circuit, count, ++seed), "multilevel batches", 5);
    }
}

void TestCircuit(const char* name, const AigCircuit& circuit, std::size_t depth,
                 std::initializer_list<std::size_t> pattern_counts) {
    GpuSimulator sim(circuit);
    for (const auto count : pattern_counts) {
        CheckAll(sim, circuit, RandomInputs(circuit, count, count), name, depth);
    }
}

// A chunked run must wait for every chunk, not only the first. The last word of the
// batch belongs to the last chunk. One 1024-thread block fills an SM, so each chunk's
// kernel fills the GPU and the last chunk runs well after the first one. Under WDDM
// (Windows, WSL2) the first queue happened to finish last anyway, so dropping the
// join went unnoticed there; this check is for drivers that run streams independently.
void TestChunkJoin() {
    const auto circuit = RandomCircuit(24, 3000, 400, 7);
    GpuSimulator sim(circuit);
    const auto inputs = RandomInputs(circuit, std::size_t{1} << 18, 7);
    const auto expected = sim.Run(inputs, GpuKernel::GatePattern).outputs;
    PinnedWords pinned_inputs(inputs.words.size());
    PinnedWords pinned_outputs(expected.words.size());
    std::copy(inputs.words.begin(), inputs.words.end(), pinned_inputs.data());
    sim.set_tiled_options({8, 1024, 0, 4, TiledScratch::Global});
    for (int run = 0; run < 3; ++run) {
        // Complemented words make every unwritten output a mismatch.
        std::transform(expected.words.begin(), expected.words.end(), pinned_outputs.data(),
                       [](PatternWord word) { return ~word; });
        const auto info = sim.Run(inputs.pattern_count, pinned_inputs.data(), pinned_outputs.data(), GpuKernel::Tiled);
        Require(pinned_outputs.data()[pinned_outputs.size() - 1] == expected.words.back(),
                "chunk join: Run returned before the last chunk finished");
        Require(info.timings.chunks == 4, "chunk join: wrong chunk count");
        const PackedBatch actual{inputs.pattern_count,
                                 {pinned_outputs.data(), pinned_outputs.data() + pinned_outputs.size()}};
        CheckOutputs(actual, expected, circuit.outputs.size(), "chunk join");
        CheckTimings(info.timings, "chunk join");
    }
}

}  // namespace

int main() {
    try {
        TestInvalidCircuits();
        TestMultilevel();
        TestCircuit("wide", WideCircuit(), 1, {1, 65, 2049, 65536});
        TestChunkJoin();
        for (std::uint64_t seed = 1; seed <= 3; ++seed) {
            const auto circuit = RandomCircuit(24, 3000, 40, seed);
            TestCircuit("random DAG", circuit, Depth(circuit), {1, 63, 129, 4097});
        }
        TestCircuit("no AND gates", {2, {}, {Lit(2), Lit(1, true), Lit(0, true), Lit(0)}}, 0, {0, 65});
        TestCircuit("no inputs", {0, {{Lit(0, true), Lit(0, true)}}, {Lit(0), Lit(0, true), Lit(1)}},
                    1, {1, 65});
        TestCircuit("no outputs", {1, {{Lit(1), Lit(0, true)}}, {}}, 1, {0, 65});
        std::cout << "CUDA AIG correctness passed for pattern-only, gate x pattern and tiled.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "CUDA AIG correctness failed: " << error.what() << '\n';
        return 1;
    }
}
