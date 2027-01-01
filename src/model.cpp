#include <campello_llm/model.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <campello_llm/gguf_reader.hpp>
#include <campello_llm/safetensors_reader.hpp>
#include <campello_llm/tokenizer_config.hpp>
#include <campello_nn/graph_cache.hpp>

#include "architecture/weight_loading.hpp"
#include "gguf/gguf_model_loader.hpp"

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_host.h>
#elif defined(_WIN32)
// Without it, windows.h defines min and max as macros and breaks std::min/max.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fstream>
#endif

namespace cnn = systems::leal::campello_nn;
namespace fs = std::filesystem;

namespace
{
    std::string joinPath(const std::string &directory, const char *fileName)
    {
        if (!directory.empty() && directory.back() == '/')
        {
            return directory + fileName;
        }
        return directory + "/" + fileName;
    }

    // Short filename tag identifying which of buildLlamaDecodeGraph()'s two
    // structurally-different attention code paths a graph was built with --
    // `Cpu`/`GpuGeneric` take the compact gqaMatMul() path, everything else
    // (including `Default`, since Context::deviceType() returns the literal
    // requested descriptor, not whatever concrete backend "auto" resolved to)
    // takes the repeatKvHeads()-materializing path meant for MPSGraph/DirectML.
    // Without this tag, a cache built under one backend was silently reused by
    // a later run requesting a different backend (same GGUF path + capacity),
    // loading a graph shaped for the wrong device -- functionally correct
    // (both paths compute the same result) but up to 8x slower on CPU, since
    // the materializing path scales its Concat/Transpose/Slice cost with the
    // full cached context length regardless of how little of it is filled.
    const char *deviceTypeCacheTag(cnn::DeviceType deviceType)
    {
        switch (deviceType)
        {
        case cnn::DeviceType::Cpu:
            return "cpu";
        case cnn::DeviceType::Gpu:
            return "gpu";
        case cnn::DeviceType::Npu:
            return "npu";
        case cnn::DeviceType::GpuGeneric:
            return "gpugeneric";
        case cnn::DeviceType::Default:
            return "default";
        }
        return "unknown";
    }

    // Sibling cache file, keyed by maxSequenceLength (baked into the decode
    // graph's cache-tensor shapes -- a different maxSequenceLength is a
    // structurally different graph, not just a different runtime parameter)
    // and by deviceType (see deviceTypeCacheTag()'s doc comment above).
    std::string graphCachePath(const std::string &directory, std::int64_t maxSequenceLength, cnn::DeviceType deviceType)
    {
        return joinPath(directory, ("campello_llm_decode_graph." + std::to_string(maxSequenceLength) + "." +
                                     deviceTypeCacheTag(deviceType) + ".cache")
                                        .c_str());
    }

    // Same idea as graphCachePath(), for buildLlamaPrefillGraph() -- a distinct
    // file name prefix so it never collides with (or gets mistaken for) a
    // decode-graph cache at the same numeric capacity.
    std::string prefillGraphCachePath(const std::string &directory, std::int64_t chunkCapacity, cnn::DeviceType deviceType)
    {
        return joinPath(directory, ("campello_llm_prefill_graph." + std::to_string(chunkCapacity) + "." +
                                     deviceTypeCacheTag(deviceType) + ".cache")
                                        .c_str());
    }

    // A cache is only trusted if it's at least as new as both the weights and the
    // config it was presumably built from -- cheap mtime check, not a content hash,
    // matching how build-artifact caches (make, ccache) usually decide freshness.
    bool isGraphCacheFresh(const std::string &cachePath, const std::string &weightsPath, const std::string &configPath)
    {
        std::error_code ec;
        if (!fs::exists(cachePath, ec) || ec)
        {
            return false;
        }
        fs::file_time_type cacheTime = fs::last_write_time(cachePath, ec);
        if (ec)
        {
            return false;
        }
        for (const std::string &sourcePath : {weightsPath, configPath})
        {
            fs::file_time_type sourceTime = fs::last_write_time(sourcePath, ec);
            if (ec || sourceTime > cacheTime)
            {
                return false;
            }
        }
        return true;
    }

    // Greedy argmax (temperature <= 0) or temperature/top-k/top-p sampling, on CPU,
    // straight off the freshly-read-back logits row -- per TODO.md Phase 5.
    std::int32_t sampleNextToken(const float *logits, std::int64_t vocabSize,
                                  const systems::leal::campello_llm::GenerationConfig &config, std::mt19937 &rng)
    {
        if (config.temperature <= 0.0f)
        {
            std::int64_t best = 0;
            for (std::int64_t i = 1; i < vocabSize; ++i)
            {
                if (logits[i] > logits[best])
                {
                    best = i;
                }
            }
            return static_cast<std::int32_t>(best);
        }

        std::vector<std::int64_t> order(static_cast<std::size_t>(vocabSize));
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](std::int64_t a, std::int64_t b) { return logits[a] > logits[b]; });

        std::size_t keep = order.size();
        if (config.topK > 0 && config.topK < order.size())
        {
            keep = config.topK;
        }

        // Softmax (numerically stable: subtract the max, which is logits[order[0]])
        // over the kept candidates only, in descending-probability order.
        std::vector<double> probs(keep);
        double maxLogit = logits[order[0]] / config.temperature;
        double sum = 0.0;
        for (std::size_t i = 0; i < keep; ++i)
        {
            probs[i] = std::exp(logits[order[i]] / config.temperature - maxLogit);
            sum += probs[i];
        }
        for (double &p : probs)
        {
            p /= sum;
        }

        if (config.topP < 1.0f)
        {
            double cumulative = 0.0;
            std::size_t cutoff = probs.size();
            for (std::size_t i = 0; i < probs.size(); ++i)
            {
                cumulative += probs[i];
                if (cumulative >= config.topP)
                {
                    cutoff = i + 1;
                    break;
                }
            }
            probs.resize(cutoff);
            double renorm = std::accumulate(probs.begin(), probs.end(), 0.0);
            for (double &p : probs)
            {
                p /= renorm;
            }
        }

        std::discrete_distribution<std::size_t> dist(probs.begin(), probs.end());
        return static_cast<std::int32_t>(order[dist(rng)]);
    }
} // namespace

namespace systems::leal::campello_llm
{

    namespace
    {
        std::int32_t eosTokenIdFromTokenizerConfig(const Tokenizer &tokenizer,
                                                    const SpecialTokenStrings &specialTokens)
        {
            if (!specialTokens.eosToken.empty())
            {
                if (auto id = tokenizer.tokenToId(specialTokens.eosToken))
                {
                    return *id;
                }
            }
            return -1;
        }

        std::int32_t eosTokenIdFromGguf(const Tokenizer &tokenizer, const GgufFile &file)
        {
            const GgufValue *eosId = file.findMetadata("tokenizer.ggml.eos_token_id");
            if (eosId != nullptr && eosId->type == GgufValueType::Int32)
            {
                std::int32_t id = eosId->asInt32();
                if (id >= 0 && static_cast<std::size_t>(id) < tokenizer.vocabSize())
                {
                    return id;
                }
            }
            return -1;
        }

        // See graphCachePath()/deviceTypeCacheTag()'s doc comment (anonymous
        // namespace above): keyed by deviceType too, not just maxSequenceLength.
        std::string ggufGraphCachePath(const std::string &ggufPath, std::int64_t maxSequenceLength, cnn::DeviceType deviceType)
        {
            return ggufPath + ".campello_llm_decode_graph." + std::to_string(maxSequenceLength) + "." +
                   deviceTypeCacheTag(deviceType) + ".cache";
        }

        // See prefillGraphCachePath()'s doc comment.
        std::string ggufPrefillGraphCachePath(const std::string &ggufPath, std::int64_t chunkCapacity, cnn::DeviceType deviceType)
        {
            return ggufPath + ".campello_llm_prefill_graph." + std::to_string(chunkCapacity) + "." +
                   deviceTypeCacheTag(deviceType) + ".cache";
        }

        // Best-effort estimate of currently-reclaimable physical memory (roughly
        // "how much could I allocate right now without swapping"), or nullopt if
        // this platform isn't supported -- used only to decide whether it's safe
        // to attempt batched prefill's transient second graph (see
        // dispatchPrefillBatch()'s doc comment / the memory investigation this
        // followed up on: a real, repeatedly-reproduced near-OOM on a
        // memory-constrained machine, not a hypothetical concern). Deliberately
        // conservative in the "can't tell" direction: an unknown result doesn't
        // block batched prefill (see its call site), it just means this
        // particular safety net isn't available on this platform.
        std::optional<std::uint64_t> availableMemoryBytes()
        {
#if defined(__APPLE__)
            vm_size_t pageSize = 0;
            if (host_page_size(mach_host_self(), &pageSize) != KERN_SUCCESS)
            {
                return std::nullopt;
            }
            vm_statistics64_data_t stats;
            mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
            if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&stats, &count) != KERN_SUCCESS)
            {
                return std::nullopt;
            }
            // free + speculative only -- deliberately NOT including inactive
            // pages. inactive pages are reclaimable in principle, but reclaiming
            // them under real pressure isn't instant or free (I/O to re-fault
            // evicted file-backed pages, latency, contributing to exactly the
            // kind of thrash this check exists to avoid) -- measured directly
            // against `top`'s "unused" figure (the signal this project's own
            // manual memory-safety watchdogs were built around and repeatedly
            // used to catch real near-OOM situations this session): including
            // inactive pages here reported ~5.6GB "available" at a moment `top`
            // showed only ~2.0GB unused, which would have been actively unsafe
            // to trust for this specific check.
            std::uint64_t availablePages =
                static_cast<std::uint64_t>(stats.free_count) + static_cast<std::uint64_t>(stats.speculative_count);
            return availablePages * static_cast<std::uint64_t>(pageSize);
#elif defined(_WIN32)
            MEMORYSTATUSEX status;
            status.dwLength = sizeof(status);
            if (!GlobalMemoryStatusEx(&status))
            {
                return std::nullopt;
            }
            return static_cast<std::uint64_t>(status.ullAvailPhys);
#else
            // Linux: /proc/meminfo's MemAvailable is the documented "how much can
            // be allocated without swapping" figure (accounts for reclaimable
            // page cache/slab, unlike MemFree alone).
            std::ifstream meminfo("/proc/meminfo");
            std::string key;
            std::uint64_t valueKb = 0;
            std::string unit;
            while (meminfo >> key >> valueKb >> unit)
            {
                if (key == "MemAvailable:")
                {
                    return valueKb * 1024ull;
                }
            }
            return std::nullopt;
#endif
        }

        // The initial KV-cache/decode-graph capacity a freshly loaded Model starts at,
        // before generate() grows it (doubling) toward maxSequenceLength as needed.
        // Keeps `Model::load()` cheap and avoids paying for a maxSequenceLength-sized
        // KV-cache for conversations that never get that long.
        constexpr std::int64_t kInitialKvCacheCapacity = 256;

        std::int64_t initialCapacityFor(std::int64_t maxSequenceLength)
        {
            return std::min<std::int64_t>(kInitialKvCacheCapacity, maxSequenceLength);
        }

        // Builds (or loads from the on-disk decode-graph cache) the compiled decode
        // graph for a GGUF model at `capacity`. Always re-reads/re-parses the GGUF file
        // rather than reusing a retained `GgufFile` -- buildLlamaDecodeGraph() copies
        // every weight it binds into the graph's own constants, so keeping a second
        // parsed copy around just to make later regrowth cheap would double the
        // resident weight memory. This only runs when growing past a capacity that
        // hasn't been built before (or its cache file is stale/missing).
        ArchitectureGraphResult buildOrLoadGgufDecodeGraph(std::shared_ptr<cnn::Context> context,
                                                            const std::string &path, const LlamaConfig &config,
                                                            std::int64_t capacity)
        {
            std::string cachePath = ggufGraphCachePath(path, capacity, context->deviceType());
            if (isGraphCacheFresh(cachePath, path, path))
            {
                try
                {
                    cnn::GraphCacheResult cached = cnn::loadGraphFromFile(context, cachePath);
                    ArchitectureGraphResult result;
                    result.graph = cached.graph;
                    result.inputs = std::move(cached.inputs);
                    result.outputs = std::move(cached.outputs);
                    return result;
                }
                catch (const std::exception &)
                {
                    // Corrupt/truncated/incompatible-version cache: fall back to building fresh.
                }
            }

            auto gguf = loadGgufFromFile(path);
            GgufWeightsAdapter weights(*gguf);
            ArchitectureGraphResult result = buildLlamaDecodeGraph(context, weights, config, capacity);
            try
            {
                cnn::saveGraphToFile(result.serializedGraph, cachePath);
            }
            catch (const std::exception &)
            {
                // Best-effort: skip caching on read-only directories.
            }
            // `serializedGraph` is only useful for the on-disk cache write above --
            // ends up stored on Model::graph_ (a member with the Model's own
            // lifetime) otherwise, retaining a full second copy of every weight byte
            // (roughly the size of the model file itself) for as long as the model
            // stays loaded, for no further purpose.
            result.serializedGraph.clear();
            result.serializedGraph.shrink_to_fit();
            return result;
        }

        // Same as buildOrLoadGgufDecodeGraph(), for buildLlamaPrefillGraph() -- see
        // that function's doc comment for why this is always a separate, transient
        // build/load rather than something Model retains, unlike the decode graph.
        ArchitectureGraphResult buildOrLoadGgufPrefillGraph(std::shared_ptr<cnn::Context> context,
                                                             const std::string &path, const LlamaConfig &config,
                                                             std::int64_t chunkCapacity)
        {
            std::string cachePath = ggufPrefillGraphCachePath(path, chunkCapacity, context->deviceType());
            if (isGraphCacheFresh(cachePath, path, path))
            {
                try
                {
                    cnn::GraphCacheResult cached = cnn::loadGraphFromFile(context, cachePath);
                    ArchitectureGraphResult result;
                    result.graph = cached.graph;
                    result.inputs = std::move(cached.inputs);
                    result.outputs = std::move(cached.outputs);
                    return result;
                }
                catch (const std::exception &)
                {
                    // Corrupt/truncated/incompatible-version cache: fall back to building fresh.
                }
            }

            auto gguf = loadGgufFromFile(path);
            GgufWeightsAdapter weights(*gguf);
            ArchitectureGraphResult result = buildLlamaPrefillGraph(context, weights, config, chunkCapacity);
            try
            {
                cnn::saveGraphToFile(result.serializedGraph, cachePath);
            }
            catch (const std::exception &)
            {
                // Best-effort: skip caching on read-only directories.
            }
            result.serializedGraph.clear();
            result.serializedGraph.shrink_to_fit();
            return result;
        }

        // Same as buildOrLoadGgufDecodeGraph(), for the HuggingFace safetensors layout.
        ArchitectureGraphResult buildOrLoadSafetensorsDecodeGraph(std::shared_ptr<cnn::Context> context,
                                                                   const std::string &directory,
                                                                   const LlamaConfig &config, std::int64_t capacity)
        {
            std::string weightsPath = joinPath(directory, "model.safetensors");
            std::string configPath = joinPath(directory, "config.json");
            std::string cachePath = graphCachePath(directory, capacity, context->deviceType());
            if (isGraphCacheFresh(cachePath, weightsPath, configPath))
            {
                try
                {
                    cnn::GraphCacheResult cached = cnn::loadGraphFromFile(context, cachePath);
                    ArchitectureGraphResult result;
                    result.graph = cached.graph;
                    result.inputs = std::move(cached.inputs);
                    result.outputs = std::move(cached.outputs);
                    return result;
                }
                catch (const std::exception &)
                {
                    // Corrupt cache: fall back to building fresh.
                }
            }

            auto weights = loadSafetensorsFromFile(weightsPath);
            ArchitectureGraphResult result = buildLlamaDecodeGraph(context, *weights, config, capacity);
            try
            {
                cnn::saveGraphToFile(result.serializedGraph, cachePath);
            }
            catch (const std::exception &)
            {
                // Best-effort: skip caching on read-only directories.
            }
            // See buildOrLoadGgufDecodeGraph()'s comment: drop the now-unneeded second
            // copy of every weight byte before this result becomes Model::graph_.
            result.serializedGraph.clear();
            result.serializedGraph.shrink_to_fit();
            return result;
        }

        // Same as buildOrLoadGgufPrefillGraph(), for the HuggingFace safetensors layout.
        ArchitectureGraphResult buildOrLoadSafetensorsPrefillGraph(std::shared_ptr<cnn::Context> context,
                                                                    const std::string &directory,
                                                                    const LlamaConfig &config, std::int64_t chunkCapacity)
        {
            std::string weightsPath = joinPath(directory, "model.safetensors");
            std::string configPath = joinPath(directory, "config.json");
            std::string cachePath = prefillGraphCachePath(directory, chunkCapacity, context->deviceType());
            if (isGraphCacheFresh(cachePath, weightsPath, configPath))
            {
                try
                {
                    cnn::GraphCacheResult cached = cnn::loadGraphFromFile(context, cachePath);
                    ArchitectureGraphResult result;
                    result.graph = cached.graph;
                    result.inputs = std::move(cached.inputs);
                    result.outputs = std::move(cached.outputs);
                    return result;
                }
                catch (const std::exception &)
                {
                    // Corrupt cache: fall back to building fresh.
                }
            }

            auto weights = loadSafetensorsFromFile(weightsPath);
            ArchitectureGraphResult result = buildLlamaPrefillGraph(context, *weights, config, chunkCapacity);
            try
            {
                cnn::saveGraphToFile(result.serializedGraph, cachePath);
            }
            catch (const std::exception &)
            {
                // Best-effort: skip caching on read-only directories.
            }
            result.serializedGraph.clear();
            result.serializedGraph.shrink_to_fit();
            return result;
        }
    } // namespace

    std::unique_ptr<Model> Model::loadFromSafetensorsDirectory(std::shared_ptr<cnn::Context> context,
                                                                const std::string &directory,
                                                                std::int64_t maxSequenceLength)
    {
        LlamaConfig config = loadLlamaConfigFromFile(joinPath(directory, "config.json"));
        auto tokenizer = loadTokenizerFromFile(joinPath(directory, "tokenizer.json"));
        SpecialTokenStrings specialTokens =
            loadSpecialTokenStringsFromFile(joinPath(directory, "tokenizer_config.json"));

        auto model = std::unique_ptr<Model>(new Model());
        model->context_ = context;
        model->tokenizer_ = std::move(tokenizer);
        model->maxSequenceLength_ = maxSequenceLength;
        model->vocabSize_ = config.vocabSize;
        model->numLayers_ = config.numLayers;
        model->numKeyValueHeads_ = config.numKeyValueHeads;
        model->headDim_ = config.hiddenSize / config.numAttentionHeads;
        model->ropeTheta_ = config.ropeTheta;
        model->architectureName_ = "llama";
        model->eosId_ = eosTokenIdFromTokenizerConfig(*model->tokenizer_, specialTokens);
        {
            std::error_code ec;
            std::uint64_t size = fs::file_size(joinPath(directory, "model.safetensors"), ec);
            model->weightsFileSizeBytes_ = ec ? 0 : size;
        }

        model->currentCapacity_ = initialCapacityFor(maxSequenceLength);
        model->graph_ = buildOrLoadSafetensorsDecodeGraph(context, directory, config, model->currentCapacity_);
        model->rebuildGraph_ = [context, directory, config](std::int64_t capacity) {
            return buildOrLoadSafetensorsDecodeGraph(context, directory, config, capacity);
        };
        model->buildPrefillGraph_ = [context, directory, config](std::int64_t chunkCapacity) {
            return buildOrLoadSafetensorsPrefillGraph(context, directory, config, chunkCapacity);
        };

        return model;
    }

    std::unique_ptr<Model> Model::loadFromGgufFile(std::shared_ptr<cnn::Context> context,
                                                    const std::string &path,
                                                    std::int64_t maxSequenceLength)
    {
        auto gguf = loadGgufFromFile(path);
        LlamaConfig config = loadLlamaConfigFromGgufFile(*gguf);
        auto tokenizer = loadTokenizerFromGgufFile(*gguf);

        auto model = std::unique_ptr<Model>(new Model());
        model->context_ = context;
        model->tokenizer_ = std::move(tokenizer);
        model->maxSequenceLength_ = maxSequenceLength;
        model->vocabSize_ = config.vocabSize;
        model->numLayers_ = config.numLayers;
        model->numKeyValueHeads_ = config.numKeyValueHeads;
        model->headDim_ = config.hiddenSize / config.numAttentionHeads;
        model->ropeTheta_ = config.ropeTheta;
        model->architectureName_ = "llama";
        model->eosId_ = eosTokenIdFromGguf(*model->tokenizer_, *gguf);
        {
            std::error_code ec;
            std::uint64_t size = fs::file_size(path, ec);
            model->weightsFileSizeBytes_ = ec ? 0 : size;
        }

        // Reuse the already-parsed `gguf` for the initial graph build (no need to
        // re-read the file we just read above); only later regrowth, via
        // rebuildGraph_, re-reads from disk -- see buildOrLoadGgufDecodeGraph()'s doc
        // comment for why it doesn't retain a parsed copy for that purpose instead.
        model->currentCapacity_ = initialCapacityFor(maxSequenceLength);
        std::string initialCachePath = ggufGraphCachePath(path, model->currentCapacity_, context->deviceType());
        bool loadedFromCache = false;
        if (isGraphCacheFresh(initialCachePath, path, path))
        {
            try
            {
                cnn::GraphCacheResult cached = cnn::loadGraphFromFile(context, initialCachePath);
                model->graph_.graph = cached.graph;
                model->graph_.inputs = std::move(cached.inputs);
                model->graph_.outputs = std::move(cached.outputs);
                loadedFromCache = true;
            }
            catch (const std::exception &)
            {
                // Corrupt cache: fall back to building fresh.
            }
        }
        if (!loadedFromCache)
        {
            GgufWeightsAdapter weights(*gguf);
            model->graph_ = buildLlamaDecodeGraph(context, weights, config, model->currentCapacity_);
            try
            {
                cnn::saveGraphToFile(model->graph_.serializedGraph, initialCachePath);
            }
            catch (const std::exception &)
            {
                // Best-effort: skip caching on read-only directories.
            }
            // See buildOrLoadGgufDecodeGraph()'s comment: drop the now-unneeded second
            // copy of every weight byte before it sits on model->graph_ indefinitely.
            model->graph_.serializedGraph.clear();
            model->graph_.serializedGraph.shrink_to_fit();
        }
        model->rebuildGraph_ = [context, path, config](std::int64_t capacity) {
            return buildOrLoadGgufDecodeGraph(context, path, config, capacity);
        };
        model->buildPrefillGraph_ = [context, path, config](std::int64_t chunkCapacity) {
            return buildOrLoadGgufPrefillGraph(context, path, config, chunkCapacity);
        };

        return model;
    }

    std::unique_ptr<Model> Model::load(std::shared_ptr<cnn::Context> context, const std::string &directory,
                                        std::int64_t maxSequenceLength)
    {
        if (maxSequenceLength <= 0)
        {
            throw std::runtime_error("campello_llm: maxSequenceLength must be positive");
        }

        std::error_code ec;
        std::filesystem::file_status status = std::filesystem::status(directory, ec);
        if (ec || !std::filesystem::exists(status))
        {
            throw std::runtime_error("campello_llm: model path does not exist: '" + directory + "'");
        }

        if (std::filesystem::is_regular_file(status))
        {
            if (directory.size() >= 5 && directory.compare(directory.size() - 5, 5, ".gguf") == 0)
            {
                return loadFromGgufFile(context, directory, maxSequenceLength);
            }
            throw std::runtime_error("campello_llm: unsupported model file format: '" + directory + "'");
        }

        return loadFromSafetensorsDirectory(context, directory, maxSequenceLength);
    }

    std::string Model::generate(const std::string &prompt, const GenerationConfig &config,
                                 const std::function<void(const std::string &)> &onToken)
    {
        std::vector<std::int32_t> allIds = tokenizer_->encode(prompt, true);
        if (static_cast<std::int64_t>(allIds.size()) >= maxSequenceLength_)
        {
            throw std::runtime_error("campello_llm: prompt (plus BOS) already reaches maxSequenceLength, "
                                      "leaving no room to generate");
        }
        std::size_t promptLength = allIds.size();

        // KV-cache/tensor capacity backing this call. Starts at currentCapacity_ (a
        // Model-lifetime high-water mark -- whatever an earlier generate() call, or
        // Model::load() itself, already grew into) and doubles as needed, capped at
        // maxSequenceLength_, instead of always paying for a maxSequenceLength_-sized
        // KV-cache. `0` is a not-yet-allocated sentinel, forcing reallocateTo()'s
        // first call to treat it as a fresh allocation rather than a regrowth.
        std::int64_t capacity = 0;
        std::vector<std::vector<float>> kCache(static_cast<std::size_t>(numLayers_));
        std::vector<std::vector<float>> vCache(static_cast<std::size_t>(numLayers_));
        std::vector<std::shared_ptr<cnn::Tensor>> kCacheInTensor(static_cast<std::size_t>(numLayers_));
        std::vector<std::shared_ptr<cnn::Tensor>> vCacheInTensor(static_cast<std::size_t>(numLayers_));
        std::shared_ptr<cnn::Tensor> attnMaskTensor;
        std::vector<float> maskBuffer;

        // (Re)allocates the KV-cache host buffers/device tensors and attn_mask tensor
        // at `newCapacity`, copying forward any existing cache contents (zero-padding
        // the newly added slots -- attn_mask masks them out regardless, same as the
        // original zero-init). Rebuilds (or on-disk-cache-loads) the compiled decode
        // graph too, whenever `newCapacity` differs from the Model's persisted
        // currentCapacity_.
        auto reallocateTo = [&](std::int64_t newCapacity) {
            std::int64_t oldCapacity = capacity;

            if (newCapacity != currentCapacity_)
            {
                graph_ = rebuildGraph_(newCapacity);
                currentCapacity_ = newCapacity;
            }

            std::size_t newElemsPerLayer = static_cast<std::size_t>(numKeyValueHeads_ * newCapacity * headDim_);
            for (std::int64_t layer = 0; layer < numLayers_; ++layer)
            {
                std::size_t li = static_cast<std::size_t>(layer);
                std::vector<float> newK(newElemsPerLayer, 0.0f);
                std::vector<float> newV(newElemsPerLayer, 0.0f);
                if (oldCapacity > 0)
                {
                    for (std::int64_t h = 0; h < numKeyValueHeads_; ++h)
                    {
                        std::copy_n(kCache[li].begin() + static_cast<std::ptrdiff_t>(h * oldCapacity * headDim_),
                                    static_cast<std::size_t>(oldCapacity * headDim_),
                                    newK.begin() + static_cast<std::ptrdiff_t>(h * newCapacity * headDim_));
                        std::copy_n(vCache[li].begin() + static_cast<std::ptrdiff_t>(h * oldCapacity * headDim_),
                                    static_cast<std::size_t>(oldCapacity * headDim_),
                                    newV.begin() + static_cast<std::ptrdiff_t>(h * newCapacity * headDim_));
                    }
                }
                kCache[li] = std::move(newK);
                vCache[li] = std::move(newV);

                kCacheInTensor[li] = context_->createTensor(
                    {cnn::DataType::Float32, {numKeyValueHeads_, newCapacity, headDim_}, false, true});
                vCacheInTensor[li] = context_->createTensor(
                    {cnn::DataType::Float32, {numKeyValueHeads_, newCapacity, headDim_}, false, true});
            }

            attnMaskTensor = context_->createTensor({cnn::DataType::Float32, {1, newCapacity + 1}, false, true});
            maskBuffer.assign(static_cast<std::size_t>(newCapacity + 1), 0.0f);
            capacity = newCapacity;
        };

        // Grows capacity (doubling from whatever it currently is, capped at
        // maxSequenceLength_) until cache slot `position` fits, reallocating only when
        // it actually needs to -- called before every dispatchStep(), so the very
        // first call (capacity == 0) always reallocates at currentCapacity_, and every
        // later call is a no-op unless `position` has walked past the current capacity.
        auto ensureCapacityFor = [&](std::int64_t position) {
            if (capacity > position)
            {
                return;
            }
            std::int64_t newCapacity = capacity > 0 ? capacity : currentCapacity_;
            while (newCapacity <= position && newCapacity < maxSequenceLength_)
            {
                newCapacity *= 2;
            }
            reallocateTo(std::min(newCapacity, maxSequenceLength_));
        };

        auto inputIdsTensor = context_->createTensor({cnn::DataType::Int32, {1}, false, true});
        auto ropeCosTensor = context_->createTensor({cnn::DataType::Float32, {1, headDim_}, false, true});
        auto ropeSinTensor = context_->createTensor({cnn::DataType::Float32, {1, headDim_}, false, true});
        auto logitsTensor = context_->createTensor({cnn::DataType::Float32, {1, vocabSize_}, true, false});

        std::vector<std::shared_ptr<cnn::Tensor>> kNewTensor(static_cast<std::size_t>(numLayers_));
        std::vector<std::shared_ptr<cnn::Tensor>> vNewTensor(static_cast<std::size_t>(numLayers_));
        for (std::int64_t layer = 0; layer < numLayers_; ++layer)
        {
            kNewTensor[static_cast<std::size_t>(layer)] = context_->createTensor(
                {cnn::DataType::Float32, {numKeyValueHeads_, 1, headDim_}, true, false});
            vNewTensor[static_cast<std::size_t>(layer)] = context_->createTensor(
                {cnn::DataType::Float32, {numKeyValueHeads_, 1, headDim_}, true, false});
        }

        std::vector<float> logitsBuffer(static_cast<std::size_t>(vocabSize_));
        std::vector<float> newKvBuffer(static_cast<std::size_t>(numKeyValueHeads_ * headDim_));

        // Dispatches the decode graph for `tokenId` at absolute sequence `position`,
        // refreshing logitsBuffer with that position's predictions and folding the
        // graph's k_new/v_new outputs into kCache/vCache at slot `position` for the
        // next call -- used for every prompt token (filling the cache) and every
        // generated token alike, since there is only the one seqLen=1 graph (see
        // CLAUDE.md / architecture.hpp's buildLlamaDecodeGraph()). Callers must call
        // ensureCapacityFor(position) first so `capacity`/the cache tensors already
        // fit `position`.
        auto dispatchStep = [&](std::int32_t tokenId, std::int64_t position) {
            inputIdsTensor->write(&tokenId, sizeof(tokenId));

            auto [cosRow, sinRow] = internal::ropeCosSinForPosition(position, headDim_, ropeTheta_);
            ropeCosTensor->write(cosRow.data(), cosRow.size() * sizeof(float));
            ropeSinTensor->write(sinRow.data(), sinRow.size() * sizeof(float));

            for (std::int64_t i = 0; i < capacity; ++i)
            {
                maskBuffer[static_cast<std::size_t>(i)] = (i < position) ? 0.0f : -1e9f;
            }
            maskBuffer[static_cast<std::size_t>(capacity)] = 0.0f; // current token always attends to itself
            attnMaskTensor->write(maskBuffer.data(), maskBuffer.size() * sizeof(float));

            std::unordered_map<std::string, std::shared_ptr<cnn::Tensor>> inputs = {
                {"input_ids", inputIdsTensor},
                {"rope_cos", ropeCosTensor},
                {"rope_sin", ropeSinTensor},
                {"attn_mask", attnMaskTensor},
            };
            std::unordered_map<std::string, std::shared_ptr<cnn::Tensor>> outputs = {{"logits", logitsTensor}};
            for (std::int64_t layer = 0; layer < numLayers_; ++layer)
            {
                std::size_t li = static_cast<std::size_t>(layer);
                kCacheInTensor[li]->write(kCache[li].data(), kCache[li].size() * sizeof(float));
                vCacheInTensor[li]->write(vCache[li].data(), vCache[li].size() * sizeof(float));
                inputs[llamaKeyCacheInputName(layer)] = kCacheInTensor[li];
                inputs[llamaValueCacheInputName(layer)] = vCacheInTensor[li];
                outputs[llamaKeyCacheOutputName(layer)] = kNewTensor[li];
                outputs[llamaValueCacheOutputName(layer)] = vNewTensor[li];
            }

            auto fence = context_->dispatch(*graph_.graph, inputs, outputs);
            fence->wait();

            logitsTensor->read(logitsBuffer.data(), logitsBuffer.size() * sizeof(float));
            for (std::int64_t layer = 0; layer < numLayers_; ++layer)
            {
                std::size_t li = static_cast<std::size_t>(layer);
                kNewTensor[li]->read(newKvBuffer.data(), newKvBuffer.size() * sizeof(float));
                for (std::int64_t h = 0; h < numKeyValueHeads_; ++h)
                {
                    std::copy_n(newKvBuffer.begin() + static_cast<std::ptrdiff_t>(h * headDim_),
                                static_cast<std::size_t>(headDim_),
                                kCache[li].begin() +
                                    static_cast<std::ptrdiff_t>(h * capacity * headDim_ + position * headDim_));
                }
                vNewTensor[li]->read(newKvBuffer.data(), newKvBuffer.size() * sizeof(float));
                for (std::int64_t h = 0; h < numKeyValueHeads_; ++h)
                {
                    std::copy_n(newKvBuffer.begin() + static_cast<std::ptrdiff_t>(h * headDim_),
                                static_cast<std::size_t>(headDim_),
                                vCache[li].begin() +
                                    static_cast<std::ptrdiff_t>(h * capacity * headDim_ + position * headDim_));
                }
            }
        };

        // Batched-prefill chunk capacity: fixed size (see buildLlamaPrefillGraph()'s
        // doc comment for why it can't vary per call the way the decode capacity
        // does) a prompt must fit within, in one dispatch, to use the fast path
        // below instead of dispatchStep()'s one-token-at-a-time loop. 256 matches
        // kInitialKvCacheCapacity's precedent; clamped so a tiny maxSequenceLength_
        // (test fixtures) never builds a needlessly oversized prefill graph, and
        // batching is skipped outright (kPrefillChunkCapacity < 2) rather than
        // built for a degenerate <2-token capacity.
        constexpr std::int64_t kMaxPrefillChunkCapacity = 256;
        std::int64_t kPrefillChunkCapacity = std::min(kMaxPrefillChunkCapacity, maxSequenceLength_ - 1);

        // Batched-prefill fast path: one dispatch processes the whole prompt (padded
        // out to kPrefillChunkCapacity -- causal masking guarantees padding past the
        // real prompt can never influence any real position's K/V or logits) instead
        // of promptLength sequential single-token dispatchStep() calls. Builds a
        // second, transient copy of buildPrefillGraph_'s graph (and therefore a
        // second copy of every weight it binds) for the duration of this one batch;
        // letting `prefillGraph` go out of scope before phase B frees that copy
        // again -- see buildLlamaPrefillGraph()'s doc comment for why this can't be
        // the same always-resident graph as the decode path.
        auto dispatchPrefillBatch = [&]() {
            ensureCapacityFor(static_cast<std::int64_t>(promptLength) - 1);

            ArchitectureGraphResult prefillGraph = buildPrefillGraph_(kPrefillChunkCapacity);

            std::vector<std::int32_t> paddedIds(static_cast<std::size_t>(kPrefillChunkCapacity), 0);
            std::copy_n(allIds.begin(), promptLength, paddedIds.begin());
            std::int32_t lastIndex = static_cast<std::int32_t>(promptLength) - 1;

            auto prefillInputIdsTensor =
                context_->createTensor({cnn::DataType::Int32, {kPrefillChunkCapacity}, false, true});
            auto lastPositionIndexTensor = context_->createTensor({cnn::DataType::Int32, {1}, false, true});
            prefillInputIdsTensor->write(paddedIds.data(), paddedIds.size() * sizeof(std::int32_t));
            lastPositionIndexTensor->write(&lastIndex, sizeof(lastIndex));

            std::unordered_map<std::string, std::shared_ptr<cnn::Tensor>> inputs = {
                {"input_ids", prefillInputIdsTensor},
                {"last_position_index", lastPositionIndexTensor},
            };
            std::unordered_map<std::string, std::shared_ptr<cnn::Tensor>> outputs = {{"logits", logitsTensor}};

            std::vector<std::shared_ptr<cnn::Tensor>> kChunkTensor(static_cast<std::size_t>(numLayers_));
            std::vector<std::shared_ptr<cnn::Tensor>> vChunkTensor(static_cast<std::size_t>(numLayers_));
            for (std::int64_t layer = 0; layer < numLayers_; ++layer)
            {
                std::size_t li = static_cast<std::size_t>(layer);
                kChunkTensor[li] = context_->createTensor(
                    {cnn::DataType::Float32, {numKeyValueHeads_, kPrefillChunkCapacity, headDim_}, true, false});
                vChunkTensor[li] = context_->createTensor(
                    {cnn::DataType::Float32, {numKeyValueHeads_, kPrefillChunkCapacity, headDim_}, true, false});
                outputs[llamaKeyCacheOutputName(layer)] = kChunkTensor[li];
                outputs[llamaValueCacheOutputName(layer)] = vChunkTensor[li];
            }

            auto fence = context_->dispatch(*prefillGraph.graph, inputs, outputs);
            fence->wait();

            logitsTensor->read(logitsBuffer.data(), logitsBuffer.size() * sizeof(float));

            std::vector<float> kvChunkBuffer(
                static_cast<std::size_t>(numKeyValueHeads_ * kPrefillChunkCapacity * headDim_));
            for (std::int64_t layer = 0; layer < numLayers_; ++layer)
            {
                std::size_t li = static_cast<std::size_t>(layer);
                kChunkTensor[li]->read(kvChunkBuffer.data(), kvChunkBuffer.size() * sizeof(float));
                for (std::int64_t h = 0; h < numKeyValueHeads_; ++h)
                {
                    std::copy_n(kvChunkBuffer.begin() + static_cast<std::ptrdiff_t>(h * kPrefillChunkCapacity * headDim_),
                                promptLength * static_cast<std::size_t>(headDim_),
                                kCache[li].begin() + static_cast<std::ptrdiff_t>(h * capacity * headDim_));
                }
                vChunkTensor[li]->read(kvChunkBuffer.data(), kvChunkBuffer.size() * sizeof(float));
                for (std::int64_t h = 0; h < numKeyValueHeads_; ++h)
                {
                    std::copy_n(kvChunkBuffer.begin() + static_cast<std::ptrdiff_t>(h * kPrefillChunkCapacity * headDim_),
                                promptLength * static_cast<std::size_t>(headDim_),
                                vCache[li].begin() + static_cast<std::ptrdiff_t>(h * capacity * headDim_));
                }
            }
        };

        // Batched prefill needs headroom for its transient second graph (see
        // buildLlamaPrefillGraph()'s doc comment) on top of whatever's already
        // resident. Skipping straight to the safe sequential path when this looks
        // tight is far preferable to attempting it and risking an OOM, which this
        // project hit repeatedly on a memory-constrained machine before this check
        // existed. If either the weights file size or the platform's available-
        // memory figure can't be determined, this safety net just isn't available
        // -- proceed as before (fail open, not closed) rather than unconditionally
        // disabling batched prefill wherever it can't be checked.
        //
        // The required-headroom estimate is device-dependent:
        //  - GpuGeneric: the prefill graph's weight Constants now share the decode
        //    graph's already-uploaded GPU buffers instead of uploading a second
        //    copy (GraphBuilder::constant()'s sharedKey, wired through
        //    weight_loading.cpp) -- confirmed by direct measurement against the
        //    real resident decode graph to add zero extra buffers for a shared
        //    weight. Crucially, `available` below is read *after* the decode
        //    graph is already resident (this check runs inside generate(), which
        //    is always called after Model::load() returns) -- so it already
        //    reflects decode's weight cost being paid. What's left to budget for
        //    is only the prefill graph's own non-weight buffers (per-layer
        //    KV-cache outputs, attention/intermediate activations, all sized by
        //    kPrefillChunkCapacity, not by the weights file): a fixed margin,
        //    with NO weightsFileSizeBytes_ term at all -- adding one here would
        //    double-count a cost `available` already paid for once.
        //  - Every other device (Cpu, Mps, DirectMl): unaffected by the sharing
        //    change above (out of scope for it -- see
        //    campello_gpugeneric_shared_weight_buffers session notes), so still
        //    pays for a real second copy and needs the original ~2x estimate.
        bool memorySafeForBatchedPrefill = true;
        if (weightsFileSizeBytes_ > 0)
        {
            if (auto available = availableMemoryBytes())
            {
                constexpr std::uint64_t kSafetyMarginBytes = 1ull << 30; // 1GB
                constexpr std::uint64_t kGpuGenericFixedExtraBytes = 2ull << 30; // 2GB
                std::uint64_t requiredEstimate = context_->deviceType() == cnn::DeviceType::GpuGeneric
                    ? kGpuGenericFixedExtraBytes + kSafetyMarginBytes
                    : weightsFileSizeBytes_ * 2 + kSafetyMarginBytes;
                memorySafeForBatchedPrefill = (*available >= requiredEstimate);
            }
        }

        // Phase A: prefill. Batches the whole prompt through one dispatch when it
        // fits in kPrefillChunkCapacity (skipped for promptLength==1 -- nothing to
        // batch); falls back to dispatchStep()'s one-token-at-a-time loop otherwise
        // (a longer-than-chunk prompt, a model with buildPrefillGraph_ unset, or
        // memory looking too tight for the transient second graph right now).
        // logitsBuffer ends up holding the prediction for the token right after the
        // prompt either way, ready for phase B's first sample.
        if (promptLength > 1 && static_cast<std::int64_t>(promptLength) <= kPrefillChunkCapacity && buildPrefillGraph_ &&
            memorySafeForBatchedPrefill)
        {
            dispatchPrefillBatch();
        }
        else
        {
            for (std::int64_t pos = 0; pos < static_cast<std::int64_t>(promptLength); ++pos)
            {
                ensureCapacityFor(pos);
                dispatchStep(allIds[static_cast<std::size_t>(pos)], pos);
            }
        }

        // Phase B: decode -- sample from the previous dispatch's logits, then (if
        // continuing) dispatch once for the newly sampled token to extend the cache
        // and obtain the next position's logits.
        std::mt19937 rng(std::random_device{}());
        std::string emittedSoFar;
        std::int64_t nextPos = static_cast<std::int64_t>(promptLength);

        for (std::uint32_t generated = 0; generated < config.maxTokens; ++generated)
        {
            std::int32_t nextId = sampleNextToken(logitsBuffer.data(), vocabSize_, config, rng);
            allIds.push_back(nextId);

            std::vector<std::int32_t> generatedSoFar(allIds.begin() + static_cast<std::ptrdiff_t>(promptLength),
                                                        allIds.end());
            std::string decodedSoFar = tokenizer_->decode(generatedSoFar);

            if (onToken && decodedSoFar.size() > emittedSoFar.size())
            {
                onToken(decodedSoFar.substr(emittedSoFar.size()));
            }
            emittedSoFar = decodedSoFar;

            bool stop = (eosId_ >= 0 && nextId == eosId_);
            for (const std::string &stopSeq : config.stopSequences)
            {
                if (!stopSeq.empty() && decodedSoFar.size() >= stopSeq.size() &&
                    decodedSoFar.compare(decodedSoFar.size() - stopSeq.size(), stopSeq.size(), stopSeq) == 0)
                {
                    stop = true;
                    break;
                }
            }
            if (stop || static_cast<std::int64_t>(allIds.size()) >= maxSequenceLength_)
            {
                break;
            }

            ensureCapacityFor(nextPos);
            dispatchStep(nextId, nextPos);
            ++nextPos;
        }

        std::vector<std::int32_t> generatedIds(allIds.begin() + static_cast<std::ptrdiff_t>(promptLength),
                                                 allIds.end());
        return tokenizer_->decode(generatedIds);
    }

} // namespace systems::leal::campello_llm
