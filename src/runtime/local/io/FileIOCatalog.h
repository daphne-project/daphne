/*
 * Copyright 2026 The DAPHNE Consortium
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <functional>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

#include <dlfcn.h>

struct FileMetaData;
class DaphneContext;
class Frame;

/**
 * @brief Enum for run-time representation of physical data types.
 */
enum class PhyDataType { FRAME, DENSEMATRIX, CSRMATRIX };

/**
 * @brief Array of the "names" of the `PhyDataType`s.
 *
 * Must contain the same elements as `PhyDataType` in the same order, such that we can obtain the name corresponding to
 * a `PhyDataType` `dt` by `phyDataTypes[static_cast<int>(dt)]`.
 */
static std::string phyDataTypes[] = {"Frame", "DenseMatrix", "CSRMatrix"};

/**
 * @brief Options of readers/writers (key-value pairs).
 */
// TODO move to another file; otherwise, all readers/writers need to include FileIOCatalog.h (which seems
// counter-intuitive), since this type is part of the reader/writer signature
using IOOptions = std::map<std::string, std::string>;

/**
 * @brief Function type of a file reader.
 */
using GenericReader = std::function<void(void *res, const FileMetaData &fmd, const char *filename,
                                         const IOOptions &opts, DaphneContext *ctx)>;

/**
 * @brief Function type of a file writer.
 */
// TODO why do we need the file meta data here
using GenericWriter = std::function<void(const void *data, const FileMetaData &fmd, const char *filename,
                                         const IOOptions &opts, DaphneContext *ctx)>;

/**
 * @brief Specification of an IO extension.
 */
// TODO rename to IOExtension or the like
struct IOExtensionSpec {
    /**
     * @brief The path to the shared library providing the reader/writer functions.
     */
    std::string libPath;

    /**
     * @brief The name of the reader function.
     *
     * Empty string indicates that the IO extension does not provide a reader.
     */
    std::string readerSymbol;

    /**
     * @brief The name of the writer function.
     *
     * Empty string indicates that the IO extension does not provide a writer.
     */
    std::string writerSymbol;

    /**
     * @brief The options of this reader/writer and their default values.
     */
    IOOptions defaultOpts;

    /**
     * @brief The function pointer for the reader function.
     *
     * Initially `nullptr`. Set when the reader is used for the first time.
     */
    GenericReader reader; // nullptr if not loaded yet

    /**
     * @brief The function pointer for the writer function.
     *
     * Initially `nullptr`. Set when the writer is used for the first time.
     */
    GenericWriter writer;
};

/**
 * @brief Stores information on file readers/writers registered in DAPHNE.
 *
 * Each file IO extension is represented by:
 * - a key (of type `Key4`), consisting of:
 *   - a file format (represented by its filename extension, including a dot; e.g., `".csv"`)
 *   - the physical data type the reader produces/the writer consumes
 *   - an engine name (basically the name of the IO extension, can be specified by users in DaphneDSL to enforce the
 *     usage of a particular IO extension)
 *   - a priority (whenever a reader/writer is needed but no engine is specified, the highest-priority qualifying
 *     reader/writer is used)
 * - a value (of type `IOExtensionSpec`), consisting of:
 *   - the path to the shared library providing the reader/writer functions
 *   - the names of the reader and writer functions (each of them can be the empty string, indicating that the IO
 *     extension provides only a reader or only a writer)
 *   - a set of options and their default values
 *   - the function pointers for the reader/writer functions
 *
 * Initially, the `FileIOCatalog` is empty (no registered readers/writers). An IO extension must first be registered
 * with all its information (see above). Then, readers/writers for a specific file format, a physical data type, and
 * (perhaps) an engine can be retrieved.
 *
 * For efficiency, the shared library of the IO extension is not opened when the IO extension is registered, but when
 * its reader/writer is requested for the first time. This procedure ensures that, in a setting with many registered IO
 * extensions, only the ones actually needed during the current invocation of DAPHNE are opened.
 */
class FileIOCatalog {
  public:
    /**
     * @brief Default constructor.
     */
    FileIOCatalog() = default;

    ~FileIOCatalog() {
        // Close all opened shared libraries.
        for (auto [_, handle] : libHandles)
            // TODO Should we do anything in case dlclose() fails (non-zero return value)?
            dlclose(handle);
    }

    /**
     * @brief Registers a pair of functions as a reader/writer for a certain file format.
     *
     * @param ext The file format (filename extension).
     * @param dt The physical data type produced by this reader/consumed by this writer.
     * @param engine The engine name.
     * @param priority The priority of this reader/writer among other readers/writers for the same file format and
     * physical data type.
     * @param defaultOpts The default values of all options of this reader/writer.
     * @param libPath The path to the shared library providing the reader/writer functions.
     * @param readerSymbol The function name of the reader; or empty string if there is no reader.
     * @param writerSymbol The function name of the writer; or empty string if there is no writer.
     */
    void registerIOExtension(const std::string &ext, PhyDataType dt, const std::string &engine, int priority,
                             const IOOptions &defaultOpts, const std::string &libPath, const std::string &readerSymbol,
                             const std::string &writerSymbol) {
        if (readerSymbol.empty() && writerSymbol.empty())
            throw std::runtime_error("an IO extension must specify a reader and/or a writer");

        KeyT k{ext, dt, engine, priority};

        // Reject if anything already exists for this full key
        if (extSpecs.find(k) != extSpecs.end())
            throw std::runtime_error("duplicate plug-in registration for filename extension `" + ext + "`, engine `" +
                                     engine + "`, data type `" + phyDataTypes[static_cast<int>(dt)] +
                                     "` and priority " + std::to_string(priority));

        extSpecs[k] = IOExtensionSpec{libPath, readerSymbol, writerSymbol, defaultOpts, nullptr, nullptr};
    }

    /**
     * @brief Returns a reader function for the given file format and physical data type, using the given engine if
     * specified.
     *
     * @param ext The file format (filename extension).
     * @param dt The physical data type produced by this reader.
     * @param engine The name of the preferred engine or an empty string if no particular engine is preferred.
     * @return The reader function.
     */
    GenericReader getReader(const std::string &ext, PhyDataType dt, const std::string &engine) {
        const KeyT *best = findBestKey(extSpecs, ext, dt, engine);

        // Error, if no qualifying reader exists.
        if (!best)
            throw std::runtime_error("no suitable reader found in the catalog");

        return ensureReaderLoaded(*best);
    }

    /**
     * @brief Returns a writer function for the given file format and physical data type, using the given engine if
     * specified.
     *
     * @param ext The file format (filename extension).
     * @param dt The physical data type consumed by this writer.
     * @param engine The name of the preferred engine or an empty string if no particular engine is preferred.
     * @return The writer function.
     */
    GenericWriter getWriter(const std::string &ext, PhyDataType dt, const std::string &engine) {
        const KeyT *best = findBestKey(extSpecs, ext, dt, engine);

        // Error, if no qualifying writer exists.
        if (!best)
            throw std::runtime_error("no suitable writer found in the catalog");

        return ensureWriterLoaded(*best);
    }

    /**
     * @brief Returns the default options of the highest-priority reader/writer pair for the given file format and
     * physical data type, using the given engine if specified.
     *
     * @param ext The file format (filename extension).
     * @param dt The physical data type produced by this reader/consumed by this writer.
     * @param engine The name of the preferred engine or an empty string if no particular engine is preferred.
     * @return The default options.
     */
    const IOOptions &getOptions(const std::string &ext, PhyDataType dt, const std::string &engine) const {
        const KeyT *best = findBestKey(extSpecs, ext, dt, engine);
        if (!best)
            throw std::runtime_error("no suitable options found in the catalog");
        return extSpecs.at(*best).defaultOpts;
    }

    FileIOCatalog(const FileIOCatalog &other) {
        extSpecs = other.extSpecs;
        libHandles = other.libHandles; // shallow copy of handles is fine (process-global)
    }

    FileIOCatalog &operator=(const FileIOCatalog &other) {
        if (this != &other) {
            extSpecs = other.extSpecs;
            libHandles = other.libHandles;
        }
        return *this;
    }

    /**
     * @brief Prints information on the registered readers to the given stream.
     *
     * @param os The stream to print to.
     */
    void dumpReaders(std::ostream &os = std::cerr) const {
        os << "=== FileIOCatalog: Readers ===\n";
        for (const auto &kv : extSpecs) {
            const auto &k = kv.first;
            const auto &spec = kv.second;
            if (spec.readerSymbol.empty())
                continue; // writer-only; skip

            const std::string &ext = std::get<0>(k);
            PhyDataType dt = static_cast<PhyDataType>(std::get<1>(k));
            const std::string &engine = std::get<2>(k);
            int prio = std::get<3>(k);
            bool loaded = spec.reader != nullptr;
            os << "  [" << (loaded ? "    " : "non-") << "loaded] ext='" << ext
               << "'  dt=" << phyDataTypes[static_cast<int>(dt)] << "  engine='" << engine << "'  priority=" << prio
               << "  symbol='" << spec.readerSymbol << "'"
               << "  lib='" << spec.libPath << "'"
               << "\n";
        }
    }

    /**
     * @brief Prints information on the registered writers to the given stream.
     *
     * @param os The stream to print to.
     */
    void dumpWriters(std::ostream &os = std::cerr) const {
        os << "=== FileIOCatalog: Writers ===\n";
        for (const auto &kv : extSpecs) {
            const auto &k = kv.first;
            const auto &spec = kv.second;
            if (spec.writerSymbol.empty())
                continue; // reader-only; skip

            const std::string &ext = std::get<0>(k);
            PhyDataType dt = static_cast<PhyDataType>(std::get<1>(k));
            const std::string &engine = std::get<2>(k);
            int prio = std::get<3>(k);
            bool loaded = spec.writer != nullptr;
            os << "  [" << (loaded ? "    " : "non-") << "loaded] ext='" << ext
               << "'  dt=" << phyDataTypes[static_cast<int>(dt)] << "  engine='" << engine << "'  priority=" << prio
               << "  symbol='" << spec.writerSymbol << "'"
               << "  lib='" << spec.libPath << "'"
               << "\n";
        }
    }

    /**
     * @brief Merges the given reader/writer options with the default options (overrides the defaults with the given
     * ones).
     *
     * @param ext The file format (filename extension).
     * @param dt The physical data type.
     * @param engine The engine name. If specified, the default options of the reader/writer of this engine are used;
     * otherwise (empty string), the options of the highest-priority reader/writer of any engine are used.
     * @param opts The given reader/writer options. Key-value pairs represented by a single-row `Frame` with one column
     * per specified option (the column label is the key, the uvalue in row 0 is the value).
     * @param cat The `FileIOCatalog` to use.
     * @return The merged options represented by an instance of `IOOptions`.
     */
    static IOOptions mergeOptions(const std::string &ext, PhyDataType dt, const std::string &engine, const Frame *opts,
                                  FileIOCatalog &cat);

    /**
     * @brief Extracts the engine name from the given reader/writer options.
     *
     * @param opts The given reader/writer options. Key-value pairs represented by a single-row `Frame` with one column
     * per specified option (the column label is the key, the value in row 0 is the value).
     * @return The value for key "engine"; or an empty string if this key does not exist.
     */
    static std::string extractEngine(const Frame *opts);

  private:
    /**
     * @brief Composite key of a reader/writer in the catalog.
     */
    using KeyT = std::tuple<std::string /*file format (filename extension)*/, PhyDataType /*physical data type*/,
                            std::string /*engine*/, int /*priority*/>;

    /**
     * @brief Returns the key of the best matching reader/writer for the given file format and physical data type. If
     * the engine is specified, only readers/writers of this engine are considered; otherwise (empty string), the key of
     * the highest-priority reader/writer of any engine is returned.
     *
     * @tparam MapT The type of the map (e.g., `std::map<std::string, std::string>`).
     * @param m The map to search in.
     * @param ext The file format (filename extension).
     * @param dt The physical data type.
     * @param engine The engine name.
     * @return The key.
     */
    template <class MapT>
    static const KeyT *findBestKey(const MapT &m, const std::string &ext, PhyDataType dt, const std::string &engine) {
        const KeyT *best = nullptr;
        for (auto &kv : m) {
            const auto &k = kv.first;
            const auto &kExt = std::get<0>(k);
            const auto kDt = std::get<1>(k);
            const auto &kEngine = std::get<2>(k);
            const auto kPrio = std::get<3>(k);
            if (kExt == ext && kDt == dt && (engine.empty() || kEngine == engine)) {
                if (!best || std::get<3>(*best) < kPrio)
                    best = &k;
            }
        }
        return best;
    }

    /**
     * @brief Returns the reader function for the reader with the given key; loads this function from the shared lib
     * using `dlopen()`/`dlsym()` if not done before.
     *
     * @param k The key of the reader to return.
     * @return The reader function.
     */
    GenericReader ensureReaderLoaded(const KeyT &k) {
        auto it = extSpecs.find(k);
        if (it == extSpecs.end())
            throw std::runtime_error("no reader for requested key");

        auto &spec = it->second;

        // If no reader function name is specified, error.
        if (spec.readerSymbol.empty())
            throw std::runtime_error("no reader symbol specified");

        // If the reader function has already been used, reuse its function pointer.
        if (spec.reader)
            return spec.reader;

        // If the reader function has not been used yet, load its shared lib (if necessary), retrieve the reader's
        // function pointer, and keep it for later reuse.
        void *&h = libHandles[spec.libPath];
        if (!h) {
            h = dlopen(spec.libPath.c_str(), RTLD_LAZY | RTLD_LOCAL);
            if (!h)
                throw std::runtime_error("dlopen() failed for `" + spec.libPath + "`: " + std::string(dlerror()));
        }
        using ReaderFn = void (*)(void *, const FileMetaData &, const char *, const IOOptions &, DaphneContext *);
        void *sym = dlsym(h, spec.readerSymbol.c_str());
        if (!sym)
            throw std::runtime_error("dlsym() failed for ''" + spec.readerSymbol + "` in `" + spec.libPath +
                                     "`: " + std::string(dlerror()));

        spec.reader = GenericReader(reinterpret_cast<ReaderFn>(sym));
        return spec.reader;
    }

    /**
     * @brief Returns the writer function for the writer with the given key; loads this function from the shared lib
     * using `dlopen()`/`dlsym()` if not done before.
     *
     * @param k The key of the writer to return.
     * @return The writer function.
     */
    GenericWriter ensureWriterLoaded(const KeyT &k) {
        auto it = extSpecs.find(k);
        if (it == extSpecs.end())
            throw std::runtime_error("no writer for requested key");

        auto &spec = it->second;

        // If no writer function name is specified, error.
        if (spec.writerSymbol.empty())
            throw std::runtime_error("no writer symbol specified");

        // If the writer function has already been used, reuse its function pointer.
        if (spec.writer)
            return spec.writer;

        // If the writerer function has not been used yet, load its shared lib (if necessary), retrieve the writer's
        // function pointer, and keep it for later reuse.
        void *&h = libHandles[spec.libPath];
        if (!h) {
            h = dlopen(spec.libPath.c_str(), RTLD_LAZY | RTLD_LOCAL);
            if (!h)
                throw std::runtime_error("dlopen() failed for `" + spec.libPath + "`: " + std::string(dlerror()));
        }
        using WriterFn = void (*)(const void *, const FileMetaData &, const char *, const IOOptions &, DaphneContext *);
        void *sym = dlsym(h, spec.writerSymbol.c_str());
        if (!sym)
            throw std::runtime_error("dlsym() failed for `" + spec.writerSymbol + "` in `" + spec.libPath +
                                     "`: " + std::string(dlerror()));

        spec.writer = GenericWriter(reinterpret_cast<WriterFn>(sym));
        return spec.writer;
    }

    /**
     * @brief IO extension specifications, by key.
     *
     * Populated upon registration of an IO extension.
     */
    std::map<KeyT, IOExtensionSpec> extSpecs;

    /**
     * @brief Handles of shared libraries opened using `dlopen()`, by path to shared lib.
     *
     * Populated upon first use of a reader/writer function from a shared lib.
     */
    std::map<std::string, void *> libHandles;
};