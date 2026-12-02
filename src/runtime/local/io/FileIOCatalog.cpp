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

#include <runtime/local/datastructures/Frame.h>
#include <runtime/local/datastructures/ValueTypeCode.h>
#include <runtime/local/io/FileIOCatalog.h>

#include <stdexcept>
#include <string>

#include <cstddef>
#include <dlfcn.h>

FileIOCatalog::FileIOCatalog(const FileIOCatalog &other) {
    extSpecs = other.extSpecs;
    libHandles = other.libHandles; // shallow copy of handles is fine (process-global)
}

FileIOCatalog::~FileIOCatalog() {
    // Close all opened shared libraries.
    for (auto [_, handle] : libHandles)
        // TODO Should we do anything in case dlclose() fails (non-zero return value)?
        dlclose(handle);
}

FileIOCatalog &FileIOCatalog::operator=(const FileIOCatalog &other) {
    if (this != &other) {
        extSpecs = other.extSpecs;
        libHandles = other.libHandles;
    }
    return *this;
}

void FileIOCatalog::registerIOExtension(const std::string &ext, PhyDataType dt, const std::string &engine, int priority,
                                        const IOOptions &defaultOpts, const std::string &libPath,
                                        const std::string &readerSymbol, const std::string &writerSymbol) {
    if (readerSymbol.empty() && writerSymbol.empty())
        throw std::runtime_error("an IO extension must specify a reader and/or a writer");

    KeyT k{ext, dt, engine, priority};

    // Reject if anything already exists for this full key
    if (extSpecs.find(k) != extSpecs.end())
        throw std::runtime_error("duplicate plug-in registration for filename extension `" + ext + "`, engine `" +
                                 engine + "`, data type `" + phyDataTypes[static_cast<int>(dt)] + "` and priority " +
                                 std::to_string(priority));

    extSpecs[k] = IOExtensionSpec{libPath, readerSymbol, writerSymbol, defaultOpts, nullptr, nullptr};
}

GenericReader FileIOCatalog::getReader(const std::string &ext, PhyDataType dt, const std::string &engine) {
    const KeyT *best = findBestKey(ext, dt, engine);

    // Error, if no qualifying reader exists.
    if (!best)
        throw std::runtime_error("no suitable reader found in the catalog");

    return ensureReaderLoaded(*best);
}

GenericWriter FileIOCatalog::getWriter(const std::string &ext, PhyDataType dt, const std::string &engine) {
    const KeyT *best = findBestKey(ext, dt, engine);

    // Error, if no qualifying writer exists.
    if (!best)
        throw std::runtime_error("no suitable writer found in the catalog");

    return ensureWriterLoaded(*best);
}

const IOOptions &FileIOCatalog::getOptions(const std::string &ext, PhyDataType dt, const std::string &engine) const {
    const KeyT *best = findBestKey(ext, dt, engine);
    if (!best)
        throw std::runtime_error("no suitable options found in the catalog");
    return extSpecs.at(*best).defaultOpts;
}

void FileIOCatalog::dumpReaders(std::ostream &os) const {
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

void FileIOCatalog::dumpWriters(std::ostream &os) const {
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

IOOptions FileIOCatalog::mergeOptions(const std::string &ext, PhyDataType dt, const std::string &engine,
                                      const Frame *opts, FileIOCatalog &cat) {
    // Ask the catalog for defaults for this (ext, dt, engine).
    // If engine == "", catalog should pick highest-priority impl.
    const IOOptions &defaults = cat.getOptions(ext, dt, engine);

    const size_t numRows = opts->getNumRows();
    const size_t numCols = opts->getNumCols();

    if (opts == nullptr || (numRows == 0 && numCols == 0))
        return defaults;

    if (numRows != 1)
        throw std::runtime_error("the file reader/writer options must be either an empty frame (zero rows and zero "
                                 "columns) or a frame with exactly one row, but found " +
                                 std::to_string(numRows) + " rows");

    IOOptions merged = defaults;

    const std::string *labels = opts->getLabels();
    for (size_t c = 0; c < numCols; ++c) {
        const std::string &key = labels[c];

        // Ignore the key "engine" because it is only used for optionally selecting a particular extension, but cannot
        // be used as the name of an extension-specific option.
        if (key == "engine")
            continue;

        std::string value;
        switch (opts->getColumnType(c)) {
        case ValueTypeCode::STR:
            value = opts->getColumn<std::string>(c)->get(0, 0);
            break;
        case ValueTypeCode::I1:
            value = opts->getColumn<bool>(c)->get(0, 0) ? "true" : "false";
            break;
        case ValueTypeCode::SI64:
            value = std::to_string(opts->getColumn<int64_t>(c)->get(0, 0));
            break;
        case ValueTypeCode::F64:
            value = std::to_string(opts->getColumn<double>(c)->get(0, 0));
            break;
        default:
            throw std::runtime_error("unsupported column type for option `" + key +
                                     "`, expected either string, bool, int64_t, or double");
        }

        // Only override known plugin options
        auto itKnown = merged.find(key);
        if (itKnown == merged.end()) {
            // silently ignore unknown keys instead of throwing if you prefer:
            // continue;
            throw std::runtime_error("unknown option: `" + key + "`");
        }

        merged[key] = value;
    }

    return merged;
}

std::string FileIOCatalog::extractEngine(const Frame *opts) {
    const size_t numRows = opts->getNumRows();
    const size_t numCols = opts->getNumCols();

    if (opts == nullptr || (numRows == 0 && numCols == 0))
        return "";

    if (numRows != 1)
        throw std::runtime_error("the file reader/writer options must be either an empty frame (zero rows and zero "
                                 "columns) or a frame with exactly one row, but found " +
                                 std::to_string(numRows) + " rows");

    const std::string *labels = opts->getLabels();
    for (size_t c = 0; c < numCols; ++c)
        if (labels[c] == "engine") {
            ValueTypeCode vtc = opts->getColumnType(c);
            if (vtc == ValueTypeCode::STR)
                return opts->getColumn<std::string>(c)->get(0, 0);
            else
                throw std::runtime_error(
                    "the attribute `engine` of the reader/writer options must be of type string, but found `" +
                    ValueTypeUtils::cppNameForCode(vtc) + "`");
        }
    return "";
}

const FileIOCatalog::KeyT *FileIOCatalog::findBestKey(const std::string &ext, PhyDataType dt,
                                                      const std::string &engine) const {
    const KeyT *best = nullptr;
    for (auto &kv : extSpecs) {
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

GenericReader FileIOCatalog::ensureReaderLoaded(const KeyT &k) {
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

GenericWriter FileIOCatalog::ensureWriterLoaded(const KeyT &k) {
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