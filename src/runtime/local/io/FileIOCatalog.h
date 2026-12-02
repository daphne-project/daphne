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
#include <string>
#include <tuple>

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

    /**
     * @brief Copy constructor.
     */
    FileIOCatalog(const FileIOCatalog &other);

    /**
     * @brief Destructor; closes all opened shared libraries.
     */
    ~FileIOCatalog();

    /**
     * @brief Assignment operator.
     */
    FileIOCatalog &operator=(const FileIOCatalog &other);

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
                             const std::string &writerSymbol);

    /**
     * @brief Returns a reader function for the given file format and physical data type, using the given engine if
     * specified.
     *
     * @param ext The file format (filename extension).
     * @param dt The physical data type produced by this reader.
     * @param engine The name of the preferred engine or an empty string if no particular engine is preferred.
     * @return The reader function.
     */
    GenericReader getReader(const std::string &ext, PhyDataType dt, const std::string &engine);

    /**
     * @brief Returns a writer function for the given file format and physical data type, using the given engine if
     * specified.
     *
     * @param ext The file format (filename extension).
     * @param dt The physical data type consumed by this writer.
     * @param engine The name of the preferred engine or an empty string if no particular engine is preferred.
     * @return The writer function.
     */
    GenericWriter getWriter(const std::string &ext, PhyDataType dt, const std::string &engine);

    /**
     * @brief Returns the default options of the highest-priority reader/writer pair for the given file format and
     * physical data type, using the given engine if specified.
     *
     * @param ext The file format (filename extension).
     * @param dt The physical data type produced by this reader/consumed by this writer.
     * @param engine The name of the preferred engine or an empty string if no particular engine is preferred.
     * @return The default options.
     */
    const IOOptions &getOptions(const std::string &ext, PhyDataType dt, const std::string &engine) const;

    /**
     * @brief Prints information on the registered readers to the given stream.
     *
     * @param os The stream to print to.
     */
    void dumpReaders(std::ostream &os = std::cerr) const;

    /**
     * @brief Prints information on the registered writers to the given stream.
     *
     * @param os The stream to print to.
     */
    void dumpWriters(std::ostream &os = std::cerr) const;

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
     * @param ext The file format (filename extension).
     * @param dt The physical data type.
     * @param engine The engine name.
     * @return The key.
     */
    const KeyT *findBestKey(const std::string &ext, PhyDataType dt, const std::string &engine) const;

    /**
     * @brief Returns the reader function for the reader with the given key; loads this function from the shared lib
     * using `dlopen()`/`dlsym()` if not done before.
     *
     * @param k The key of the reader to return.
     * @return The reader function.
     */
    GenericReader ensureReaderLoaded(const KeyT &k);

    /**
     * @brief Returns the writer function for the writer with the given key; loads this function from the shared lib
     * using `dlopen()`/`dlsym()` if not done before.
     *
     * @param k The key of the writer to return.
     * @return The writer function.
     */
    GenericWriter ensureWriterLoaded(const KeyT &k);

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