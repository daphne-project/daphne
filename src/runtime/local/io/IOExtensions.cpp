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

#include <parser/metadata/MetaDataParser.h>
#include <runtime/local/datastructures/CSRMatrix.h>
#include <runtime/local/datastructures/DataObjectFactory.h>
#include <runtime/local/datastructures/DenseMatrix.h>
#include <runtime/local/datastructures/Frame.h>
#include <runtime/local/io/FileIOCatalog.h> // TODO only for IOOptions
#include <runtime/local/io/FileMetaData.h>
#include <runtime/local/io/ReadCsv.h>
#include <runtime/local/io/ReadDaphne.h>
#include <runtime/local/io/ReadMM.h>
#include <runtime/local/io/ReadParquet.h>
#include <runtime/local/io/WriteCsv.h>
#include <runtime/local/io/WriteDaphne.h>

#include <stdexcept>

// ********************************************************************************
// Read CSV
// ********************************************************************************

extern "C" void readCsv__DenseMatrix(void *&res, const FileMetaData &fmd, const char *filename, IOOptions &opts,
                                     DaphneContext *ctx) {
#define MAKE_CASE(vtc, VT)                                                                                             \
    case vtc: {                                                                                                        \
        if (res == nullptr)                                                                                            \
            res = DataObjectFactory::create<DenseMatrix<VT>>(fmd.numRows, fmd.numCols, false);                         \
        auto resMat = reinterpret_cast<DenseMatrix<VT> *>(res);                                                        \
        readCsv(resMat, filename, fmd.numRows, fmd.numCols, ',');                                                      \
        res = resMat;                                                                                                  \
        break;                                                                                                         \
    }

    switch (fmd.schema[0]) {
        MAKE_CASE(ValueTypeCode::F64, double);
        MAKE_CASE(ValueTypeCode::F32, float);
        MAKE_CASE(ValueTypeCode::UI64, uint64_t);
        MAKE_CASE(ValueTypeCode::UI32, uint32_t);
        MAKE_CASE(ValueTypeCode::UI8, uint8_t);
        MAKE_CASE(ValueTypeCode::SI64, int64_t);
        MAKE_CASE(ValueTypeCode::SI32, int32_t);
        MAKE_CASE(ValueTypeCode::SI8, int8_t);
        MAKE_CASE(ValueTypeCode::STR, std::string);
    default:
        throw std::runtime_error("unsupported value type");
    }

#undef MAKE_CASE
}

extern "C" void readCsv__CSRMatrix(void *&res, const FileMetaData &fmd, const char *filename, IOOptions &opts,
                                   DaphneContext *ctx) {
    if (fmd.numNonZeros == -1)
        throw std::runtime_error("currently reading of sparse matrices requires a number of non zeros to be defined");

    // FIXME: ensure file is sorted, or set `sorted` argument correctly
#define MAKE_CASE(vtc, VT)                                                                                             \
    case vtc: {                                                                                                        \
        if (res == nullptr)                                                                                            \
            res = DataObjectFactory::create<CSRMatrix<VT>>(fmd.numRows, fmd.numCols, fmd.numNonZeros, false);          \
        auto resMat = reinterpret_cast<CSRMatrix<VT> *>(res);                                                          \
        readCsv(resMat, filename, fmd.numRows, fmd.numCols, ',', fmd.numNonZeros, true);                               \
        res = resMat;                                                                                                  \
        break;                                                                                                         \
    }

    switch (fmd.schema[0]) {
        MAKE_CASE(ValueTypeCode::F64, double);
        MAKE_CASE(ValueTypeCode::F32, float);
        MAKE_CASE(ValueTypeCode::UI64, uint64_t);
        MAKE_CASE(ValueTypeCode::UI32, uint32_t);
        MAKE_CASE(ValueTypeCode::UI8, uint8_t);
        MAKE_CASE(ValueTypeCode::SI64, int64_t);
        MAKE_CASE(ValueTypeCode::SI32, int32_t);
        MAKE_CASE(ValueTypeCode::SI8, int8_t);
        // MAKE_CASE(ValueTypeCode::STR, std::string);
    default:
        throw std::runtime_error("unsupported value type");
    }

#undef MAKE_CASE
}

extern "C" void readCsv__Frame(void *&res, const FileMetaData &fmd, const char *filename, IOOptions &opts,
                               DaphneContext *ctx) {
    ValueTypeCode *schema;
    if (fmd.isSingleValueType) {
        schema = new ValueTypeCode[fmd.numCols];
        for (size_t i = 0; i < fmd.numCols; i++)
            schema[i] = fmd.schema[0];
    } else
        schema = const_cast<ValueTypeCode *>(fmd.schema.data());

    const std::string *labels;
    if (fmd.labels.empty())
        labels = nullptr;
    else
        labels = fmd.labels.data();

    if (res == nullptr)
        res = DataObjectFactory::create<Frame>(fmd.numRows, fmd.numCols, schema, labels, false);

    readCsv(reinterpret_cast<Frame *&>(res), filename, fmd.numRows, fmd.numCols, ',', schema);

    if (fmd.isSingleValueType)
        delete[] schema;
}

// ********************************************************************************
// Read Parquet
// ********************************************************************************

extern "C" void readParquet__DenseMatrix(void *&res, const FileMetaData &fmd, const char *filename, IOOptions &opts,
                                         DaphneContext *ctx) {
    if (fmd.schema[0] == ValueTypeCode::STR)
        throw std::runtime_error("reading string-valued Parquet files is not supported (yet)");

#define MAKE_CASE(vtc, VT)                                                                                             \
    case vtc: {                                                                                                        \
        if (res == nullptr)                                                                                            \
            res = DataObjectFactory::create<DenseMatrix<VT>>(fmd.numRows, fmd.numCols, false);                         \
        auto resMat = reinterpret_cast<DenseMatrix<VT> *>(res);                                                        \
        readParquet(resMat, filename, fmd.numRows, fmd.numCols);                                                       \
        res = resMat;                                                                                                  \
        break;                                                                                                         \
    }

    switch (fmd.schema[0]) {
        MAKE_CASE(ValueTypeCode::F64, double);
        MAKE_CASE(ValueTypeCode::F32, float);
        MAKE_CASE(ValueTypeCode::UI64, uint64_t);
        MAKE_CASE(ValueTypeCode::UI32, uint32_t);
        MAKE_CASE(ValueTypeCode::UI8, uint8_t);
        MAKE_CASE(ValueTypeCode::SI64, int64_t);
        MAKE_CASE(ValueTypeCode::SI32, int32_t);
        MAKE_CASE(ValueTypeCode::SI8, int8_t);
        // MAKE_CASE(ValueTypeCode::STR, std::string);
    default:
        throw std::runtime_error("unsupported value type");
    }

#undef MAKE_CASE
}

extern "C" void readParquet__CSRMatrix(void *&res, const FileMetaData &fmd, const char *filename, IOOptions &opts,
                                       DaphneContext *ctx) {
#define MAKE_CASE(vtc, VT)                                                                                             \
    case vtc: {                                                                                                        \
        if (res == nullptr)                                                                                            \
            res = DataObjectFactory::create<CSRMatrix<VT>>(fmd.numRows, fmd.numCols, fmd.numNonZeros, false);          \
        auto resMat = reinterpret_cast<CSRMatrix<VT> *>(res);                                                          \
        readParquet(resMat, filename, fmd.numRows, fmd.numCols, fmd.numNonZeros, false);                               \
        res = resMat;                                                                                                  \
        break;                                                                                                         \
    }

    switch (fmd.schema[0]) {
        MAKE_CASE(ValueTypeCode::F64, double);
        MAKE_CASE(ValueTypeCode::F32, float);
        MAKE_CASE(ValueTypeCode::UI64, uint64_t);
        MAKE_CASE(ValueTypeCode::UI32, uint32_t);
        MAKE_CASE(ValueTypeCode::UI8, uint8_t);
        MAKE_CASE(ValueTypeCode::SI64, int64_t);
        MAKE_CASE(ValueTypeCode::SI32, int32_t);
        MAKE_CASE(ValueTypeCode::SI8, int8_t);
        // MAKE_CASE(ValueTypeCode::STR, std::string);
    default:
        throw std::runtime_error("unsupported value type");
    }

#undef MAKE_CASE
}

// ********************************************************************************
// Read MatrixMarket
// ********************************************************************************

// This internal function is required for a compile-time check (if constexpr) of the value type.
template <typename DT>
void readMatrixMarket__internal(DT *&res, const FileMetaData &fmd, const char *filename, IOOptions &opts,
                                DaphneContext *ctx) {
    if constexpr (std::is_same<typename DT::VT, std::string>::value)
        throw std::runtime_error("reading string-valued MatrixMarket files is not supported (yet)");
    else
        readMM(res, filename);
}

extern "C" void readMatrixMarket__DenseMatrix(void *&res, const FileMetaData &fmd, const char *filename,
                                              IOOptions &opts, DaphneContext *ctx) {

#define MAKE_CASE(vtc, VT)                                                                                             \
    case vtc: {                                                                                                        \
        auto resMat = reinterpret_cast<DenseMatrix<VT> *>(res);                                                        \
        readMatrixMarket__internal(resMat, fmd, filename, opts, ctx);                                                  \
        res = resMat;                                                                                                  \
        break;                                                                                                         \
    }

    switch (fmd.schema[0]) {
        MAKE_CASE(ValueTypeCode::F64, double);
        MAKE_CASE(ValueTypeCode::F32, float);
        MAKE_CASE(ValueTypeCode::UI64, uint64_t);
        MAKE_CASE(ValueTypeCode::UI32, uint32_t);
        MAKE_CASE(ValueTypeCode::UI8, uint8_t);
        MAKE_CASE(ValueTypeCode::SI64, int64_t);
        MAKE_CASE(ValueTypeCode::SI32, int32_t);
        MAKE_CASE(ValueTypeCode::SI8, int8_t);
        MAKE_CASE(ValueTypeCode::STR, std::string);
    default:
        throw std::runtime_error("unsupported value type");
    }

#undef MAKE_CASE
}

extern "C" void readMatrixMarket__CSRMatrix(void *&res, const FileMetaData &fmd, const char *filename, IOOptions &opts,
                                            DaphneContext *ctx) {
#define MAKE_CASE(vtc, VT)                                                                                             \
    case vtc: {                                                                                                        \
        auto resMat = reinterpret_cast<CSRMatrix<VT> *>(res);                                                          \
        readMatrixMarket__internal(resMat, fmd, filename, opts, ctx);                                                  \
        res = resMat;                                                                                                  \
        break;                                                                                                         \
    }

    switch (fmd.schema[0]) {
        MAKE_CASE(ValueTypeCode::F64, double);
        MAKE_CASE(ValueTypeCode::F32, float);
        MAKE_CASE(ValueTypeCode::UI64, uint64_t);
        MAKE_CASE(ValueTypeCode::UI32, uint32_t);
        MAKE_CASE(ValueTypeCode::UI8, uint8_t);
        MAKE_CASE(ValueTypeCode::SI64, int64_t);
        MAKE_CASE(ValueTypeCode::SI32, int32_t);
        MAKE_CASE(ValueTypeCode::SI8, int8_t);
        // MAKE_CASE(ValueTypeCode::STR, std::string);
    default:
        throw std::runtime_error("unsupported value type");
    }

#undef MAKE_CASE
}

// ********************************************************************************
// Write CSV
// ********************************************************************************

extern "C" void writeCsv__DenseMatrix(void const *arg, const FileMetaData &fmd, const char *filename, IOOptions &opts,
                                      DaphneContext *ctx) {
    File *file = openFileForWrite(filename);
    FileMetaData metaData(reinterpret_cast<const Structure *>(arg)->getNumRows(),
                          reinterpret_cast<const Structure *>(arg)->getNumCols(), true, fmd.schema[0]);
    MetaDataParser::writeMetaData(filename, metaData);

#define MAKE_CASE(vtc, VT)                                                                                             \
    case vtc:                                                                                                          \
        writeCsv(reinterpret_cast<const DenseMatrix<VT> *>(arg), file);                                                \
        break;

    switch (fmd.schema[0]) {
        MAKE_CASE(ValueTypeCode::F64, double);
        MAKE_CASE(ValueTypeCode::F32, float);
        MAKE_CASE(ValueTypeCode::UI64, uint64_t);
        MAKE_CASE(ValueTypeCode::UI32, uint32_t);
        MAKE_CASE(ValueTypeCode::UI8, uint8_t);
        MAKE_CASE(ValueTypeCode::SI64, int64_t);
        MAKE_CASE(ValueTypeCode::SI32, int32_t);
        MAKE_CASE(ValueTypeCode::SI8, int8_t);
        MAKE_CASE(ValueTypeCode::STR, std::string);
    default:
        throw std::runtime_error("unsupported value type");
    }

#undef MAKE_CASE

    closeFile(file);
}

extern "C" void writeCsv__Frame(void const *arg, const FileMetaData &fmd, const char *filename, IOOptions &opts,
                                DaphneContext *ctx) {
    auto argFrm = reinterpret_cast<const Frame *>(arg);

    File *file = openFileForWrite(filename);
    std::vector<ValueTypeCode> vtcs;
    std::vector<std::string> labels;
    for (size_t i = 0; i < argFrm->getNumCols(); i++) {
        vtcs.push_back(argFrm->getSchema()[i]);
        labels.push_back(argFrm->getLabels()[i]);
    }
    FileMetaData metaData(argFrm->getNumRows(), argFrm->getNumCols(), false, vtcs, labels);
    MetaDataParser::writeMetaData(filename, metaData);
    writeCsv(argFrm, file);
    closeFile(file);
}

// ********************************************************************************
// Read DBDF (DAPHNE Binary Data Format)
// ********************************************************************************

extern "C" void readDBDF__DenseMatrix(void *&res, const FileMetaData &fmd, const char *filename, IOOptions &,
                                      DaphneContext *) {
    if (fmd.schema[0] == ValueTypeCode::STR)
        throw std::runtime_error("reading string-valued DAPHNE binary format files is not supported (yet)");

#define MAKE_CASE(vtc, VT)                                                                                             \
    case vtc: {                                                                                                        \
        auto resMat = reinterpret_cast<DenseMatrix<VT> *>(res);                                                        \
        readDaphne(resMat, filename);                                                                                  \
        res = resMat;                                                                                                  \
        break;                                                                                                         \
    }

    switch (fmd.schema[0]) {
        MAKE_CASE(ValueTypeCode::F64, double);
        MAKE_CASE(ValueTypeCode::F32, float);
        MAKE_CASE(ValueTypeCode::UI64, uint64_t);
        MAKE_CASE(ValueTypeCode::UI32, uint32_t);
        MAKE_CASE(ValueTypeCode::UI8, uint8_t);
        MAKE_CASE(ValueTypeCode::SI64, int64_t);
        MAKE_CASE(ValueTypeCode::SI32, int32_t);
        MAKE_CASE(ValueTypeCode::SI8, int8_t);
        // MAKE_CASE(ValueTypeCode::STR, std::string);
    default:
        throw std::runtime_error("unsupported value type");
    }

#undef MAKE_CASE
}

extern "C" void readDBDF__CSRMatrix(void *&res, const FileMetaData &fmd, const char *filename, IOOptions &,
                                    DaphneContext *) {
#define MAKE_CASE(vtc, VT)                                                                                             \
    case vtc: {                                                                                                        \
        auto resMat = reinterpret_cast<CSRMatrix<VT> *>(res);                                                          \
        readDaphne(resMat, filename);                                                                                  \
        res = resMat;                                                                                                  \
        break;                                                                                                         \
    }

    switch (fmd.schema[0]) {
        MAKE_CASE(ValueTypeCode::F64, double);
        MAKE_CASE(ValueTypeCode::F32, float);
        MAKE_CASE(ValueTypeCode::UI64, uint64_t);
        MAKE_CASE(ValueTypeCode::UI32, uint32_t);
        MAKE_CASE(ValueTypeCode::UI8, uint8_t);
        MAKE_CASE(ValueTypeCode::SI64, int64_t);
        MAKE_CASE(ValueTypeCode::SI32, int32_t);
        MAKE_CASE(ValueTypeCode::SI8, int8_t);
        // MAKE_CASE(ValueTypeCode::STR, std::string);
    default:
        throw std::runtime_error("unsupported value type");
    }

#undef MAKE_CASE
}

// ********************************************************************************
// Write DBDF (DAPHNE Binary Data Format)
// ********************************************************************************

extern "C" void writeDBDF__DenseMatrix(void const *arg, const FileMetaData &fmd, const char *filename, IOOptions &,
                                       DaphneContext *) {
    FileMetaData metaData(reinterpret_cast<const Structure *>(arg)->getNumRows(),
                          reinterpret_cast<const Structure *>(arg)->getNumCols(), true, fmd.schema[0]);
    MetaDataParser::writeMetaData(filename, metaData);

#define MAKE_CASE(vtc, VT)                                                                                             \
    case vtc:                                                                                                          \
        writeDaphne(reinterpret_cast<const DenseMatrix<VT> *>(arg), filename);                                         \
        break;

    switch (fmd.schema[0]) {
        MAKE_CASE(ValueTypeCode::F64, double);
        MAKE_CASE(ValueTypeCode::F32, float);
        MAKE_CASE(ValueTypeCode::UI64, uint64_t);
        MAKE_CASE(ValueTypeCode::UI32, uint32_t);
        MAKE_CASE(ValueTypeCode::UI8, uint8_t);
        MAKE_CASE(ValueTypeCode::SI64, int64_t);
        MAKE_CASE(ValueTypeCode::SI32, int32_t);
        MAKE_CASE(ValueTypeCode::SI8, int8_t);
        // MAKE_CASE(ValueTypeCode::STR, std::string);
    default:
        throw std::runtime_error("unsupported value type");
    }

#undef MAKE_CASE
}