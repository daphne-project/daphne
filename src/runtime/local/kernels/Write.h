/*
 * Copyright 2021 The DAPHNE Consortium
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

#ifndef SRC_RUNTIME_LOCAL_KERNELS_WRITE_H
#define SRC_RUNTIME_LOCAL_KERNELS_WRITE_H

#include <parser/metadata/MetaDataParser.h>
#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/CSRMatrix.h>
#include <runtime/local/datastructures/DenseMatrix.h>
#include <runtime/local/datastructures/Frame.h>
#include <runtime/local/datastructures/Matrix.h>
#include <runtime/local/io/FileIOCatalog.h>
#include <runtime/local/io/FileMetaData.h>

#if USE_HDFS
#include <runtime/local/io/HDFS/WriteHDFS.h>
#endif

#include <filesystem>
#include <string>

// ****************************************************************************
// Struct for partial template specialization
// ****************************************************************************

template <class DTArg> struct Write {
    static void apply(const DTArg *arg, const char *filename, const Frame *opts, DCTX(ctx)) = delete;
};

// ****************************************************************************
// Convenience function
// ****************************************************************************

template <class DTArg> void write(const DTArg *arg, const char *filename, const Frame *opts, DCTX(ctx)) {
    Write<DTArg>::apply(arg, filename, opts, ctx);
}

// ****************************************************************************
// (Partial) template specializations for different data/value types
// ****************************************************************************

// ----------------------------------------------------------------------------
// DenseMatrix
// ----------------------------------------------------------------------------

template <typename VT> struct Write<DenseMatrix<VT>> {
    static void apply(const DenseMatrix<VT> *arg, const char *filename, const Frame *opts, DCTX(ctx)) {
        try {
            std::string ext(std::filesystem::path(filename).extension());
            // TODO Support HDFS through a file IO extension and remove this special case.
#if USE_HDFS
            if (ext == ".hdfs") {
                HDFSMetaData hdfs = {true, filename};
                FileMetaData metaData(arg->getNumRows(), arg->getNumCols(), true, ValueTypeUtils::codeFor<VT>, -1,
                                      hdfs);
                // Get file extension before .hdfs (e.g. file.csv.hdfs)
                std::string nestedExt(
                    std::filesystem::path(std::string(filename).substr(0, std::string(filename).size() - ext.size()))
                        .extension());
                MetaDataParser::writeMetaData(filename, metaData);

                // call WriteHDFS
                writeHDFS(arg, filename, ctx);
            } else
#endif
            {
                // Create the file meta data.
                FileMetaData fmd(arg->getNumRows(), arg->getNumCols(), true, ValueTypeUtils::codeFor<VT>);

                // Key for looking up the writer.
                PhyDataType dt = PhyDataType::DENSEMATRIX;
                std::string engine = FileIOCatalog::extractEngine(opts);

                // Look up the writer.
                auto writer = ctx->config.fileioCatalog.getWriter(ext, dt, engine);

                // Call the writer with its default options overridden by the given options.
                IOOptions mergedOpts = FileIOCatalog::mergeOptions(ext, dt, engine, opts, ctx->config.fileioCatalog);
                writer(arg, fmd, filename, mergedOpts, ctx);

                // Write the file meta data.
                MetaDataParser::writeMetaData(filename, fmd);
            }
        } catch (const std::exception &e) {
            throw std::runtime_error("error while writing file `" + std::string(filename) + "`: " + e.what());
        }
    }
};

// ----------------------------------------------------------------------------
// Frame
// ----------------------------------------------------------------------------

template <> struct Write<Frame> {
    static void apply(const Frame *arg, const char *filename, const Frame *opts, DCTX(ctx)) {
        try {
            // Create the file meta data.
            std::vector<ValueTypeCode> vtcs;
            std::vector<std::string> labels;
            for (size_t i = 0; i < arg->getNumCols(); i++) {
                vtcs.push_back(arg->getSchema()[i]);
                labels.push_back(arg->getLabels()[i]);
            }
            FileMetaData fmd(arg->getNumRows(), arg->getNumCols(), false, vtcs, labels);

            // Key for looking up the writer.
            std::string ext(std::filesystem::path(filename).extension());
            PhyDataType dt = PhyDataType::FRAME;
            std::string engine = FileIOCatalog::extractEngine(opts);

            // Look up the writer.
            auto writer = ctx->config.fileioCatalog.getWriter(ext, dt, engine);

            // Call the writer with its default options overridden by the given options.
            IOOptions mergedOpts = FileIOCatalog::mergeOptions(ext, dt, engine, opts, ctx->config.fileioCatalog);
            writer(arg, fmd, filename, mergedOpts, ctx);

            // Write the file meta data.
            MetaDataParser::writeMetaData(filename, fmd);
        } catch (const std::exception &e) {
            throw std::runtime_error("error while writing file `" + std::string(filename) + "`: " + e.what());
        }
    }
};

// ----------------------------------------------------------------------------
// Matrix
// ----------------------------------------------------------------------------

template <typename VT> struct Write<Matrix<VT>> {
    static void apply(const Matrix<VT> *arg, const char *filename, const Frame *opts, DCTX(ctx)) {
        try {
            // Create the file meta data.
            FileMetaData fmd(arg->getNumRows(), arg->getNumCols(), true, ValueTypeUtils::codeFor<VT>);

            // Key for looking up the writer.
            std::string ext(std::filesystem::path(filename).extension());
            PhyDataType dt;
            if (dynamic_cast<DenseMatrix<VT> *>(arg))
                dt = PhyDataType::DENSEMATRIX;
            else if (dynamic_cast<CSRMatrix<VT> *>(arg))
                dt = PhyDataType::CSRMATRIX;
            else
                throw std::runtime_error("unexpected physical data type");
            std::string engine = FileIOCatalog::extractEngine(opts);

            // Look up the writer.
            auto writer = ctx->config.fileioCatalog.getWriter(ext, dt, engine);

            // Call the writer with its default options overridden by the given options.
            IOOptions mergedOpts = FileIOCatalog::mergeOptions(ext, dt, engine, opts, ctx->config.fileioCatalog);
            writer(arg, fmd, filename, mergedOpts, ctx);

            // Write the file meta data.
            MetaDataParser::writeMetaData(filename, fmd);
        } catch (const std::exception &e) {
            throw std::runtime_error("error while writing file `" + std::string(filename) + "`: " + e.what());
        }
    }
};

#endif // SRC_RUNTIME_LOCAL_KERNELS_WRITE_H
