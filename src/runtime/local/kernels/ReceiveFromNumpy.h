/*
 * Copyright 2022 The DAPHNE Consortium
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

#ifndef SRC_RUNTIME_LOCAL_KERNELS_RECEIVEFROMNUMPY_H
#define SRC_RUNTIME_LOCAL_KERNELS_RECEIVEFROMNUMPY_H

#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/DataObjectFactory.h>
#include <runtime/local/datastructures/DenseMatrix.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

// ****************************************************************************
// Struct for partial template specialization
// ****************************************************************************

template <class DTRes> struct ReceiveFromNumpy {
    static void apply(DTRes *&res, uint64_t address, int64_t rows, int64_t cols, int64_t width,
                      DCTX(ctx)) = delete;
};

// ****************************************************************************
// Convenience function
// ****************************************************************************

/**
 * @brief Creates a DAPHNE matrix from a numpy array in shared memory.
 *
 * @param address Address of the numpy array's data buffer (C-contiguous).
 * @param rows Number of rows.
 * @param cols Number of columns.
 * @param width For string matrices: number of characters per element of the numpy 'U' array
 * (fixed-width UTF-32). Ignored for numeric value types.
 */
template <class DTRes>
void receiveFromNumpy(DTRes *&res, uint64_t address, int64_t rows, int64_t cols, int64_t width, DCTX(ctx)) {
    ReceiveFromNumpy<DTRes>::apply(res, address, rows, cols, width, ctx);
}

// ****************************************************************************
// (Partial) template specializations for different data/value types
// ****************************************************************************

// ----------------------------------------------------------------------------
// DenseMatrix
// ----------------------------------------------------------------------------

// TODO Should we make this a central utility?
template <typename VT> struct NoOpDeleter {
    void operator()(VT *p) {
        // Don't delete p because the memory comes from numpy.
    }
};

// Numeric value types: zero copy, the matrix directly wraps numpy's buffer.
template <typename VT> struct ReceiveFromNumpy<DenseMatrix<VT>> {
    static void apply(DenseMatrix<VT> *&res, uint64_t address, int64_t rows, int64_t cols, int64_t width,
                      DCTX(ctx)) {
        res = DataObjectFactory::create<DenseMatrix<VT>>(rows, cols,
                                                         std::shared_ptr<VT[]>((VT *)(address), NoOpDeleter<VT>()));
    }
};

// Strings: numpy 'U' arrays are fixed-width UTF-32 (4 bytes per character, unused characters are 0).
// DAPHNE stores strings as UTF-8 std::string, so each element is converted and copied once.
template <> struct ReceiveFromNumpy<DenseMatrix<std::string>> {
    // Appends one Unicode code point to s, encoded as UTF-8 (1 to 4 bytes).
    static void appendUtf8(std::string &s, uint32_t cp) {
        if (cp < 0x80)
            s.push_back(static_cast<char>(cp));
        else if (cp < 0x800) {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    static void apply(DenseMatrix<std::string> *&res, uint64_t address, int64_t rows, int64_t cols, int64_t width,
                      DCTX(ctx)) {
        if (width < 0)
            throw std::runtime_error("receiveFromNumpy: the width of a string matrix must not be negative");

        res = DataObjectFactory::create<DenseMatrix<std::string>>(rows, cols, false);
        std::string *valuesRes = res->getValues();
        const uint32_t *in = reinterpret_cast<const uint32_t *>(address);
        const int64_t numCells = rows * cols;

        for (int64_t i = 0; i < numCells; i++) {
            // Element i starts at character i * width (numpy arrays are C-contiguous, row-major).
            const uint32_t *chars = in + i * width;

            // numpy pads shorter strings with 0; the string ends before the trailing zeros.
            int64_t len = width;
            while (len > 0 && chars[len - 1] == 0)
                len--;

            std::string &s = valuesRes[i];
            s.clear();
            s.reserve(len);
            for (int64_t k = 0; k < len; k++)
                appendUtf8(s, chars[k]);
        }
    }
};

#endif // SRC_RUNTIME_LOCAL_KERNELS_RECEIVEFROMNUMPY_H
