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

#include <compiler/utils/CompilerUtils.h>
#include <ir/daphneir/Daphne.h>

namespace mlir::daphne {
#include <ir/daphneir/DaphneInferBoundsOpInterface.cpp.inc>
}

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <vector>

using namespace mlir;
using namespace mlir::OpTrait;

// ****************************************************************************
// Utilities
// ****************************************************************************

using BoundsPair = std::pair<std::optional<double>, std::optional<double>>;

static BoundsPair unknownBounds() { return {std::nullopt, std::nullopt}; }

/**
 * @brief Returns the bounds stored in the type of the given value, or unknown
 * bounds if the value is not a matrix.
 */
static BoundsPair getBoundsOrUnknownFromType(Value v) {
    if (auto mt = llvm::dyn_cast<daphne::MatrixType>(v.getType()))
        return {mt.getLowerBound(), mt.getUpperBound()};
    return unknownBounds();
}

/**
 * @brief Returns the value of the given constant scalar as a double, if it is
 * a floating-point or integer constant that is exactly representable as a
 * double. Returns `std::nullopt` otherwise (non-constant, NaN, or an integer
 * whose magnitude exceeds 2^53, which could be rounded inwards).
 */
static std::optional<double> getConstantAsDouble(Value v) {
    constexpr double maxExactInt = 9007199254740992.0; // 2^53
    Type t = v.getType();
    if (t.isUnsignedInteger()) {
        auto c = CompilerUtils::isConstant<uint64_t>(v);
        if (c.first && static_cast<double>(c.second) <= maxExactInt)
            return static_cast<double>(c.second);
        return std::nullopt;
    }
    if (t.isSignedInteger(64) || t.isIndex()) {
        // Note: CompilerUtils reads integer constants via getLimitedValue(),
        // which yields the correct signed value only for 64-bit integers.
        // Signed integers of other widths and booleans are not supported yet.
        auto c = CompilerUtils::isConstant<int64_t>(v);
        if (c.first && std::abs(static_cast<double>(c.second)) <= maxExactInt)
            return static_cast<double>(c.second);
        return std::nullopt;
    }
    if (llvm::isa<IntegerType>(t))
        return std::nullopt;
    auto c = CompilerUtils::isConstant<double>(v);
    if (c.first && !std::isnan(c.second))
        return c.second;
    return std::nullopt;
}

// ****************************************************************************
// Inference interface implementations
// ****************************************************************************

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::RandMatrixOp::inferBounds() {
    // Try to get the generation bounds as constants (floating-point or integer).
    auto minC = getConstantAsDouble(getMin());
    auto maxC = getConstantAsDouble(getMax());
    if (minC && maxC) {
        auto sparsity = CompilerUtils::isConstant<double>(getSparsity());
        if (sparsity.first && sparsity.second == 1.0)
            return {{*minC, *maxC}};
        // Unless fully dense, generated matrices may also contain zeros.
        return {{std::min(*minC, 0.0), std::max(*maxC, 0.0)}};
    }
    return {unknownBounds()};
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::FillOp::inferBounds() {
    // A constant fill (floating-point or integer) has equal lower and upper bounds.
    if (auto fillC = getConstantAsDouble(getArg()))
        return {{*fillC, *fillC}};
    return {unknownBounds()};
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::OrderOp::inferBounds() {
    auto [known, returnIndices] = CompilerUtils::isConstant<bool>(getReturnIdxs());
    if (!known)
        return {{std::nullopt, std::nullopt}};
    auto mt = llvm::dyn_cast<daphne::MatrixType>(getArg().getType());
    if (!mt)
        return {{std::nullopt, std::nullopt}};
    if (returnIndices) {
        const auto numRows = mt.getNumRows();
        if (numRows == -1 || numRows == 0)
            // If numRows == 0, the result contains no values and, thus, lower/upper bounds are not defined.
            // If numRows is unknown (-1), we cannot tell (yet) if it will resolve to the ==0 or >0 case later.
            return {{std::nullopt, std::nullopt}};
        // If numRows > 0, the result contains values in [0, numRows - 1].
        return {{0.0, static_cast<double>(numRows - 1)}};
    }
    // Ordering values preserves the input bounds
    return {{mt.getLowerBound(), mt.getUpperBound()}};
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::EwLtOp::inferBounds() {
    // Comparisons produce 0/1. Known input bounds may tighten the result bounds.
    auto lhsMatrix = llvm::dyn_cast<daphne::MatrixType>(getLhs().getType());
    auto rhsMatrix = llvm::dyn_cast<daphne::MatrixType>(getRhs().getType());
    if (lhsMatrix && rhsMatrix) {
        auto lhsLower = lhsMatrix.getLowerBound();
        auto lhsUpper = lhsMatrix.getUpperBound();
        auto rhsLower = rhsMatrix.getLowerBound();
        auto rhsUpper = rhsMatrix.getUpperBound();

        if (lhsUpper && rhsLower && *lhsUpper < *rhsLower)
            return {{1.0, 1.0}};
        if (lhsLower && rhsUpper && *lhsLower >= *rhsUpper)
            return {{0.0, 0.0}};
        return {{0.0, 1.0}};
    }
    auto rhsC = CompilerUtils::isConstant<double>(getRhs());
    if (!lhsMatrix || !rhsC.first)
        return {{0.0, 1.0}};

    auto matrixMin = lhsMatrix.getLowerBound();
    auto matrixMax = lhsMatrix.getUpperBound();
    double scalarValue = rhsC.second;

    if (matrixMin.has_value() && matrixMax.has_value()) {
        if (scalarValue > matrixMax.value())
            return {{1.0, 1.0}}; // all true
        else if (scalarValue <= matrixMin.value())
            return {{0.0, 0.0}}; // all false (<= because x < min => always false)
        else
            return {{0.0, 1.0}}; // mixed
    }
    return {{0.0, 1.0}};
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::EwNeqOp::inferBounds() {
    // Comparisons produce 0/1. Known input bounds may tighten the result bounds.
    auto lhsMatrix = llvm::dyn_cast<daphne::MatrixType>(getLhs().getType());
    auto rhsC = CompilerUtils::isConstant<double>(getRhs());
    if (!lhsMatrix || !rhsC.first)
        return {{0.0, 1.0}};

    auto matrixMin = lhsMatrix.getLowerBound();
    auto matrixMax = lhsMatrix.getUpperBound();
    double scalarValue = rhsC.second;

    if (matrixMin.has_value() && matrixMax.has_value()) {
        if (scalarValue > matrixMax.value() || scalarValue < matrixMin.value())
            return {{1.0, 1.0}}; // always not equal
        // If both min and max equal the scalar, then all entries equal scalar
        if (matrixMin.value() == scalarValue && matrixMax.value() == scalarValue)
            return {{0.0, 0.0}}; // always equal -> not equal is false
        return {{0.0, 1.0}};     // otherwise could be mixed
    }
    return {{0.0, 1.0}};
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::SeqOp::inferBounds() {
    // Only integer sequences are supported for now: for floating-point
    // sequences, the last generated value may exceed `to` by a small rounding
    // error (see the seq-kernel), so `to` would not be a sound upper bound.
    if (!getFrom().getType().isSignedInteger(64))
        return {unknownBounds()};
    auto from = CompilerUtils::isConstant<int64_t>(getFrom());
    auto to = CompilerUtils::isConstant<int64_t>(getTo());
    auto inc = CompilerUtils::isConstant<int64_t>(getInc());
    if (!from.first || !to.first || !inc.first || inc.second == 0)
        return {unknownBounds()};
    // Avoid overflows and inexact conversions to double for huge values.
    constexpr int64_t maxExactInt = int64_t(1) << 53;
    if (std::abs(from.second) > maxExactInt || std::abs(to.second) > maxExactInt)
        return {unknownBounds()};
    if ((from.second < to.second && inc.second < 0) || (from.second > to.second && inc.second > 0))
        // The result is empty, bounds are not defined.
        return {unknownBounds()};
    // The last generated value is the last step from `from` that does not pass `to`.
    const int64_t last = from.second + ((to.second - from.second) / inc.second) * inc.second;
    const double lo = static_cast<double>(std::min(from.second, last));
    const double hi = static_cast<double>(std::max(from.second, last));
    return {{lo, hi}};
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::SampleOp::inferBounds() {
    // Values are drawn from [0, range - 1] for integer ranges and from
    // [0, range) for floating-point ranges (see the sample-kernel).
    auto range = getConstantAsDouble(getRange());
    if (!range || *range <= 0)
        return {unknownBounds()};
    if (llvm::isa<IntegerType>(getRange().getType()) || getRange().getType().isIndex())
        return {{0.0, *range - 1}};
    return {{0.0, *range}};
}

/**
 * @brief Bounds of the result of an index aggregation (idxmin/idxmax), whose
 * values are positions in [0, n - 1] along the aggregated dimension of size n.
 */
static BoundsPair idxAggBounds(ssize_t n) {
    if (n <= 0)
        // Unknown (-1) or empty (0) dimension.
        return unknownBounds();
    return {0.0, static_cast<double>(n - 1)};
}

static ssize_t numColsOrUnknown(Value v) {
    if (auto mt = llvm::dyn_cast<daphne::MatrixType>(v.getType()))
        return mt.getNumCols();
    return -1;
}

static ssize_t numRowsOrUnknown(Value v) {
    if (auto mt = llvm::dyn_cast<daphne::MatrixType>(v.getType()))
        return mt.getNumRows();
    return -1;
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::RowAggIdxMinOp::inferBounds() {
    return {idxAggBounds(numColsOrUnknown(getArg()))};
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::RowAggIdxMaxOp::inferBounds() {
    return {idxAggBounds(numColsOrUnknown(getArg()))};
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::ColAggIdxMinOp::inferBounds() {
    return {idxAggBounds(numRowsOrUnknown(getArg()))};
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::ColAggIdxMaxOp::inferBounds() {
    return {idxAggBounds(numRowsOrUnknown(getArg()))};
}

// ****************************************************************************
// Inference function
// ****************************************************************************

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::tryInferBounds(Operation *op) {
    if (auto inferBoundsOp = llvm::dyn_cast<daphne::InferBounds>(op))
        // If the operation implements the inference interface, we apply that.
        return inferBoundsOp.inferBounds();
    else if (op->getNumResults() == 1) {
        // If the operation does not implement the inference interface and has
        // exactly one result, we utilize its bounds inference traits.
        if (op->hasTrait<BoundsFromArg>())
            return {getBoundsOrUnknownFromType(op->getOperand(0))};
        if (op->hasTrait<BoundsZeroOne>())
            return {{0.0, 1.0}};
        if (op->hasTrait<BoundsMinusOneOne>())
            return {{-1.0, 1.0}};
        return {unknownBounds()};
    } else {
        // If the operation does not implement the inference interface
        // we return unknown bounds for each result.
        std::vector<std::pair<std::optional<double>, std::optional<double>>> bounds;
        for (size_t i = 0; i < op->getNumResults(); i++)
            bounds.push_back({std::nullopt, std::nullopt});
        return bounds;
    }
}
