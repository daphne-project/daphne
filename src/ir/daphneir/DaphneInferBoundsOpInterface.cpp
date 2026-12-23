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

// ****************************************************************************
// Inference interface implementations
// ****************************************************************************

// TODO: Support integer constants once the bounds representation is settled.
std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::RandMatrixOp::inferBounds() {
    // Try to get the generation bounds as floating-point constants.
    auto minC = CompilerUtils::isConstant<double>(getMin());
    auto maxC = CompilerUtils::isConstant<double>(getMax());
    if (minC.first && maxC.first && !std::isnan(minC.second) && !std::isnan(maxC.second)) {
        auto sparsity = CompilerUtils::isConstant<double>(getSparsity());
        if (sparsity.first && sparsity.second == 1.0)
            return {{minC.second, maxC.second}};
        // Unless fully dense, generated matrices may also contain zeros.
        return {{std::min(minC.second, 0.0), std::max(maxC.second, 0.0)}};
    }
    return {{std::nullopt, std::nullopt}};
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::FillOp::inferBounds() {
    // A constant floating-point fill has equal lower and upper bounds.
    auto fillC = CompilerUtils::isConstant<double>(getArg());
    if (fillC.first && !std::isnan(fillC.second))
        return {{fillC.second, fillC.second}};
    return {{std::nullopt, std::nullopt}};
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
    // All three arguments must be si64, since they are extracted as int64_t.
    if (!getFrom().getType().isSignedInteger(64) || !getTo().getType().isSignedInteger(64) ||
        !getInc().getType().isSignedInteger(64))
        return {unknownBounds()};
    auto from = CompilerUtils::isConstant<int64_t>(getFrom());
    auto to = CompilerUtils::isConstant<int64_t>(getTo());
    auto inc = CompilerUtils::isConstant<int64_t>(getInc());
    if (!from.first || !to.first || !inc.first || inc.second == 0)
        return {unknownBounds()};
    // TODO: Integers with a magnitude greater than 2^53 may not be exactly
    // representable as a double, and the calculation of the last value may
    // overflow for huge ranges. Address this once bounds are represented in a
    // type that is consistent with the value type of the matrix.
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
    // TODO: Support integer constants once the bounds representation is settled
    // (the values are in [0, range - 1] for integer ranges).
    // For floating-point ranges, values are drawn from [0, range) (see the
    // sample-kernel).
    auto range = CompilerUtils::isConstant<double>(getRange());
    if (range.first && !std::isnan(range.second) && range.second > 0)
        return {{0.0, range.second}};
    return {unknownBounds()};
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::RowAggIdxMinOp::inferBounds() {
    auto mt = llvm::dyn_cast<daphne::MatrixType>(getArg().getType());
    // If numCols is unknown (-1) or zero, there may be no valid position.
    if (!mt || mt.getNumCols() <= 0)
        return {unknownBounds()};
    // The result contains column positions in [0, numCols - 1].
    return {{0.0, static_cast<double>(mt.getNumCols() - 1)}};
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::RowAggIdxMaxOp::inferBounds() {
    auto mt = llvm::dyn_cast<daphne::MatrixType>(getArg().getType());
    // If numCols is unknown (-1) or zero, there may be no valid position.
    if (!mt || mt.getNumCols() <= 0)
        return {unknownBounds()};
    // The result contains column positions in [0, numCols - 1].
    return {{0.0, static_cast<double>(mt.getNumCols() - 1)}};
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::ColAggIdxMinOp::inferBounds() {
    auto mt = llvm::dyn_cast<daphne::MatrixType>(getArg().getType());
    // If numRows is unknown (-1) or zero, there may be no valid position.
    if (!mt || mt.getNumRows() <= 0)
        return {unknownBounds()};
    // The result contains row positions in [0, numRows - 1].
    return {{0.0, static_cast<double>(mt.getNumRows() - 1)}};
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::ColAggIdxMaxOp::inferBounds() {
    auto mt = llvm::dyn_cast<daphne::MatrixType>(getArg().getType());
    // If numRows is unknown (-1) or zero, there may be no valid position.
    if (!mt || mt.getNumRows() <= 0)
        return {unknownBounds()};
    // The result contains row positions in [0, numRows - 1].
    return {{0.0, static_cast<double>(mt.getNumRows() - 1)}};
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::RowAggMinOp::inferBounds() {
    auto mt = llvm::dyn_cast<daphne::MatrixType>(getArg().getType());
    // If numCols is unknown (-1) or zero, a row may contain no values, and the
    // result may lie outside the input bounds (e.g., infinity).
    if (!mt || mt.getNumCols() <= 0)
        return {unknownBounds()};
    // Each result value is one of the input values.
    return {{mt.getLowerBound(), mt.getUpperBound()}};
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::RowAggMaxOp::inferBounds() {
    auto mt = llvm::dyn_cast<daphne::MatrixType>(getArg().getType());
    // If numCols is unknown (-1) or zero, a row may contain no values, and the
    // result may lie outside the input bounds (e.g., infinity).
    if (!mt || mt.getNumCols() <= 0)
        return {unknownBounds()};
    // Each result value is one of the input values.
    return {{mt.getLowerBound(), mt.getUpperBound()}};
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::ColAggMinOp::inferBounds() {
    auto mt = llvm::dyn_cast<daphne::MatrixType>(getArg().getType());
    // If numRows is unknown (-1) or zero, a column may contain no values, and the
    // result may lie outside the input bounds (e.g., infinity).
    if (!mt || mt.getNumRows() <= 0)
        return {unknownBounds()};
    // Each result value is one of the input values.
    return {{mt.getLowerBound(), mt.getUpperBound()}};
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::ColAggMaxOp::inferBounds() {
    auto mt = llvm::dyn_cast<daphne::MatrixType>(getArg().getType());
    // If numRows is unknown (-1) or zero, a column may contain no values, and the
    // result may lie outside the input bounds (e.g., infinity).
    if (!mt || mt.getNumRows() <= 0)
        return {unknownBounds()};
    // Each result value is one of the input values.
    return {{mt.getLowerBound(), mt.getUpperBound()}};
}

/**
 * @brief Bounds of the result of sine/cosine.
 *
 * The result is in [-1, 1] for finite inputs, but NaN for infinite inputs.
 * Thus, the bounds are known only if the input bounds are known to be finite.
 */
static BoundsPair sinCosBounds(Value arg) {
    auto [lower, upper] = getBoundsOrUnknownFromType(arg);
    if (lower && upper && std::isfinite(*lower) && std::isfinite(*upper))
        return {-1.0, 1.0};
    return unknownBounds();
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::EwSinOp::inferBounds() {
    return {sinCosBounds(getArg())};
}

std::vector<std::pair<std::optional<double>, std::optional<double>>> daphne::EwCosOp::inferBounds() {
    return {sinCosBounds(getArg())};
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
