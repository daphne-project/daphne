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

#ifndef SRC_IR_DAPHNEIR_DAPHNEINFERBOUNDSTRAITS_TD
#define SRC_IR_DAPHNEIR_DAPHNEINFERBOUNDSTRAITS_TD

include "mlir/IR/OpBase.td"

// All of these traits address operations with exactly one result.
// Operations with multiple results should implement the bounds inference
// interface instead.

// The values of the result are a subset of the values of the first argument
// (e.g., transposing, reshaping, slicing, filtering), so the result
// inherits the value bounds of the first argument.
def BoundsFromArg : NativeOpTrait<"BoundsFromArg">;

// All values of the result are in [0, 1] (e.g., comparisons, logical ops).
def BoundsZeroOne : NativeOpTrait<"BoundsZeroOne">;

// All values of the result are in [-1, 1] (e.g., sign, tanh). This assumes that
// the argument does not contain NaN, for which these operations return NaN.
// Operations that return NaN for other inputs, too (e.g., sine and cosine for
// infinity), must not use this trait.
def BoundsMinusOneOne : NativeOpTrait<"BoundsMinusOneOne">;

#endif // SRC_IR_DAPHNEIR_DAPHNEINFERBOUNDSTRAITS_TD
