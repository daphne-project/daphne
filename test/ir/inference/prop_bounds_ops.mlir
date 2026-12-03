// RUN: daphne-opt %s --inference --verify-each | FileCheck %s

// ****************************************************************************
// (a) Ops propagating the bounds of their first argument (BoundsFromArg)
// ****************************************************************************

// Rearranging or selecting values keeps the bounds of the input; unknown input bounds stay unknown.
func.func @propagate_bounds(%arg0: !daphne.Matrix<2x3xf64:lowerBound[-2.0]:upperBound[4.0]>, %arg1: !daphne.Matrix<2x3xf64>, %arg2: !daphne.Matrix<1x1xsi64>) {
  %0 = "daphne.constant"() <{value = 3 : index}> : () -> index
  %1 = "daphne.constant"() <{value = 2 : index}> : () -> index
  %2 = "daphne.constant"() <{value = 0 : si64}> : () -> si64
  %3 = "daphne.constant"() <{value = 1 : si64}> : () -> si64
  %4 = "daphne.transpose"(%arg0) : (!daphne.Matrix<2x3xf64:lowerBound[-2.0]:upperBound[4.0]>) -> !daphne.Matrix<?x?xf64>
  %5 = "daphne.transpose"(%arg1) : (!daphne.Matrix<2x3xf64>) -> !daphne.Matrix<?x?xf64>
  %6 = "daphne.reshape"(%arg0, %0, %1) : (!daphne.Matrix<2x3xf64:lowerBound[-2.0]:upperBound[4.0]>, index, index) -> !daphne.Matrix<?x?xf64>
  %7 = "daphne.reverse"(%arg0) : (!daphne.Matrix<2x3xf64:lowerBound[-2.0]:upperBound[4.0]>) -> !daphne.Matrix<?x?xf64>
  %8 = "daphne.sliceRow"(%arg0, %2, %3) : (!daphne.Matrix<2x3xf64:lowerBound[-2.0]:upperBound[4.0]>, si64, si64) -> !daphne.Matrix<?x?xf64>
  %9 = "daphne.sliceCol"(%arg0, %2, %3) : (!daphne.Matrix<2x3xf64:lowerBound[-2.0]:upperBound[4.0]>, si64, si64) -> !daphne.Matrix<?x?xf64>
  %10 = "daphne.extractRow"(%arg0, %arg2) : (!daphne.Matrix<2x3xf64:lowerBound[-2.0]:upperBound[4.0]>, !daphne.Matrix<1x1xsi64>) -> !daphne.Matrix<?x?xf64>
  %11 = "daphne.minRow"(%arg0) : (!daphne.Matrix<2x3xf64:lowerBound[-2.0]:upperBound[4.0]>) -> !daphne.Matrix<?x?xf64>
  %12 = "daphne.maxCol"(%arg0) : (!daphne.Matrix<2x3xf64:lowerBound[-2.0]:upperBound[4.0]>) -> !daphne.Matrix<?x?xf64>
  %13 = "daphne.minCum"(%arg0) : (!daphne.Matrix<2x3xf64:lowerBound[-2.0]:upperBound[4.0]>) -> !daphne.Matrix<?x?xf64>
  %14 = "daphne.maxRow"(%arg1) : (!daphne.Matrix<2x3xf64>) -> !daphne.Matrix<?x?xf64>
  return
}
// CHECK-LABEL: func.func @propagate_bounds(
// CHECK: %4 = "daphne.transpose"(%arg0) {{.*}} -> !daphne.Matrix<3x2xf64{{[^>]*}}:lowerBound[-2.000000e+00]{{[^>]*}}:upperBound[4.000000e+00]{{[^>]*}}>
// CHECK: %5 = "daphne.transpose"(%arg1) {{.*}} -> !daphne.Matrix<3x2xf64>{{$}}
// CHECK: %6 = "daphne.reshape"(%arg0, %0, %1) {{.*}} -> !daphne.Matrix<3x2xf64{{[^>]*}}:lowerBound[-2.000000e+00]{{[^>]*}}:upperBound[4.000000e+00]{{[^>]*}}>
// CHECK: %7 = "daphne.reverse"(%arg0) {{.*}} -> !daphne.Matrix<2x3xf64{{[^>]*}}:lowerBound[-2.000000e+00]{{[^>]*}}:upperBound[4.000000e+00]{{[^>]*}}>
// CHECK: %8 = "daphne.sliceRow"(%arg0, %2, %3) {{.*}} -> !daphne.Matrix<{{[^>]*}}:lowerBound[-2.000000e+00]{{[^>]*}}:upperBound[4.000000e+00]{{[^>]*}}>
// CHECK: %9 = "daphne.sliceCol"(%arg0, %2, %3) {{.*}} -> !daphne.Matrix<{{[^>]*}}:lowerBound[-2.000000e+00]{{[^>]*}}:upperBound[4.000000e+00]{{[^>]*}}>
// CHECK: %10 = "daphne.extractRow"(%arg0, %arg2) {{.*}} -> !daphne.Matrix<{{[^>]*}}:lowerBound[-2.000000e+00]{{[^>]*}}:upperBound[4.000000e+00]{{[^>]*}}>
// CHECK: %11 = "daphne.minRow"(%arg0) {{.*}} -> !daphne.Matrix<2x1xf64{{[^>]*}}:lowerBound[-2.000000e+00]{{[^>]*}}:upperBound[4.000000e+00]{{[^>]*}}>
// CHECK: %12 = "daphne.maxCol"(%arg0) {{.*}} -> !daphne.Matrix<1x3xf64{{[^>]*}}:lowerBound[-2.000000e+00]{{[^>]*}}:upperBound[4.000000e+00]{{[^>]*}}>
// CHECK: %13 = "daphne.minCum"(%arg0) {{.*}} -> !daphne.Matrix<2x3xf64{{[^>]*}}:lowerBound[-2.000000e+00]{{[^>]*}}:upperBound[4.000000e+00]{{[^>]*}}>
// CHECK: %14 = "daphne.maxRow"(%arg1) {{.*}} -> !daphne.Matrix<2x1xf64>{{$}}

// ****************************************************************************
// (b) Ops whose result bounds are fixed (BoundsZeroOne, BoundsMinusOneOne)
// ****************************************************************************

// Comparisons, isnan and logical ops yield values in [0, 1]; sign and trigonometric ops in [-1, 1].
func.func @fixed_bounds(%arg0: !daphne.Matrix<2x3xf64>, %arg1: !daphne.Matrix<2x3xsi64>, %arg2: !daphne.Matrix<3x1xf64>, %arg3: !daphne.Matrix<1x3xf64>) {
  %0 = "daphne.constant"() <{value = 4.0 : f64}> : () -> f64
  %1 = "daphne.ewEq"(%arg0, %0) : (!daphne.Matrix<2x3xf64>, f64) -> !daphne.Matrix<?x?xf64>
  %2 = "daphne.ewGe"(%arg0, %0) : (!daphne.Matrix<2x3xf64>, f64) -> !daphne.Matrix<?x?xf64>
  %3 = "daphne.ewIsnan"(%arg0) : (!daphne.Matrix<2x3xf64>) -> !daphne.Matrix<?x?xf64>
  %4 = "daphne.ewAnd"(%arg1, %arg1) : (!daphne.Matrix<2x3xsi64>, !daphne.Matrix<2x3xsi64>) -> !daphne.Matrix<?x?xsi64>
  %5 = "daphne.outerLt"(%arg2, %arg3) : (!daphne.Matrix<3x1xf64>, !daphne.Matrix<1x3xf64>) -> !daphne.Matrix<?x?xf64>
  %6 = "daphne.ewSign"(%arg0) : (!daphne.Matrix<2x3xf64>) -> !daphne.Matrix<?x?xf64>
  %7 = "daphne.ewSin"(%arg0) : (!daphne.Matrix<2x3xf64>) -> !daphne.Matrix<?x?xf64>
  return
}
// CHECK-LABEL: func.func @fixed_bounds(
// CHECK: %1 = "daphne.ewEq"(%arg0, %0) {{.*}} -> !daphne.Matrix<2x3xf64{{[^>]*}}:lowerBound[0.000000e+00]{{[^>]*}}:upperBound[1.000000e+00]{{[^>]*}}>
// CHECK: %2 = "daphne.ewGe"(%arg0, %0) {{.*}} -> !daphne.Matrix<2x3xf64{{[^>]*}}:lowerBound[0.000000e+00]{{[^>]*}}:upperBound[1.000000e+00]{{[^>]*}}>
// CHECK: %3 = "daphne.ewIsnan"(%arg0) {{.*}} -> !daphne.Matrix<2x3xf64{{[^>]*}}:lowerBound[0.000000e+00]{{[^>]*}}:upperBound[1.000000e+00]{{[^>]*}}>
// CHECK: %4 = "daphne.ewAnd"(%arg1, %arg1) {{.*}} -> !daphne.Matrix<2x3xsi64{{[^>]*}}:lowerBound[0.000000e+00]{{[^>]*}}:upperBound[1.000000e+00]{{[^>]*}}>
// CHECK: %5 = "daphne.outerLt"(%arg2, %arg3) {{.*}} -> !daphne.Matrix<3x3xf64{{[^>]*}}:lowerBound[0.000000e+00]{{[^>]*}}:upperBound[1.000000e+00]{{[^>]*}}>
// CHECK: %6 = "daphne.ewSign"(%arg0) {{.*}} -> !daphne.Matrix<2x3xf64{{[^>]*}}:lowerBound[-1.000000e+00]{{[^>]*}}:upperBound[1.000000e+00]{{[^>]*}}>
// CHECK: %7 = "daphne.ewSin"(%arg0) {{.*}} -> !daphne.Matrix<2x3xf64{{[^>]*}}:lowerBound[-1.000000e+00]{{[^>]*}}:upperBound[1.000000e+00]{{[^>]*}}>

// ****************************************************************************
// (b) Data generation from constant scalar arguments
// ****************************************************************************

// Integer constants are supported for fill and rand.
func.func @integer_generation() {
  %0 = "daphne.constant"() <{value = 2 : index}> : () -> index
  %1 = "daphne.constant"() <{value = 5 : si64}> : () -> si64
  %2 = "daphne.constant"() <{value = -3 : si64}> : () -> si64
  %3 = "daphne.constant"() <{value = 1.0 : f64}> : () -> f64
  %4 = "daphne.constant"() <{value = 42 : si64}> : () -> si64
  %5 = "daphne.fill"(%1, %0, %0) : (si64, index, index) -> !daphne.Matrix<?x?xsi64>
  %6 = "daphne.randMatrix"(%0, %0, %2, %1, %3, %4) : (index, index, si64, si64, f64, si64) -> !daphne.Matrix<?x?xsi64>
  return
}
// CHECK-LABEL: func.func @integer_generation(
// CHECK: %5 = "daphne.fill"(%1, %0, %0) {{.*}} -> !daphne.Matrix<2x2xsi64{{[^>]*}}:lowerBound[5.000000e+00]{{[^>]*}}:upperBound[5.000000e+00]{{[^>]*}}>
// CHECK: %6 = "daphne.randMatrix"(%0, %0, %2, %1, %3, %4) {{.*}} -> !daphne.Matrix<2x2xsi64{{[^>]*}}:lowerBound[-3.000000e+00]{{[^>]*}}:upperBound[5.000000e+00]{{[^>]*}}>

// Integer sequences: the upper bound is the last generated value, not necessarily `to`.
// Descending sequences are supported, empty and floating-point sequences stay unknown.
func.func @seq_bounds() {
  %0 = "daphne.constant"() <{value = 1 : si64}> : () -> si64
  %1 = "daphne.constant"() <{value = 10 : si64}> : () -> si64
  %2 = "daphne.constant"() <{value = 3 : si64}> : () -> si64
  %3 = "daphne.constant"() <{value = 9 : si64}> : () -> si64
  %4 = "daphne.constant"() <{value = -4 : si64}> : () -> si64
  %5 = "daphne.constant"() <{value = 1.0 : f64}> : () -> f64
  %6 = "daphne.constant"() <{value = 2.0 : f64}> : () -> f64
  %7 = "daphne.constant"() <{value = 0.5 : f64}> : () -> f64
  %8 = "daphne.seq"(%0, %1, %2) : (si64, si64, si64) -> !daphne.Matrix<?x?xsi64>
  %9 = "daphne.seq"(%0, %3, %2) : (si64, si64, si64) -> !daphne.Matrix<?x?xsi64>
  %10 = "daphne.seq"(%1, %0, %4) : (si64, si64, si64) -> !daphne.Matrix<?x?xsi64>
  %11 = "daphne.seq"(%0, %1, %4) : (si64, si64, si64) -> !daphne.Matrix<?x?xsi64>
  %12 = "daphne.seq"(%5, %6, %7) : (f64, f64, f64) -> !daphne.Matrix<?x?xf64>
  return
}
// CHECK-LABEL: func.func @seq_bounds(
// CHECK: %8 = "daphne.seq"(%0, %1, %2) {{.*}} -> !daphne.Matrix<{{[^>]*}}:lowerBound[1.000000e+00]{{[^>]*}}:upperBound[1.000000e+01]{{[^>]*}}>
// CHECK: %9 = "daphne.seq"(%0, %3, %2) {{.*}} -> !daphne.Matrix<{{[^>]*}}:lowerBound[1.000000e+00]{{[^>]*}}:upperBound[7.000000e+00]{{[^>]*}}>
// CHECK: %10 = "daphne.seq"(%1, %0, %4) {{.*}} -> !daphne.Matrix<{{[^>]*}}:lowerBound[2.000000e+00]{{[^>]*}}:upperBound[1.000000e+01]{{[^>]*}}>
// CHECK-NOT: Bound
// CHECK: return

// Sampling: [0, range - 1] for integer ranges, [0, range] for floating-point ranges.
func.func @sample_bounds() {
  %0 = "daphne.constant"() <{value = 3 : index}> : () -> index
  %1 = "daphne.constant"() <{value = 5 : si64}> : () -> si64
  %2 = "daphne.constant"() <{value = 2.5 : f64}> : () -> f64
  %3 = "daphne.constant"() <{value = true}> : () -> i1
  %4 = "daphne.constant"() <{value = 42 : si64}> : () -> si64
  %5 = "daphne.sample"(%1, %0, %3, %4) : (si64, index, i1, si64) -> !daphne.Matrix<?x?xsi64>
  %6 = "daphne.sample"(%2, %0, %3, %4) : (f64, index, i1, si64) -> !daphne.Matrix<?x?xf64>
  return
}
// CHECK-LABEL: func.func @sample_bounds(
// CHECK: %5 = "daphne.sample"(%1, %0, %3, %4) {{.*}} -> !daphne.Matrix<3x1xsi64{{[^>]*}}:lowerBound[0.000000e+00]{{[^>]*}}:upperBound[4.000000e+00]{{[^>]*}}>
// CHECK: %6 = "daphne.sample"(%2, %0, %3, %4) {{.*}} -> !daphne.Matrix<3x1xf64{{[^>]*}}:lowerBound[0.000000e+00]{{[^>]*}}:upperBound[2.500000e+00]{{[^>]*}}>

// Index aggregations yield positions along the aggregated dimension.
func.func @idx_agg_bounds(%arg0: !daphne.Matrix<2x3xf64>, %arg1: !daphne.Matrix<?x?xf64>) {
  %0 = "daphne.idxminRow"(%arg0) : (!daphne.Matrix<2x3xf64>) -> !daphne.Matrix<?x?xindex>
  %1 = "daphne.idxmaxCol"(%arg0) : (!daphne.Matrix<2x3xf64>) -> !daphne.Matrix<?x?xindex>
  %2 = "daphne.idxminRow"(%arg1) : (!daphne.Matrix<?x?xf64>) -> !daphne.Matrix<?x?xindex>
  return
}
// CHECK-LABEL: func.func @idx_agg_bounds(
// CHECK: %0 = "daphne.idxminRow"(%arg0) {{.*}} -> !daphne.Matrix<2x1xindex{{[^>]*}}:lowerBound[0.000000e+00]{{[^>]*}}:upperBound[2.000000e+00]{{[^>]*}}>
// CHECK: %1 = "daphne.idxmaxCol"(%arg0) {{.*}} -> !daphne.Matrix<1x3xindex{{[^>]*}}:lowerBound[0.000000e+00]{{[^>]*}}:upperBound[1.000000e+00]{{[^>]*}}>
// CHECK: %2 = "daphne.idxminRow"(%arg1) {{.*}} -> !daphne.Matrix<?x1xindex>{{$}}
