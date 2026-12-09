// RUN: torch-mlir-opt <%s -convert-torch-to-linalg -split-input-file | FileCheck %s

// User attributes (`mlir.user.*`) describe the result of the torch op they
// are attached to. The lowering puts them onto the linalg op that produces
// that result and onto no other op.

// CHECK-LABEL: func.func @conv2d_bias
// CHECK-NOT:     mlir.user.
// CHECK:         linalg.conv_2d_nchw_fchw {{.*}}mlir.user.range_hi = 6.000000e+00 : f64, mlir.user.range_lo = -6.000000e+00 : f64
// CHECK-NOT:     mlir.user.
func.func @conv2d_bias(%arg0: !torch.vtensor<[1,3,8,8],f32>, %arg1: !torch.vtensor<[4,3,3,3],f32>, %arg2: !torch.vtensor<[4],f32>) -> !torch.vtensor<[1,4,6,6],f32> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %false = torch.constant.bool false
  %stride = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %0 = torch.aten.convolution %arg0, %arg1, %arg2, %stride, %padding, %stride, %false, %padding, %int1 {mlir.user.range_lo = -6.0 : f64, mlir.user.range_hi = 6.0 : f64} : !torch.vtensor<[1,3,8,8],f32>, !torch.vtensor<[4,3,3,3],f32>, !torch.vtensor<[4],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.list<int>, !torch.int -> !torch.vtensor<[1,4,6,6],f32>
  return %0 : !torch.vtensor<[1,4,6,6],f32>
}

// -----

// The grouped convolution is followed by a tensor.collapse_shape, which only
// changes the shape: the attributes stay on the convolution.

// CHECK-LABEL: func.func @conv2d_grouped
// CHECK-NOT:     mlir.user.
// CHECK:         linalg.conv_2d_ngchw_gfchw {{.*}}mlir.user.range_hi = 6.000000e+00 : f64
// CHECK-NOT:     mlir.user.
func.func @conv2d_grouped(%arg0: !torch.vtensor<[1,4,8,8],f32>, %arg1: !torch.vtensor<[4,2,3,3],f32>, %arg2: !torch.vtensor<[4],f32>) -> !torch.vtensor<[1,4,6,6],f32> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %stride = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %0 = torch.aten.convolution %arg0, %arg1, %arg2, %stride, %padding, %stride, %false, %padding, %int2 {mlir.user.range_hi = 6.0 : f64} : !torch.vtensor<[1,4,8,8],f32>, !torch.vtensor<[4,2,3,3],f32>, !torch.vtensor<[4],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.list<int>, !torch.int -> !torch.vtensor<[1,4,6,6],f32>
  return %0 : !torch.vtensor<[1,4,6,6],f32>
}

// -----

// CHECK-LABEL: func.func @mm
// CHECK-NOT:     mlir.user.
// CHECK:         linalg.matmul {{.*}}mlir.user.range_hi = 6.000000e+00 : f64
// CHECK-NOT:     mlir.user.
func.func @mm(%arg0: !torch.vtensor<[8,16],f32>, %arg1: !torch.vtensor<[16,8],f32>) -> !torch.vtensor<[8,8],f32> {
  %0 = torch.aten.mm %arg0, %arg1 {mlir.user.range_hi = 6.0 : f64} : !torch.vtensor<[8,16],f32>, !torch.vtensor<[16,8],f32> -> !torch.vtensor<[8,8],f32>
  return %0 : !torch.vtensor<[8,8],f32>
}

// -----

// CHECK-LABEL: func.func @matmul_2d
// CHECK-NOT:     mlir.user.
// CHECK:         linalg.matmul {{.*}}mlir.user.range_hi = 6.000000e+00 : f64
// CHECK-NOT:     mlir.user.
func.func @matmul_2d(%arg0: !torch.vtensor<[8,16],f32>, %arg1: !torch.vtensor<[16,8],f32>) -> !torch.vtensor<[8,8],f32> {
  %0 = torch.aten.matmul %arg0, %arg1 {mlir.user.range_hi = 6.0 : f64} : !torch.vtensor<[8,16],f32>, !torch.vtensor<[16,8],f32> -> !torch.vtensor<[8,8],f32>
  return %0 : !torch.vtensor<[8,8],f32>
}

// -----

// The f16 matmul accumulates in f32. The generic that converts back to f16
// produces the result, so it carries the attributes.

// CHECK-LABEL: func.func @matmul_2d_f16
// CHECK-NOT:     mlir.user.
// CHECK:         linalg.matmul
// CHECK-NOT:     mlir.user.
// CHECK:         linalg.generic {{.*}}attrs = {mlir.user.range_hi = 6.000000e+00 : f64}
// CHECK-NOT:     mlir.user.
func.func @matmul_2d_f16(%arg0: !torch.vtensor<[8,16],f16>, %arg1: !torch.vtensor<[16,8],f16>) -> !torch.vtensor<[8,8],f16> {
  %0 = torch.aten.matmul %arg0, %arg1 {mlir.user.range_hi = 6.0 : f64} : !torch.vtensor<[8,16],f16>, !torch.vtensor<[16,8],f16> -> !torch.vtensor<[8,8],f16>
  return %0 : !torch.vtensor<[8,8],f16>
}

// -----

// The batch dimensions are collapsed for linalg.batch_matmul and expanded
// again afterwards.

// CHECK-LABEL: func.func @matmul_4d
// CHECK-NOT:     mlir.user.
// CHECK:         linalg.batch_matmul {{.*}}mlir.user.range_hi = 6.000000e+00 : f64
// CHECK-NOT:     mlir.user.
func.func @matmul_4d(%arg0: !torch.vtensor<[1,2,32,400],f32>, %arg1: !torch.vtensor<[1,2,400,32],f32>) -> !torch.vtensor<[1,2,400,400],f32> {
  %0 = torch.aten.matmul %arg1, %arg0 {mlir.user.range_hi = 6.0 : f64} : !torch.vtensor<[1,2,400,32],f32>, !torch.vtensor<[1,2,32,400],f32> -> !torch.vtensor<[1,2,400,400],f32>
  return %0 : !torch.vtensor<[1,2,400,400],f32>
}

// -----

// CHECK-LABEL: func.func @bmm
// CHECK-NOT:     mlir.user.
// CHECK:         linalg.batch_matmul {{.*}}mlir.user.range_hi = 6.000000e+00 : f64
// CHECK-NOT:     mlir.user.
func.func @bmm(%arg0: !torch.vtensor<[2,8,16],f32>, %arg1: !torch.vtensor<[2,16,8],f32>) -> !torch.vtensor<[2,8,8],f32> {
  %0 = torch.aten.bmm %arg0, %arg1 {mlir.user.range_hi = 6.0 : f64} : !torch.vtensor<[2,8,16],f32>, !torch.vtensor<[2,16,8],f32> -> !torch.vtensor<[2,8,8],f32>
  return %0 : !torch.vtensor<[2,8,8],f32>
}

// -----

// CHECK-LABEL: func.func @max_pool2d
// CHECK-NOT:     mlir.user.
// CHECK:         linalg.pooling_nchw_max {{.*}}mlir.user.range_hi = 6.000000e+00 : f64
// CHECK-NOT:     mlir.user.
func.func @max_pool2d(%arg0: !torch.vtensor<[1,3,8,8],f32>) -> !torch.vtensor<[1,3,4,4],f32> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %kernel = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %dilation = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %0 = torch.aten.max_pool2d %arg0, %kernel, %kernel, %padding, %dilation, %false {mlir.user.range_hi = 6.0 : f64} : !torch.vtensor<[1,3,8,8],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,4,4],f32>
  return %0 : !torch.vtensor<[1,3,4,4],f32>
}

// -----

// With indices, the attributes describe the pooled values (the first result)
// and go onto the pooling op, not onto the generic that computes the indices.

// CHECK-LABEL: func.func @max_pool2d_with_indices
// CHECK-NOT:     mlir.user.
// CHECK:         linalg.pooling_nchw_max {{.*}}mlir.user.range_hi = 6.000000e+00 : f64
// CHECK-NOT:     mlir.user.
func.func @max_pool2d_with_indices(%arg0: !torch.vtensor<[1,3,8,8],f32>) -> (!torch.vtensor<[1,3,4,4],f32>, !torch.vtensor<[1,3,4,4],si64>) {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %kernel = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %dilation = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %0, %1 = torch.aten.max_pool2d_with_indices %arg0, %kernel, %kernel, %padding, %dilation, %false {mlir.user.range_hi = 6.0 : f64} : !torch.vtensor<[1,3,8,8],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,4,4],f32>, !torch.vtensor<[1,3,4,4],si64>
  return %0, %1 : !torch.vtensor<[1,3,4,4],f32>, !torch.vtensor<[1,3,4,4],si64>
}

// -----

// Average pooling is a sum pooling followed by a generic that divides by the
// window size. The generic produces the result.

// CHECK-LABEL: func.func @avg_pool2d
// CHECK-NOT:     mlir.user.
// CHECK:         linalg.pooling_nchw_sum
// CHECK-NOT:     mlir.user.
// CHECK:         linalg.generic {{.*}}attrs = {mlir.user.range_hi = 6.000000e+00 : f64}
// CHECK-NOT:     mlir.user.
func.func @avg_pool2d(%arg0: !torch.vtensor<[1,3,8,8],f32>) -> !torch.vtensor<[1,3,4,4],f32> {
  %none = torch.constant.none
  %int0 = torch.constant.int 0
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %kernel = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %0 = torch.aten.avg_pool2d %arg0, %kernel, %kernel, %padding, %false, %true, %none {mlir.user.range_hi = 6.0 : f64} : !torch.vtensor<[1,3,8,8],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,3,4,4],f32>
  return %0 : !torch.vtensor<[1,3,4,4],f32>
}

// -----

// CHECK-LABEL: func.func @elementwise
// CHECK-NOT:     mlir.user.
// CHECK:         linalg.generic {{.*}}attrs = {mlir.user.range_hi = 6.000000e+00 : f64}
// CHECK-NOT:     mlir.user.
func.func @elementwise(%arg0: !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[1,4],f32> {
  %0 = torch.aten.relu %arg0 {mlir.user.range_hi = 6.0 : f64} : !torch.vtensor<[1,4],f32> -> !torch.vtensor<[1,4],f32>
  return %0 : !torch.vtensor<[1,4],f32>
}
