// RUN: torch-mlir-opt -torch-decompose-complex-ops -split-input-file %s | FileCheck %s

// User attributes (`mlir.user.*`) describe the result of the op they are
// attached to. When the op is decomposed, the op that produces the
// replacement value inherits them; the ops that compute intermediate values
// get none.

// CHECK-LABEL: func.func @relu6
// CHECK-NOT:     mlir.user.
// CHECK:         torch.aten.relu
// CHECK-NOT:     mlir.user.
// CHECK:         torch.aten.minimum {{.*}} {mlir.user.range_hi = 6.000000e+00 : f64, mlir.user.range_lo = 0.000000e+00 : f64}
// CHECK-NOT:     mlir.user.
func.func @relu6(%arg0: !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[1,4],f32> {
  %0 = torch.aten.relu6 %arg0 {mlir.user.range_lo = 0.0 : f64, mlir.user.range_hi = 6.0 : f64} : !torch.vtensor<[1,4],f32> -> !torch.vtensor<[1,4],f32>
  return %0 : !torch.vtensor<[1,4],f32>
}

// -----

// CHECK-LABEL: func.func @hardswish
// CHECK-NOT:     mlir.user.
// CHECK:         torch.aten.mul.Tensor {{.*}} {mlir.user.range_lo = -3.750000e-01 : f64}
// CHECK-NOT:     mlir.user.
func.func @hardswish(%arg0: !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[1,4],f32> {
  %0 = torch.aten.hardswish %arg0 {mlir.user.range_lo = -0.375 : f64} : !torch.vtensor<[1,4],f32> -> !torch.vtensor<[1,4],f32>
  return %0 : !torch.vtensor<[1,4],f32>
}

// -----

// aten.linear decomposes into a matrix product and the bias add. The add
// produces the result.

// CHECK-LABEL: func.func @linear_bias
// CHECK-NOT:     mlir.user.
// CHECK:         torch.aten.mm
// CHECK-NOT:     mlir.user.
// CHECK:         torch.aten.add.Tensor {{.*}} {mlir.user.range_hi = 6.000000e+00 : f64}
// CHECK-NOT:     mlir.user.
func.func @linear_bias(%arg0: !torch.vtensor<[1,4],f32>, %arg1: !torch.vtensor<[3,4],f32>, %arg2: !torch.vtensor<[3],f32>) -> !torch.vtensor<[1,3],f32> {
  %0 = torch.aten.linear %arg0, %arg1, %arg2 {mlir.user.range_hi = 6.0 : f64} : !torch.vtensor<[1,4],f32>, !torch.vtensor<[3,4],f32>, !torch.vtensor<[3],f32> -> !torch.vtensor<[1,3],f32>
  return %0 : !torch.vtensor<[1,3],f32>
}

// -----

// Without a bias the matrix product produces the result.

// CHECK-LABEL: func.func @linear_nobias
// CHECK-NOT:     mlir.user.
// CHECK:         torch.aten.mm {{.*}} {mlir.user.range_hi = 6.000000e+00 : f64}
// CHECK-NOT:     mlir.user.
func.func @linear_nobias(%arg0: !torch.vtensor<[1,4],f32>, %arg1: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[1,3],f32> {
  %none = torch.constant.none
  %0 = torch.aten.linear %arg0, %arg1, %none {mlir.user.range_hi = 6.0 : f64} : !torch.vtensor<[1,4],f32>, !torch.vtensor<[3,4],f32>, !torch.none -> !torch.vtensor<[1,3],f32>
  return %0 : !torch.vtensor<[1,3],f32>
}

// -----

// aten.batch_norm decomposes in two steps, through aten.native_batch_norm,
// whose first result replaces it. The attributes follow that result to the
// add of the bias.

// CHECK-LABEL: func.func @batch_norm
// CHECK-NOT:     mlir.user.
// CHECK:         torch.aten.add.Tensor {{.*}} {mlir.user.range_hi = 6.000000e+00 : f64}
// CHECK-NOT:     mlir.user.
func.func @batch_norm(%arg0: !torch.vtensor<[1,3,4,4],f32>, %weight: !torch.vtensor<[3],f32>, %bias: !torch.vtensor<[3],f32>, %mean: !torch.vtensor<[3],f32>, %var: !torch.vtensor<[3],f32>) -> !torch.vtensor<[1,3,4,4],f32> {
  %false = torch.constant.bool false
  %momentum = torch.constant.float 1.000000e-01
  %eps = torch.constant.float 1.000000e-05
  %0 = torch.aten.batch_norm %arg0, %weight, %bias, %mean, %var, %false, %momentum, %eps, %false {mlir.user.range_hi = 6.0 : f64} : !torch.vtensor<[1,3,4,4],f32>, !torch.vtensor<[3],f32>, !torch.vtensor<[3],f32>, !torch.vtensor<[3],f32>, !torch.vtensor<[3],f32>, !torch.bool, !torch.float, !torch.float, !torch.bool -> !torch.vtensor<[1,3,4,4],f32>
  return %0 : !torch.vtensor<[1,3,4,4],f32>
}

// -----

// aten.conv2d decomposes into aten.convolution, which keeps the attributes.

// CHECK-LABEL: func.func @conv2d
// CHECK-NOT:     mlir.user.
// CHECK:         torch.aten.convolution {{.*}} {mlir.user.range_hi = 6.000000e+00 : f64}
// CHECK-NOT:     mlir.user.
func.func @conv2d(%arg0: !torch.vtensor<[1,3,8,8],f32>, %arg1: !torch.vtensor<[4,3,3,3],f32>, %arg2: !torch.vtensor<[4],f32>) -> !torch.vtensor<[1,4,6,6],f32> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %stride = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %0 = torch.aten.conv2d %arg0, %arg1, %arg2, %stride, %padding, %stride, %int1 {mlir.user.range_hi = 6.0 : f64} : !torch.vtensor<[1,3,8,8],f32>, !torch.vtensor<[4,3,3,3],f32>, !torch.vtensor<[4],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.int -> !torch.vtensor<[1,4,6,6],f32>
  return %0 : !torch.vtensor<[1,4,6,6],f32>
}
