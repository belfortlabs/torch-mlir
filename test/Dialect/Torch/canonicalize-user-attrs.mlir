// RUN: torch-mlir-opt <%s -pass-pipeline='builtin.module(torchdynamo-export-to-torch-backend-pipeline)' -split-input-file | FileCheck %s

// Verify that `mlir.user` annotations survive the pre-backend canonicalizer in
// `torchdynamo-export-to-torch-backend-pipeline`. `torch.aten.to.other` is
// rewritten to `torch.aten.to.device` by the first canonicalizer pass, and then
// decomposed to `torch.aten.to.dtype` by `DecomposeComplexOps`.
// CHECK-LABEL:   func.func @test_aten_to_other_user_attrs_survive_pre_backend_canonicalizer(
// CHECK:           %[[RESULT:.*]] = torch.aten.to.dtype {{.*}} {mlir.user = [{my.tag = "to_other"}]}
// CHECK:           return %[[RESULT]]
func.func @test_aten_to_other_user_attrs_survive_pre_backend_canonicalizer(%arg0: !torch.vtensor<[2,3],f32>, %arg1: !torch.vtensor<[2,3],f64>) -> !torch.vtensor<[2,3],f64> {
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.aten.to.other %arg0, %arg1, %false, %false, %none {mlir.user = [{my.tag = "to_other"}]} : !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f64>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[2,3],f64>
  return %0 : !torch.vtensor<[2,3],f64>
}

// -----

// When `torch.aten.to.other` has matching input/output dtypes (`f32` -> `f32`),
// canonicalization and decomposition fold the op directly to `%arg0`, and the
// `mlir.user` annotation is forwarded to `%arg0`'s argument attributes.
// CHECK-LABEL:   func.func @test_aten_to_other_same_dtype_folds_user_attrs_to_block_arg(
// CHECK-SAME:      %arg0: !torch.vtensor<[2,3],f32> {mlir.user = {my.tag = "folded_to_arg"}},
// CHECK:           return %arg0 : !torch.vtensor<[2,3],f32>
func.func @test_aten_to_other_same_dtype_folds_user_attrs_to_block_arg(%arg0: !torch.vtensor<[2,3],f32>, %arg1: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.aten.to.other %arg0, %arg1, %false, %false, %none {mlir.user = [{my.tag = "folded_to_arg"}]} : !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[2,3],f32>
  return %0 : !torch.vtensor<[2,3],f32>
}

// -----

// `torch.aten.max_pool2d_with_indices` whose indices are unused is rewritten
// to `torch.aten.max_pool2d` by the canonicalizer. The annotation on the
// pooled result moves to the new op.
// CHECK-LABEL:   func.func @test_max_pool2d_with_indices_user_attrs_survive_canonicalizer(
// CHECK:           %[[RESULT:.*]] = torch.aten.max_pool2d {{.*}} {mlir.user = [{my.tag = "pooled"}]}
// CHECK:           return %[[RESULT]]
func.func @test_max_pool2d_with_indices_user_attrs_survive_canonicalizer(%arg0: !torch.vtensor<[1,3,4,4],f32>) -> !torch.vtensor<[1,3,2,2],f32> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %kernel = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %dilation = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %values, %indices = torch.aten.max_pool2d_with_indices %arg0, %kernel, %kernel, %padding, %dilation, %false {mlir.user = [{my.tag = "pooled"}, {}]} : !torch.vtensor<[1,3,4,4],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,2,2],f32>, !torch.vtensor<[1,3,2,2],si64>
  return %values : !torch.vtensor<[1,3,2,2],f32>
}

// -----

// The same for `torch.aten.max_pool3d_with_indices`.
// CHECK-LABEL:   func.func @test_max_pool3d_with_indices_user_attrs_survive_canonicalizer(
// CHECK:           %[[RESULT:.*]] = torch.aten.max_pool3d {{.*}} {mlir.user = [{my.tag = "pooled"}]}
// CHECK:           return %[[RESULT]]
func.func @test_max_pool3d_with_indices_user_attrs_survive_canonicalizer(%arg0: !torch.vtensor<[1,3,4,4,4],f32>) -> !torch.vtensor<[1,3,2,2,2],f32> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %kernel = torch.prim.ListConstruct %int2, %int2, %int2 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int0, %int0, %int0 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %dilation = torch.prim.ListConstruct %int1, %int1, %int1 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %values, %indices = torch.aten.max_pool3d_with_indices %arg0, %kernel, %kernel, %padding, %dilation, %false {mlir.user = [{my.tag = "pooled"}, {}]} : !torch.vtensor<[1,3,4,4,4],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,2,2,2],f32>, !torch.vtensor<[1,3,2,2,2],si64>
  return %values : !torch.vtensor<[1,3,2,2,2],f32>
}

// -----

// When both branches of `torch.prim.If` yield the same value, the canonicalizer
// uses that value in place of the result. The annotation on that result moves
// to the yielded value, and the annotation on the other result stays on the
// `torch.prim.If` that remains.
// CHECK-LABEL:   func.func @test_prim_if_same_yield_user_attrs_survive_canonicalizer(
// CHECK-SAME:      %arg0: !torch.bool, %arg1: !torch.int {mlir.user = {my.tag = "same"}}, %arg2: !torch.int)
// CHECK:           %[[IF:.*]] = torch.prim.If %arg0 -> (!torch.int) {
// CHECK:             torch.prim.If.yield %arg1 : !torch.int
// CHECK:           } else {
// CHECK:             torch.prim.If.yield %arg2 : !torch.int
// CHECK:           } {mlir.user = [{my.tag = "differ"}]}
// CHECK:           return %arg1, %[[IF]] : !torch.int, !torch.int
func.func @test_prim_if_same_yield_user_attrs_survive_canonicalizer(%arg0: !torch.bool, %arg1: !torch.int, %arg2: !torch.int) -> (!torch.int, !torch.int) {
  %0, %1 = torch.prim.If %arg0 -> (!torch.int, !torch.int) {
    torch.prim.If.yield %arg1, %arg1 : !torch.int, !torch.int
  } else {
    torch.prim.If.yield %arg1, %arg2 : !torch.int, !torch.int
  } {mlir.user = [{my.tag = "same"}, {my.tag = "differ"}]}
  return %0, %1 : !torch.int, !torch.int
}

// -----

// `floordiv.int(mul.int(%arg0, 6), 6)` is canonicalized to `%arg0`. The
// annotation on the `floordiv.int` result moves to `%arg0`.
// CHECK-LABEL:   func.func @test_floordiv_of_mul_user_attrs_survive_canonicalizer(
// CHECK-SAME:      %arg0: !torch.int {mlir.user = {my.tag = "floordiv"}}) -> !torch.int {
// CHECK:           return %arg0 : !torch.int
func.func @test_floordiv_of_mul_user_attrs_survive_canonicalizer(%arg0: !torch.int) -> !torch.int {
  %int6 = torch.constant.int 6
  %0 = torch.aten.mul.int %arg0, %int6 : !torch.int, !torch.int -> !torch.int
  %1 = torch.aten.floordiv.int %0, %int6 {mlir.user = [{my.tag = "floordiv"}]} : !torch.int, !torch.int -> !torch.int
  return %1 : !torch.int
}
