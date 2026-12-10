// RUN: torch-mlir-opt <%s -torch-decompose-complex-ops -split-input-file | FileCheck %s

// CHECK-LABEL:   func.func @test_linear_user_attrs(
// With the new per-result forwarding, only the final operation gets the attributes
// CHECK:           %[[TRANSPOSE:.*]] = torch.aten.transpose.int %arg1
// CHECK-NOT:       mlir.user
// CHECK:           %[[MATMUL:.*]] = torch.aten.mm %arg0, %[[TRANSPOSE]]
// CHECK-NOT:       mlir.user
// CHECK:           %[[RESULT:.*]] = torch.aten.add.Tensor %[[MATMUL]], %arg2, %{{.*}} {mlir.user = [{my.range_hi = 1.000000e+00 : f64, my.range_lo = -1.000000e+00 : f64}]}
// CHECK:           return %[[RESULT]]
func.func @test_linear_user_attrs(%arg0: !torch.vtensor<[1,4],f32>, %arg1: !torch.vtensor<[4,4],f32>, %arg2: !torch.vtensor<[4],f32>) -> !torch.vtensor<[1,4],f32> {
  %0 = torch.aten.linear %arg0, %arg1, %arg2 {mlir.user = [{my.range_hi = 1.0 : f64, my.range_lo = -1.0 : f64}]} : !torch.vtensor<[1,4],f32>, !torch.vtensor<[4,4],f32>, !torch.vtensor<[4],f32> -> !torch.vtensor<[1,4],f32>
  return %0 : !torch.vtensor<[1,4],f32>
}

// -----

// CHECK-LABEL:   func.func @test_linear_no_bias_user_attrs(
// CHECK:           %[[TRANSPOSE:.*]] = torch.aten.transpose.int %arg1
// CHECK-NOT:       mlir.user
// CHECK:           %[[MATMUL:.*]] = torch.aten.mm %arg0, %[[TRANSPOSE]] {mlir.user = [{tag = "layer_1"}]}
// CHECK:           return %[[MATMUL]]
func.func @test_linear_no_bias_user_attrs(%arg0: !torch.vtensor<[1,4],f32>, %arg1: !torch.vtensor<[4,4],f32>) -> !torch.vtensor<[1,4],f32> {
  %none = torch.constant.none
  %0 = torch.aten.linear %arg0, %arg1, %none {mlir.user = [{tag = "layer_1"}]} : !torch.vtensor<[1,4],f32>, !torch.vtensor<[4,4],f32>, !torch.none -> !torch.vtensor<[1,4],f32>
  return %0 : !torch.vtensor<[1,4],f32>
}

// -----

// Test that internal (non-user) attributes are not forwarded
// CHECK-LABEL:   func.func @test_linear_internal_attrs_not_forwarded(
// CHECK:           %[[TRANSPOSE:.*]] = torch.aten.transpose.int %arg1
// CHECK-NOT:       mlir.user
// CHECK-NOT:       internal.flag
// CHECK:           %[[MATMUL:.*]] = torch.aten.mm %arg0, %[[TRANSPOSE]]
// CHECK-NOT:       mlir.user
// CHECK-NOT:       internal.flag
// CHECK:           %[[RESULT:.*]] = torch.aten.add.Tensor %[[MATMUL]], %arg2, %{{.*}} {mlir.user = [{tag = "public"}]}
// CHECK-NOT:       internal.flag
// CHECK:           return %[[RESULT]]
func.func @test_linear_internal_attrs_not_forwarded(%arg0: !torch.vtensor<[1,4],f32>, %arg1: !torch.vtensor<[4,4],f32>, %arg2: !torch.vtensor<[4],f32>) -> !torch.vtensor<[1,4],f32> {
  %0 = torch.aten.linear %arg0, %arg1, %arg2 {mlir.user = [{tag = "public"}], internal.flag = 42 : i64} : !torch.vtensor<[1,4],f32>, !torch.vtensor<[4,4],f32>, !torch.vtensor<[4],f32> -> !torch.vtensor<[1,4],f32>
  return %0 : !torch.vtensor<[1,4],f32>
}

// -----

// Test multi-result operation with different annotations per result
// This demonstrates that per-result attributes are properly represented and forwarded
// topk decomposes into sort + slice, with attributes forwarded to each slice
// CHECK-LABEL:   func.func @test_multi_result_different_attrs(
// CHECK:           torch.aten.sort
// CHECK:           torch.aten.slice.Tensor{{.*}}{mlir.user = [{my.range_lo = -1.000000e+00 : f64, my.tag = "values"}]}
// CHECK:           torch.aten.slice.Tensor{{.*}}{mlir.user = [{my.tag = "indices", my.type = "int"}]}
func.func @test_multi_result_different_attrs(%arg0: !torch.vtensor<[4],f32>) -> (!torch.vtensor<[2],f32>, !torch.vtensor<[2],si64>) {
  %int2 = torch.constant.int 2
  %int-1 = torch.constant.int -1
  %true = torch.constant.bool true
  %values, %indices = torch.aten.topk %arg0, %int2, %int-1, %true, %true {mlir.user = [{my.tag = "values", my.range_lo = -1.0 : f64}, {my.tag = "indices", my.type = "int"}]} : !torch.vtensor<[4],f32>, !torch.int, !torch.int, !torch.bool, !torch.bool -> !torch.vtensor<[2],f32>, !torch.vtensor<[2],si64>
  return %values, %indices : !torch.vtensor<[2],f32>, !torch.vtensor<[2],si64>
}

// -----

// Regression test: a decomposition may drop an unused result by passing a null
// Value to `rewriter.replaceOp`, e.g.
// `rewriter.replaceOp(op, {maxPool.getResult(), Value()})`. The attribute
// forwarding listener must skip null replacements rather than calling
// `getDefiningOp()` on them (which asserts inside `dyn_cast<OpResult>`).
// Here the `indices` result of `aten.adaptive_max_pool1d` is unused.
// CHECK-LABEL:   func.func @test_null_replacement_for_unused_result(
// CHECK:           %[[POOL:.*]] = torch.aten.max_pool1d {{.*}} {mlir.user = [{my.tag = "values"}]}
// CHECK:           return %[[POOL]]
func.func @test_null_replacement_for_unused_result(%arg0: !torch.vtensor<[1,512,7],f32>) -> !torch.vtensor<[1,512,1],f32> {
  %int1 = torch.constant.int 1
  %0 = torch.prim.ListConstruct %int1 : (!torch.int) -> !torch.list<int>
  %values, %indices = torch.aten.adaptive_max_pool1d %arg0, %0 {mlir.user = [{my.tag = "values"}, {my.tag = "indices"}]} : !torch.vtensor<[1,512,7],f32>, !torch.list<int> -> !torch.vtensor<[1,512,1],f32>, !torch.vtensor<[1,512,1],si64>
  return %values : !torch.vtensor<[1,512,1],f32>
}

// -----

// When an annotated op is replaced directly with a function entry-block
// argument (e.g. a no-op `aten.dropout` with `train = false`), its `mlir.user`
// dictionary is forwarded to the argument's `mlir.user` attribute.
// CHECK-LABEL:   func.func @test_identity_dropout_to_block_arg(
// CHECK-SAME:      %arg0: !torch.vtensor<[1,4],f32> {mlir.user = {my.tag = "from_dropout"}}) -> !torch.vtensor<[1,4],f32> {
// CHECK:           return %arg0 : !torch.vtensor<[1,4],f32>
func.func @test_identity_dropout_to_block_arg(%arg0: !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[1,4],f32> {
  %p = torch.constant.float 5.000000e-01
  %false = torch.constant.bool false
  %0 = torch.aten.dropout %arg0, %p, %false {mlir.user = [{my.tag = "from_dropout"}]} : !torch.vtensor<[1,4],f32>, !torch.float, !torch.bool -> !torch.vtensor<[1,4],f32>
  return %0 : !torch.vtensor<[1,4],f32>
}

// -----

// When the target block argument already carries `mlir.user`, non-conflicting
// keys are merged and existing keys on the target take precedence on conflict.
// CHECK-LABEL:   func.func @test_identity_dropout_to_block_arg_merge_and_conflict(
// CHECK-SAME:      %arg0: !torch.vtensor<[1,4],f32> {mlir.user = {my.existing = "keep", my.new = "added", my.tag = "arg_wins"}}) -> !torch.vtensor<[1,4],f32> {
// CHECK:           return %arg0 : !torch.vtensor<[1,4],f32>
func.func @test_identity_dropout_to_block_arg_merge_and_conflict(%arg0: !torch.vtensor<[1,4],f32> {mlir.user = {my.existing = "keep", my.tag = "arg_wins"}}) -> !torch.vtensor<[1,4],f32> {
  %p = torch.constant.float 5.000000e-01
  %false = torch.constant.bool false
  %0 = torch.aten.dropout %arg0, %p, %false {mlir.user = [{my.new = "added", my.tag = "dropout_loses"}]} : !torch.vtensor<[1,4],f32>, !torch.float, !torch.bool -> !torch.vtensor<[1,4],f32>
  return %0 : !torch.vtensor<[1,4],f32>
}

// -----

// When an annotated op is replaced with result #1 of an existing multi-result
// op, the forwarded dictionary is placed at slot #1 of the target op's
// `mlir.user` array rather than overwriting slot #0.
// CHECK-LABEL:   func.func @test_identity_dropout_to_existing_op_nonzero_result(
// CHECK:           %[[VALUES:.*]], %[[INDICES:.*]] = torch.aten.sort {{.*}} {mlir.user = [{}, {my.tag = "from_dropout"}]}
// CHECK:           return %[[VALUES]], %[[INDICES]]
func.func @test_identity_dropout_to_existing_op_nonzero_result(%arg0: !torch.vtensor<[1,4],f32>) -> (!torch.vtensor<[1,4],f32>, !torch.vtensor<[1,4],si64>) {
  %int-1 = torch.constant.int -1
  %false = torch.constant.bool false
  %values, %indices = torch.aten.sort %arg0, %int-1, %false : !torch.vtensor<[1,4],f32>, !torch.int, !torch.bool -> !torch.vtensor<[1,4],f32>, !torch.vtensor<[1,4],si64>
  %p = torch.constant.float 5.000000e-01
  %out_indices = torch.aten.dropout %indices, %p, %false {mlir.user = [{my.tag = "from_dropout"}]} : !torch.vtensor<[1,4],si64>, !torch.float, !torch.bool -> !torch.vtensor<[1,4],si64>
  return %values, %out_indices : !torch.vtensor<[1,4],f32>, !torch.vtensor<[1,4],si64>
}

// -----

// When the existing multi-result op already has `mlir.user` annotations,
// forwarding into result #1 preserves result #0's dictionary and merges into
// result #1's dictionary with existing keys taking precedence on conflict.
// CHECK-LABEL:   func.func @test_identity_dropout_to_existing_op_nonzero_result_merge_and_conflict(
// CHECK:           %[[VALUES:.*]], %[[INDICES:.*]] = torch.aten.sort {{.*}} {mlir.user = [{my.res0 = "keep_res0"}, {my.existing = "keep_res1", my.new = "added_res1", my.tag = "sort_wins"}]}
// CHECK:           return %[[VALUES]], %[[INDICES]]
func.func @test_identity_dropout_to_existing_op_nonzero_result_merge_and_conflict(%arg0: !torch.vtensor<[1,4],f32>) -> (!torch.vtensor<[1,4],f32>, !torch.vtensor<[1,4],si64>) {
  %int-1 = torch.constant.int -1
  %false = torch.constant.bool false
  %values, %indices = torch.aten.sort %arg0, %int-1, %false {mlir.user = [{my.res0 = "keep_res0"}, {my.existing = "keep_res1", my.tag = "sort_wins"}]} : !torch.vtensor<[1,4],f32>, !torch.int, !torch.bool -> !torch.vtensor<[1,4],f32>, !torch.vtensor<[1,4],si64>
  %p = torch.constant.float 5.000000e-01
  %out_indices = torch.aten.dropout %indices, %p, %false {mlir.user = [{my.new = "added_res1", my.tag = "dropout_loses"}]} : !torch.vtensor<[1,4],si64>, !torch.float, !torch.bool -> !torch.vtensor<[1,4],si64>
  return %values, %out_indices : !torch.vtensor<[1,4],f32>, !torch.vtensor<[1,4],si64>
}

// -----

// When an annotated `aten.pad` with `mode = "reflect"` and all-zero padding is
// folded to `%arg0` by `DecomposeAtenPadOp`, its `mlir.user` dictionary is
// forwarded onto `%arg0`.
// CHECK-LABEL:   func.func @test_identity_pad_to_block_arg(
// CHECK-SAME:      %arg0: !torch.vtensor<[1,4],f32> {mlir.user = {my.tag = "from_pad"}}) -> !torch.vtensor<[1,4],f32> {
// CHECK:           return %arg0 : !torch.vtensor<[1,4],f32>
func.func @test_identity_pad_to_block_arg(%arg0: !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[1,4],f32> {
  %int0 = torch.constant.int 0
  %pad = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %mode = torch.constant.str "reflect"
  %none = torch.constant.none
  %0 = torch.aten.pad %arg0, %pad, %mode, %none {mlir.user = [{my.tag = "from_pad"}]} : !torch.vtensor<[1,4],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[1,4],f32>
  return %0 : !torch.vtensor<[1,4],f32>
}

// -----

// `aten.linalg_slogdet` decomposes to `aten.sgn` and `aten.log` of the
// determinant. The annotation on each result moves to the op that computes
// it (`aten.sgn` itself decomposes to `aten.where.self`).
// CHECK-LABEL:   func.func @test_linalg_slogdet_user_attrs(
// CHECK:           %[[SIGN:.*]] = torch.aten.where.self {{.*}} {mlir.user = [{my.tag = "sign"}]}
// CHECK:           %[[LOG:.*]] = torch.aten.log {{.*}} {mlir.user = [{my.tag = "logabsdet"}]}
// CHECK:           return %[[SIGN]], %[[LOG]]
func.func @test_linalg_slogdet_user_attrs(%arg0: !torch.vtensor<[3,3],f32>) -> (!torch.vtensor<[],f32>, !torch.vtensor<[],f32>) {
  %sign, %logabsdet = torch.aten.linalg_slogdet %arg0 {mlir.user = [{my.tag = "sign"}, {my.tag = "logabsdet"}]} : !torch.vtensor<[3,3],f32> -> !torch.vtensor<[],f32>, !torch.vtensor<[],f32>
  return %sign, %logabsdet : !torch.vtensor<[],f32>, !torch.vtensor<[],f32>
}

// -----

// `aten._linalg_det` with unused LU and pivots results decomposes to
// `aten.linalg_det`, which gets the annotation on the determinant.
// CHECK-LABEL:   func.func @test_linalg_det_user_attrs(
// CHECK:           %[[DET:.*]] = torch.aten.linalg_det %arg0 {mlir.user = [{my.tag = "det"}]}
// CHECK:           return %[[DET]]
func.func @test_linalg_det_user_attrs(%arg0: !torch.vtensor<[3,3],f32>) -> !torch.vtensor<[],f32> {
  %det, %lu, %pivots = torch.aten._linalg_det %arg0 {mlir.user = [{my.tag = "det"}, {}, {}]} : !torch.vtensor<[3,3],f32> -> !torch.vtensor<[],f32>, !torch.vtensor<[3,3],f32>, !torch.vtensor<[3],si32>
  return %det : !torch.vtensor<[],f32>
}

// -----

// `aten.fake_quantize_per_channel_affine_cachemask` with an unused mask
// decomposes to `aten.fake_quantize_per_channel_affine`, which gets the
// annotation on the output.
// CHECK-LABEL:   func.func @test_fake_quantize_per_channel_affine_cachemask_user_attrs(
// CHECK:           %[[FQ:.*]] = torch.aten.fake_quantize_per_channel_affine {{.*}} {mlir.user = [{my.tag = "fq"}]}
// CHECK:           return %[[FQ]]
func.func @test_fake_quantize_per_channel_affine_cachemask_user_attrs(%arg0: !torch.vtensor<[2,3],f32>, %arg1: !torch.vtensor<[3],f32>, %arg2: !torch.vtensor<[3],si32>) -> !torch.vtensor<[2,3],f32> {
  %int1 = torch.constant.int 1
  %int127 = torch.constant.int 127
  %int-128 = torch.constant.int -128
  %0:2 = torch.aten.fake_quantize_per_channel_affine_cachemask %arg0, %arg1, %arg2, %int1, %int-128, %int127 {mlir.user = [{my.tag = "fq"}, {}]} : !torch.vtensor<[2,3],f32>, !torch.vtensor<[3],f32>, !torch.vtensor<[3],si32>, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],i1>
  return %0#0 : !torch.vtensor<[2,3],f32>
}

// -----

// The same for `aten._fake_quantize_per_tensor_affine_cachemask_tensor_qparams`.
// CHECK-LABEL:   func.func @test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams_user_attrs(
// CHECK:           %[[FQ:.*]] = torch.aten.fake_quantize_per_tensor_affine.tensor_qparams {{.*}} {mlir.user = [{my.tag = "fq"}]}
// CHECK:           return %[[FQ]]
func.func @test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams_user_attrs(%arg0: !torch.vtensor<[2,3],f32>, %arg1: !torch.vtensor<[1],f32>, %arg2: !torch.vtensor<[1],si32>, %arg3: !torch.vtensor<[1],si64>) -> !torch.vtensor<[2,3],f32> {
  %int127 = torch.constant.int 127
  %int-128 = torch.constant.int -128
  %0:2 = torch.aten._fake_quantize_per_tensor_affine_cachemask_tensor_qparams %arg0, %arg1, %arg2, %arg3, %int-128, %int127 {mlir.user = [{my.tag = "fq"}, {}]} : !torch.vtensor<[2,3],f32>, !torch.vtensor<[1],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si64>, !torch.int, !torch.int -> !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],i1>
  return %0#0 : !torch.vtensor<[2,3],f32>
}

// -----

// `aten.fake_quantize_per_tensor_affine_cachemask` with an unused mask
// decomposes to `aten.fake_quantize_per_tensor_affine`, and then further. The
// annotation on the output moves to the op that computes the final result.
// CHECK-LABEL:   func.func @test_fake_quantize_per_tensor_affine_cachemask_user_attrs(
// CHECK:           %[[FQ:.*]] = torch.{{.*}} {mlir.user = [{my.tag = "fq"}]}
// CHECK:           return %[[FQ]]
func.func @test_fake_quantize_per_tensor_affine_cachemask_user_attrs(%arg0: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %float1 = torch.constant.float 1.000000e-01
  %int0 = torch.constant.int 0
  %int127 = torch.constant.int 127
  %int-128 = torch.constant.int -128
  %0:2 = torch.aten.fake_quantize_per_tensor_affine_cachemask %arg0, %float1, %int0, %int-128, %int127 {mlir.user = [{my.tag = "fq"}, {}]} : !torch.vtensor<[2,3],f32>, !torch.float, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],i1>
  return %0#0 : !torch.vtensor<[2,3],f32>
}
