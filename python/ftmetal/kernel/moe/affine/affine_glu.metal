// Resident affine gate_up + gated activation: one threadgroup z is one (token, expert) pair,
// each simdgroup GLU_ROWS_PER_SIMDGROUP act rows from the pair's gate and up rows together, as
// affine_glu_pending computes a resident pair's act (affine_slot_qmv.h's slot_qmv_rows, the
// activation in fp32 one op at a time as layers/activation.py's compiled kernel, cast back). The
// gate_up bank is [S, 2I, H * bits / 32] with gate's rows first. {{ACT}} is act_mul over
// affine_glu.h's Silu or GeluTanh.
const int pair = threadgroup_position_in_grid.z;
const int token = pair / PAIRS_PER_INPUT;
const int slot = indices[pair];
const int act_row =
    (int(threadgroup_position_in_grid.y) * GLU_SIMDGROUPS + simdgroup_index_in_threadgroup) *
    GLU_ROWS_PER_SIMDGROUP;
if (act_row >= I) {
  return;
}
int rows[2 * GLU_ROWS_PER_SIMDGROUP];
for (int r = 0; r < GLU_ROWS_PER_SIMDGROUP; r++) {
  rows[r] = act_row + r;
  rows[GLU_ROWS_PER_SIMDGROUP + r] = I + act_row + r;
}
float result[2 * GLU_ROWS_PER_SIMDGROUP];
const size_t slot_groups = size_t(slot) * (2 * I) * (K / GROUP_SIZE);
slot_qmv_rows<T, GROUP_SIZE, BITS, FAST>(
    w + size_t(slot) * (2 * I) * (K * BITS / 32),
    AffineScales<T>{scales + slot_groups, biases + slot_groups},
    x + size_t(token) * K,
    K,
    rows,
    result,
    thread_index_in_simdgroup);
if (thread_index_in_simdgroup == 0) {
  device T* pair_act = act + size_t(pair) * I;
  for (int r = 0; r < GLU_ROWS_PER_SIMDGROUP; r++) {
    pair_act[act_row + r] =
        {{ACT}}(static_cast<T>(result[r]), static_cast<T>(result[GLU_ROWS_PER_SIMDGROUP + r]));
  }
}
