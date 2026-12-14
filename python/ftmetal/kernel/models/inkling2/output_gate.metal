// One thread per output value: attended * sigmoid(gate), the gate at GATE_OFF of the token's
// fused projection row qs.
const uint index = thread_position_in_grid.x;
const uint token = index / N;
const float gate = static_cast<float>(qs[size_t(token) * WIDTH + GATE_OFF + index % N]);
out[index] = static_cast<T>(static_cast<float>(attended[index]) * precise_sigmoid(gate));
