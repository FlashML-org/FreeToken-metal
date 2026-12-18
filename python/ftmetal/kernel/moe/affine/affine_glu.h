// affine_glu's includes and activation functors: MLX's precise_sigmoid (common/norm.h) and the
// affine one-row matvec (affine_slot_qmv.h). Each activation rounds as layers/activation.py's
// compiled kernel does (affine_glu_pending.metal's Silu and GeluTanh).
#include "common/norm.h"
#include "moe/affine/affine_slot_qmv.h"

struct Silu {
  float operator()(float gate) thread {
#pragma clang fp contract(off)
    return gate * precise_sigmoid(gate);
  }
};

struct GeluTanh {
  float operator()(float gate) thread {
#pragma clang fp contract(off)
    const float inner = 0.7978846f * (gate + 0.044715f * metal::pow(gate, 3.0f));
    return 0.5f * gate * (1.0f + metal::precise::tanh(inner));
  }
};

template <typename Act, typename T>
inline T act_mul(T gate, T up) {
  return static_cast<T>(Act()(static_cast<float>(gate)) * static_cast<float>(up));
}
