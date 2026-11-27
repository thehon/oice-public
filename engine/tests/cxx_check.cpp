// The trainer includes env/ocean/fice/fice.h, and through it every
// engine/fice_*.c, into src/pufferl.cu, which nvcc compiles as C++. The
// gate has no nvcc, so make cxx-check parses the same unity build with the
// host C++ compiler. A C-only construct (_Static_assert, designated
// initializers out of order, implicit void* conversion) fails here instead
// of on a rented box.
#include "fice.h"
