/* Task 8.10b. libfice.so's search. The included env header embeds the
 * engine, so this object is not linked beside those translation units.
 * fice_wire.c stays separate: the env header does not embed it. */
#define FICE_SEARCH_STANDALONE
#include <pthread.h>
#include <time.h>

/* Quoted "fice.h" would be engine/fice.h, because this file sits beside it.
 * The unity header is the copy build_env.sh and the lib rule place here. */
#include "../third_party/PufferLib/ocean/fice/fice.h"
#include "fice_policy.h"
#include "fice_search_impl.h"
#include "fice_distil_impl.h"
#include "fice_probe_impl.h"
