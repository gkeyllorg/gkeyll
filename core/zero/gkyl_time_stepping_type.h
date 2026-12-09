#pragma once

#include <stdint.h>

// Maximum number of active methods in a time-stepping schedule.
#define GKYL_TIME_STEPPING_MAX_NUM_METHODS 2

enum gkyl_time_stepping_type {
  GKYL_TIME_STEPPING_TYPE_RKSSP_3_3 = 0, // 3rd order 3 stage RK SSP.
  GKYL_TIME_STEPPING_TYPE_IMPLICIT,
  GKYL_TIME_STEPPING_TYPE_RKSSP_2_2, // 2nd order 2 stage RK SSP.
  GKYL_TIME_STEPPING_NONE, // Computation without time advancement.
  GKYL_TIME_STEPPING_TYPE_COUNT
};

// String names corresponding to the enum options above.
static const char *gkyl_time_stepping_type_strs[] = {"RKSSP_3_3", "IMPLICIT", "RKSSP_2_2", "NONE"};

#ifdef __cplusplus
static_assert(
#else
_Static_assert(
#endif
  sizeof(gkyl_time_stepping_type_strs) / sizeof(gkyl_time_stepping_type_strs[0]) ==
    GKYL_TIME_STEPPING_TYPE_COUNT,
  "gkyl_time_stepping_type_strs out of sync with gkyl_time_stepping_type"
);

// Convert a time-stepping method enum value to its selection-mask bit.
#define GKYL_TIME_STEPPING_TYPE_BIT(method) (UINT64_C(1) << (method))

// Native operator-splitting schemes.
enum gkyl_op_splitting_method {
  GKYL_OP_SPLITTING_LIE_TROTTER = 0,
  GKYL_OP_SPLITTING_STRANG_2_2_2, // Reserved; not implemented yet.
  GKYL_OP_SPLITTING_COUNT
};
