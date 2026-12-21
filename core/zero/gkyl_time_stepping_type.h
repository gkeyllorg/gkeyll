#pragma once

#include <stdint.h>

// Maximum number of active methods in a time-stepping schedule.
#define GKYL_TIME_STEPPING_MAX_NUM_METHODS 2

// Time stepping types.
enum gkyl_time_stepping_type {
  GKYL_TIME_STEPPING_TYPE_DEFAULT = 0,
  GKYL_TIME_STEPPING_TYPE_EXPLICIT,
  GKYL_TIME_STEPPING_TYPE_IMPLICIT,
  GKYL_TIME_STEPPING_TYPE_STS,
  GKYL_TIME_STEPPING_TYPE_COUNT
};

// Time stepping methods.
enum gkyl_time_stepping_method {
  GKYL_TIME_STEPPING_METHOD_DEFAULT = 0,
  GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_2_2,
  GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_3_3,
  GKYL_TIME_STEPPING_METHOD_IMPLICIT_BACKWARD_EULER,
  GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_S_2, // SUNDIALS; s >= 2.
  GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_S_3, // SUNDIALS; s is a square, s >= 4.
  GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_10_4, // SUNDIALS; ten stages.
  GKYL_TIME_STEPPING_METHOD_COUNT
};

// Time stepping operator-splitting schemes.
enum gkyl_op_splitting_method {
  GKYL_OP_SPLITTING_LIE_TROTTER = 0,
  GKYL_OP_SPLITTING_STRANG_2_2_2, // Reserved; not implemented yet.
  GKYL_OP_SPLITTING_COUNT
};

static inline enum gkyl_time_stepping_type
gkyl_time_stepping_type_resolve(enum gkyl_time_stepping_type tstype)
{
  return tstype == GKYL_TIME_STEPPING_TYPE_DEFAULT ? GKYL_TIME_STEPPING_TYPE_EXPLICIT : tstype;
}

/**
 * Return the operator type advanced by a method, independent of backend support.
 *
 * @param tsmethod Time-stepping method (DEFAULT denotes explicit RK3).
 * @return Operator type, or TYPE_COUNT for an invalid method.
 */
static inline enum gkyl_time_stepping_type
gkyl_time_stepping_method_type(enum gkyl_time_stepping_method tsmethod)
{
  switch (tsmethod) {
    case GKYL_TIME_STEPPING_METHOD_IMPLICIT_BACKWARD_EULER:
      return GKYL_TIME_STEPPING_TYPE_IMPLICIT;
    case GKYL_TIME_STEPPING_METHOD_DEFAULT:
    case GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_2_2:
    case GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_3_3:
    case GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_S_2:
    case GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_S_3:
    case GKYL_TIME_STEPPING_METHOD_EXPLICIT_RK_SSP_10_4:
      return GKYL_TIME_STEPPING_TYPE_EXPLICIT;
    default:
      return GKYL_TIME_STEPPING_TYPE_COUNT;
  }
}

static const char *gkyl_time_stepping_type_strs[] = {"DEFAULT", "EXPLICIT", "IMPLICIT", "STS"};
static const char *gkyl_time_stepping_method_strs[] = {
  "DEFAULT",
  "EXPLICIT_RK_SSP_2_2",
  "EXPLICIT_RK_SSP_3_3",
  "IMPLICIT_BACKWARD_EULER",
  "EXPLICIT_RK_SSP_S_2",
  "EXPLICIT_RK_SSP_S_3",
  "EXPLICIT_RK_SSP_10_4"
};

#ifdef __cplusplus
#define GKYL_TIME_STEPPING_STATIC_ASSERT static_assert
#else
#define GKYL_TIME_STEPPING_STATIC_ASSERT _Static_assert
#endif
GKYL_TIME_STEPPING_STATIC_ASSERT(
  sizeof(gkyl_time_stepping_type_strs) / sizeof(gkyl_time_stepping_type_strs[0]) ==
    GKYL_TIME_STEPPING_TYPE_COUNT,
  "gkyl_time_stepping_type_strs out of sync"
);
GKYL_TIME_STEPPING_STATIC_ASSERT(
  sizeof(gkyl_time_stepping_method_strs) / sizeof(gkyl_time_stepping_method_strs[0]) ==
    GKYL_TIME_STEPPING_METHOD_COUNT,
  "gkyl_time_stepping_method_strs out of sync"
);
#undef GKYL_TIME_STEPPING_STATIC_ASSERT

// Convert an operator type to its dispatch-mask bit.
#define GKYL_TIME_STEPPING_TYPE_BIT(tstype) (UINT64_C(1) << (tstype))
