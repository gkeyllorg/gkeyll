#pragma once

enum gkyl_time_stepping_type {
  GKYL_TIME_STEPPING_TYPE_RKSSP_3_3 = 0,
  GKYL_TIME_STEPPING_TYPE_IMPLICIT,
  GKYL_TIME_STEPPING_TYPE_RKC_2,
  GKYL_TIME_STEPPING_NONE, // Computation without time advancement.
  GKYL_TIME_STEPPING_TYPE_COUNT
};
