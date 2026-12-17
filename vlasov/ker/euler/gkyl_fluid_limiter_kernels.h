#pragma once 
#include <gkyl_util.h> 
EXTERN_C_BEG 

// Evolved and physical state of the slope limiter (dg_fluid/ms-fluid-limiter-phys.mac).
GKYL_CU_DH void fluid_limiter_phys_scalar_1x_ser_p1(const double *rjac, double avg_fac, const double *fluid, double* GKYL_RESTRICT phys);
GKYL_CU_DH void fluid_limiter_phys_vector_1x_ser_p1(const double *leg, const double *avg_mat, const double *fluid, double* GKYL_RESTRICT phys);
GKYL_CU_DH void fluid_limiter_change_scalar_1x_ser_p1(const double *jac, double avg_fac, const double *dphys, double* GKYL_RESTRICT fluid);
GKYL_CU_DH void fluid_limiter_change_vector_1x_ser_p1(const double *coleg, const double *avg_mat, const double *dphys, double* GKYL_RESTRICT fluid);

GKYL_CU_DH void fluid_limiter_phys_scalar_2x_ser_p1(const double *rjac, double avg_fac, const double *fluid, double* GKYL_RESTRICT phys);
GKYL_CU_DH void fluid_limiter_phys_vector_2x_ser_p1(const double *leg, const double *avg_mat, const double *fluid, double* GKYL_RESTRICT phys);
GKYL_CU_DH void fluid_limiter_change_scalar_2x_ser_p1(const double *jac, double avg_fac, const double *dphys, double* GKYL_RESTRICT fluid);
GKYL_CU_DH void fluid_limiter_change_vector_2x_ser_p1(const double *coleg, const double *avg_mat, const double *dphys, double* GKYL_RESTRICT fluid);

GKYL_CU_DH void fluid_limiter_phys_scalar_3x_ser_p1(const double *rjac, double avg_fac, const double *fluid, double* GKYL_RESTRICT phys);
GKYL_CU_DH void fluid_limiter_phys_vector_3x_ser_p1(const double *leg, const double *avg_mat, const double *fluid, double* GKYL_RESTRICT phys);
GKYL_CU_DH void fluid_limiter_change_scalar_3x_ser_p1(const double *jac, double avg_fac, const double *dphys, double* GKYL_RESTRICT fluid);
GKYL_CU_DH void fluid_limiter_change_vector_3x_ser_p1(const double *coleg, const double *avg_mat, const double *dphys, double* GKYL_RESTRICT fluid);

// Evolved state at the points of the positivity limiter (dg_fluid/ms-fluid-limiter-phys.mac).
GKYL_CU_DH void fluid_limiter_vertices_1x_ser_p1(const double *fluid, double* GKYL_RESTRICT vals);
GKYL_CU_DH void fluid_limiter_nodes_1x_ser_p1(const double *fluid, double* GKYL_RESTRICT vals);

GKYL_CU_DH void fluid_limiter_vertices_2x_ser_p1(const double *fluid, double* GKYL_RESTRICT vals);
GKYL_CU_DH void fluid_limiter_nodes_2x_ser_p1(const double *fluid, double* GKYL_RESTRICT vals);

GKYL_CU_DH void fluid_limiter_vertices_3x_ser_p1(const double *fluid, double* GKYL_RESTRICT vals);
GKYL_CU_DH void fluid_limiter_nodes_3x_ser_p1(const double *fluid, double* GKYL_RESTRICT vals);

EXTERN_C_END 
