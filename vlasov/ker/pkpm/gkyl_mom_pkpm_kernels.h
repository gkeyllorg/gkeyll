#pragma once 
#include <math.h> 
#include <gkyl_util.h> 
EXTERN_C_BEG 

GKYL_CU_DH void mom_pkpm_constraint_1x1v_ser_p1(const double *w, const double *dxv, const int *idx, const double *vmap, double mass, const double *f, double* GKYL_RESTRICT out); 
GKYL_CU_DH void mom_pkpm_update_1x1v_ser_p1(const double *w, const double *dxv, const int *idx, const double *vmap, double mass, const double *f, double* GKYL_RESTRICT out); 
GKYL_CU_DH void mom_pkpm_diag_1x1v_ser_p1(const double *w, const double *dxv, const int *idx, const double *vmap, double mass, const double *f, double* GKYL_RESTRICT out); 

GKYL_CU_DH void mom_pkpm_constraint_2x1v_ser_p1(const double *w, const double *dxv, const int *idx, const double *vmap, double mass, const double *f, double* GKYL_RESTRICT out); 
GKYL_CU_DH void mom_pkpm_update_2x1v_ser_p1(const double *w, const double *dxv, const int *idx, const double *vmap, double mass, const double *f, double* GKYL_RESTRICT out); 
GKYL_CU_DH void mom_pkpm_diag_2x1v_ser_p1(const double *w, const double *dxv, const int *idx, const double *vmap, double mass, const double *f, double* GKYL_RESTRICT out); 

GKYL_CU_DH void mom_pkpm_constraint_3x1v_ser_p1(const double *w, const double *dxv, const int *idx, const double *vmap, double mass, const double *f, double* GKYL_RESTRICT out); 
GKYL_CU_DH void mom_pkpm_update_3x1v_ser_p1(const double *w, const double *dxv, const int *idx, const double *vmap, double mass, const double *f, double* GKYL_RESTRICT out); 
GKYL_CU_DH void mom_pkpm_diag_3x1v_ser_p1(const double *w, const double *dxv, const int *idx, const double *vmap, double mass, const double *f, double* GKYL_RESTRICT out); 

EXTERN_C_END 
