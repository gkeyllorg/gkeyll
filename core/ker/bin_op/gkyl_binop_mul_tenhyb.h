#pragma once 
#include <gkyl_util.h> 
EXTERN_C_BEG 

GKYL_CU_DH void binop_mul_1x1v_tenhyb_p1(const double *f, const double *g, double *fg); 
GKYL_CU_DH void binop_mul_1x2v_tenhyb_p1(const double *f, const double *g, double *fg); 
GKYL_CU_DH void binop_mul_2x1v_tenhyb_p1(const double *f, const double *g, double *fg); 

EXTERN_C_END 
