#include <gkyl_advection_kernels.h> 
GKYL_CU_DH void advection_vol_1x_ser_p1(const double *w, const double *dxv, const double *u, const double *f, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:   Cell-center coordinates.
  // dxv[NDIM]: Cell spacing.
  // u[NDIM]:   Advection velocity.
  // f:         Input function.
  // out:       Incremented output.
  const double rdx2 = 2.0/dxv[0]; 

  out[1] += 1.224744871391589*(f[1]*u[1]+f[0]*u[0])*rdx2; 

} 
