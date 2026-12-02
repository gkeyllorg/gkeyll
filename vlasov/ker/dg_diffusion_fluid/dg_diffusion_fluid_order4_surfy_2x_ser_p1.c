#include <gkyl_dg_diffusion_fluid_kernels.h>

GKYL_CU_DH double dg_diffusion_fluid_order4_surfy_2x_ser_p1_constcoeff(const double *w, const double *dx, const double *coeff, const double *ql, const double *qc, const double *qr, double* GKYL_RESTRICT out) 
{
  // w[NDIM]: Cell-center coordinate.
  // dxv[NDIM]: Cell length.
  // coeff: Diffusion coefficient.
  // ql: Input field in the left cell.
  // qc: Input field in the center cell.
  // qr: Input field in the right cell.
  // out: Incremented output.

  const double Jfac = pow(2./dx[1],4.);

  out[0] += -(0.0625*(25.980762113533157*coeff[1]*qr[2]-25.980762113533157*coeff[1]*ql[2]+(-(15.0*qr[0])-15.0*ql[0]+30.0*qc[0])*coeff[1])*Jfac); 
  out[1] += -(0.0625*(25.980762113533157*coeff[1]*qr[3]-25.980762113533157*coeff[1]*ql[3]-15.0*coeff[1]*qr[1]-15.0*coeff[1]*ql[1]+30.0*coeff[1]*qc[1])*Jfac); 
  out[2] += -(0.0625*(33.0*coeff[1]*qr[2]+33.0*coeff[1]*ql[2]+114.0*coeff[1]*qc[2]+(25.980762113533157*ql[0]-25.980762113533157*qr[0])*coeff[1])*Jfac); 
  out[3] += -(0.0625*(33.0*coeff[1]*qr[3]+33.0*coeff[1]*ql[3]+114.0*coeff[1]*qc[3]-25.980762113533157*coeff[1]*qr[1]+25.980762113533157*coeff[1]*ql[1])*Jfac); 

  return 0.;

}

