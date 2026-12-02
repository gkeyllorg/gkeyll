#include <gkyl_dg_diffusion_fluid_kernels.h>

GKYL_CU_DH double dg_diffusion_fluid_order2_surfy_2x_tensor_p2_constcoeff(const double *w, const double *dx, const double *coeff, const double *ql, const double *qc, const double *qr, double* GKYL_RESTRICT out) 
{
  // w[NDIM]: Cell-center coordinate.
  // dxv[NDIM]: Cell length.
  // coeff: Diffusion coefficient.
  // ql: Input field in the left cell.
  // qc: Input field in the center cell.
  // qr: Input field in the right cell.
  // out: Incremented output.

  const double Jfac = pow(2./dx[1],2.);

  out[0] += 0.0125*(53.665631459994955*coeff[1]*qr[5]+53.665631459994955*coeff[1]*ql[5]-107.33126291998991*coeff[1]*qc[5]-95.26279441628824*coeff[1]*qr[2]+95.26279441628824*coeff[1]*ql[2]+(75.0*qr[0]+75.0*ql[0]-150.0*qc[0])*coeff[1])*Jfac; 
  out[1] += 0.0125*(53.66563145999495*coeff[1]*qr[7]+53.66563145999495*coeff[1]*ql[7]-107.3312629199899*coeff[1]*qc[7]-95.26279441628824*coeff[1]*qr[3]+95.26279441628824*coeff[1]*ql[3]+75.0*coeff[1]*qr[1]+75.0*coeff[1]*ql[1]-150.0*coeff[1]*qc[1])*Jfac; 
  out[2] += 0.003125*(236.25198411865242*coeff[1]*qr[5]-236.25198411865242*coeff[1]*ql[5]-465.0*coeff[1]*qr[2]-465.0*coeff[1]*ql[2]-1710.0*coeff[1]*qc[2]+(381.051177665153*qr[0]-381.051177665153*ql[0])*coeff[1])*Jfac; 
  out[3] += 0.003125*(236.25198411865244*coeff[1]*qr[7]-236.25198411865244*coeff[1]*ql[7]-465.0*coeff[1]*qr[3]-465.0*coeff[1]*ql[3]-1710.0*coeff[1]*qc[3]+381.051177665153*coeff[1]*qr[1]-381.051177665153*coeff[1]*ql[1])*Jfac; 
  out[4] += 0.0125*(53.665631459994955*coeff[1]*qr[8]+53.665631459994955*coeff[1]*ql[8]-107.33126291998991*coeff[1]*qc[8]-95.26279441628826*coeff[1]*qr[6]+95.26279441628826*coeff[1]*ql[6]+75.0*coeff[1]*qr[4]+75.0*coeff[1]*ql[4]-150.0*coeff[1]*qc[4])*Jfac; 
  out[5] += -(0.015625*(9.0*coeff[1]*qr[5]+9.0*coeff[1]*ql[5]+402.0*coeff[1]*qc[5]+19.364916731037088*coeff[1]*qr[2]-19.364916731037088*coeff[1]*ql[2]+(-(26.832815729997478*qr[0])-26.832815729997478*ql[0]+53.665631459994955*qc[0])*coeff[1])*Jfac); 
  out[6] += 0.003125*(236.25198411865244*coeff[1]*qr[8]-236.25198411865244*coeff[1]*ql[8]-465.0*coeff[1]*qr[6]-465.0*coeff[1]*ql[6]-1710.0*coeff[1]*qc[6]+381.05117766515303*coeff[1]*qr[4]-381.05117766515303*coeff[1]*ql[4])*Jfac; 
  out[7] += -(0.015625*(9.0*coeff[1]*qr[7]+9.0*coeff[1]*ql[7]+402.0*coeff[1]*qc[7]+19.364916731037084*coeff[1]*qr[3]-19.364916731037084*coeff[1]*ql[3]-26.832815729997474*coeff[1]*qr[1]-26.832815729997474*coeff[1]*ql[1]+53.66563145999495*coeff[1]*qc[1])*Jfac); 
  out[8] += -(0.015625*(9.0*coeff[1]*qr[8]+9.0*coeff[1]*ql[8]+402.0*coeff[1]*qc[8]+19.364916731037084*coeff[1]*qr[6]-19.364916731037084*coeff[1]*ql[6]-26.832815729997478*coeff[1]*qr[4]-26.832815729997478*coeff[1]*ql[4]+53.665631459994955*coeff[1]*qc[4])*Jfac); 

  return 0.;

}

