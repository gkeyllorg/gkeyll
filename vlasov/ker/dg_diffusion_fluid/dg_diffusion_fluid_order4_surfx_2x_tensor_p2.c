#include <gkyl_dg_diffusion_fluid_kernels.h>

GKYL_CU_DH double dg_diffusion_fluid_order4_surfx_2x_tensor_p2_constcoeff(const double *w, const double *dx, const double *coeff, const double *ql, const double *qc, const double *qr, double* GKYL_RESTRICT out) 
{
  // w[NDIM]: Cell-center coordinate.
  // dxv[NDIM]: Cell length.
  // coeff: Diffusion coefficient.
  // ql: Input field in the left cell.
  // qc: Input field in the center cell.
  // qr: Input field in the right cell.
  // out: Incremented output.

  const double Jfac = pow(2./dx[0],4.);

  out[0] += 0.0625*(107.33126291998991*coeff[0]*qr[4]+107.33126291998991*coeff[0]*ql[4]-214.66252583997982*coeff[0]*qc[4]-129.90381056766577*coeff[0]*qr[1]+129.90381056766577*coeff[0]*ql[1]+75.0*coeff[0]*qr[0]+75.0*coeff[0]*ql[0]-150.0*coeff[0]*qc[0])*Jfac; 
  out[1] += 0.03125*(290.4737509655563*coeff[0]*qr[4]-290.4737509655563*coeff[0]*ql[4]-405.0*coeff[0]*qr[1]-405.0*coeff[0]*ql[1]-990.0*coeff[0]*qc[1]+259.80762113533154*coeff[0]*qr[0]-259.80762113533154*coeff[0]*ql[0])*Jfac; 
  out[2] += 0.0625*(107.3312629199899*coeff[0]*qr[6]+107.3312629199899*coeff[0]*ql[6]-214.6625258399798*coeff[0]*qc[6]-129.90381056766577*coeff[0]*qr[3]+129.90381056766577*coeff[0]*ql[3]+75.0*coeff[0]*qr[2]+75.0*coeff[0]*ql[2]-150.0*coeff[0]*qc[2])*Jfac; 
  out[3] += 0.03125*(290.4737509655563*coeff[0]*qr[6]-290.4737509655563*coeff[0]*ql[6]-405.0*coeff[0]*qr[3]-405.0*coeff[0]*ql[3]-990.0*coeff[0]*qc[3]+259.80762113533154*coeff[0]*qr[2]-259.80762113533154*coeff[0]*ql[2])*Jfac; 
  out[4] += 0.03125*(21.0*coeff[0]*qr[4]+21.0*coeff[0]*ql[4]-1302.0*coeff[0]*qc[4]-151.04635050208924*coeff[0]*qr[1]+151.04635050208924*coeff[0]*ql[1]+134.1640786499874*coeff[0]*qr[0]+134.1640786499874*coeff[0]*ql[0]-268.3281572999748*coeff[0]*qc[0])*Jfac; 
  out[5] += 0.0625*(107.33126291998991*coeff[0]*qr[8]+107.33126291998991*coeff[0]*ql[8]-214.66252583997982*coeff[0]*qc[8]-129.90381056766583*coeff[0]*qr[7]+129.90381056766583*coeff[0]*ql[7]+75.0*coeff[0]*qr[5]+75.0*coeff[0]*ql[5]-150.0*coeff[0]*qc[5])*Jfac; 
  out[6] += 0.03125*(21.0*coeff[0]*qr[6]+21.0*coeff[0]*ql[6]-1302.0*coeff[0]*qc[6]-151.04635050208927*coeff[0]*qr[3]+151.04635050208927*coeff[0]*ql[3]+134.16407864998737*coeff[0]*qr[2]+134.16407864998737*coeff[0]*ql[2]-268.32815729997475*coeff[0]*qc[2])*Jfac; 
  out[7] += 0.03125*(290.4737509655563*coeff[0]*qr[8]-290.4737509655563*coeff[0]*ql[8]-405.0*coeff[0]*qr[7]-405.0*coeff[0]*ql[7]-990.0*coeff[0]*qc[7]+259.80762113533166*coeff[0]*qr[5]-259.80762113533166*coeff[0]*ql[5])*Jfac; 
  out[8] += 0.03125*(21.0*coeff[0]*qr[8]+21.0*coeff[0]*ql[8]-1302.0*coeff[0]*qc[8]-151.04635050208927*coeff[0]*qr[7]+151.04635050208927*coeff[0]*ql[7]+134.1640786499874*coeff[0]*qr[5]+134.1640786499874*coeff[0]*ql[5]-268.3281572999748*coeff[0]*qc[5])*Jfac; 

  return 0.;

}

