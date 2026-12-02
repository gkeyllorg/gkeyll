#include <gkyl_vlasov_kernels.h> 
GKYL_CU_DH void vlasov_divide_Jv_2x1v_ser_p2(const double *jacob_vel_gauss, const double *Jf, double* GKYL_RESTRICT f_no_J) 
{ 
  // jacob_vel_gauss: Total velocity-space Jacobian at Gauss-Legendre quadrature points.
  //                  Piecewise constant in the cell for the C^0 linear map of the
  //                  Serendipity basis, so the division is exact coefficient-by-coefficient.
  // Jf:              Input distribution function (J*f).
  // f_no_J:          Output distribution function (f).
 
  const double jacob_vel_inv = 1.0/jacob_vel_gauss[0]; 
  f_no_J[0] = Jf[0]*jacob_vel_inv; 
  f_no_J[1] = Jf[1]*jacob_vel_inv; 
  f_no_J[2] = Jf[2]*jacob_vel_inv; 
  f_no_J[3] = Jf[3]*jacob_vel_inv; 
  f_no_J[4] = Jf[4]*jacob_vel_inv; 
  f_no_J[5] = Jf[5]*jacob_vel_inv; 
  f_no_J[6] = Jf[6]*jacob_vel_inv; 
  f_no_J[7] = Jf[7]*jacob_vel_inv; 
  f_no_J[8] = Jf[8]*jacob_vel_inv; 
  f_no_J[9] = Jf[9]*jacob_vel_inv; 
  f_no_J[10] = Jf[10]*jacob_vel_inv; 
  f_no_J[11] = Jf[11]*jacob_vel_inv; 
  f_no_J[12] = Jf[12]*jacob_vel_inv; 
  f_no_J[13] = Jf[13]*jacob_vel_inv; 
  f_no_J[14] = Jf[14]*jacob_vel_inv; 
  f_no_J[15] = Jf[15]*jacob_vel_inv; 
  f_no_J[16] = Jf[16]*jacob_vel_inv; 
  f_no_J[17] = Jf[17]*jacob_vel_inv; 
  f_no_J[18] = Jf[18]*jacob_vel_inv; 
  f_no_J[19] = Jf[19]*jacob_vel_inv; 
} 
