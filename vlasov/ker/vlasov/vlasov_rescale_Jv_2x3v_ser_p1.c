#include <gkyl_vlasov_kernels.h> 
GKYL_CU_DH void vlasov_rescale_Jv_2x3v_ser_p1(const double *jacob_vel_gauss, const double *f_no_J, double* GKYL_RESTRICT Jf) 
{ 
  // jacob_vel_gauss: Total velocity-space Jacobian at Gauss-Legendre quadrature points.
  //                  Piecewise constant in the cell for the C^0 linear map of the
  //                  Serendipity basis, so the rescaling is exact coefficient-by-coefficient.
  // f_no_J:          Input distribution function (f).
  // Jf:              Output distribution function (J*f).
 
  Jf[0] = f_no_J[0]*jacob_vel_gauss[0]; 
  Jf[1] = jacob_vel_gauss[0]*f_no_J[1]; 
  Jf[2] = jacob_vel_gauss[0]*f_no_J[2]; 
  Jf[3] = jacob_vel_gauss[0]*f_no_J[3]; 
  Jf[4] = jacob_vel_gauss[0]*f_no_J[4]; 
  Jf[5] = jacob_vel_gauss[0]*f_no_J[5]; 
  Jf[6] = jacob_vel_gauss[0]*f_no_J[6]; 
  Jf[7] = jacob_vel_gauss[0]*f_no_J[7]; 
  Jf[8] = jacob_vel_gauss[0]*f_no_J[8]; 
  Jf[9] = jacob_vel_gauss[0]*f_no_J[9]; 
  Jf[10] = jacob_vel_gauss[0]*f_no_J[10]; 
  Jf[11] = jacob_vel_gauss[0]*f_no_J[11]; 
  Jf[12] = jacob_vel_gauss[0]*f_no_J[12]; 
  Jf[13] = jacob_vel_gauss[0]*f_no_J[13]; 
  Jf[14] = jacob_vel_gauss[0]*f_no_J[14]; 
  Jf[15] = jacob_vel_gauss[0]*f_no_J[15]; 
  Jf[16] = jacob_vel_gauss[0]*f_no_J[16]; 
  Jf[17] = jacob_vel_gauss[0]*f_no_J[17]; 
  Jf[18] = jacob_vel_gauss[0]*f_no_J[18]; 
  Jf[19] = jacob_vel_gauss[0]*f_no_J[19]; 
  Jf[20] = jacob_vel_gauss[0]*f_no_J[20]; 
  Jf[21] = jacob_vel_gauss[0]*f_no_J[21]; 
  Jf[22] = jacob_vel_gauss[0]*f_no_J[22]; 
  Jf[23] = jacob_vel_gauss[0]*f_no_J[23]; 
  Jf[24] = jacob_vel_gauss[0]*f_no_J[24]; 
  Jf[25] = jacob_vel_gauss[0]*f_no_J[25]; 
  Jf[26] = jacob_vel_gauss[0]*f_no_J[26]; 
  Jf[27] = jacob_vel_gauss[0]*f_no_J[27]; 
  Jf[28] = jacob_vel_gauss[0]*f_no_J[28]; 
  Jf[29] = jacob_vel_gauss[0]*f_no_J[29]; 
  Jf[30] = jacob_vel_gauss[0]*f_no_J[30]; 
  Jf[31] = jacob_vel_gauss[0]*f_no_J[31]; 
  Jf[32] = jacob_vel_gauss[0]*f_no_J[32]; 
  Jf[33] = jacob_vel_gauss[0]*f_no_J[33]; 
  Jf[34] = jacob_vel_gauss[0]*f_no_J[34]; 
  Jf[35] = jacob_vel_gauss[0]*f_no_J[35]; 
  Jf[36] = jacob_vel_gauss[0]*f_no_J[36]; 
  Jf[37] = jacob_vel_gauss[0]*f_no_J[37]; 
  Jf[38] = jacob_vel_gauss[0]*f_no_J[38]; 
  Jf[39] = jacob_vel_gauss[0]*f_no_J[39]; 
  Jf[40] = jacob_vel_gauss[0]*f_no_J[40]; 
  Jf[41] = jacob_vel_gauss[0]*f_no_J[41]; 
  Jf[42] = jacob_vel_gauss[0]*f_no_J[42]; 
  Jf[43] = jacob_vel_gauss[0]*f_no_J[43]; 
  Jf[44] = jacob_vel_gauss[0]*f_no_J[44]; 
  Jf[45] = jacob_vel_gauss[0]*f_no_J[45]; 
  Jf[46] = jacob_vel_gauss[0]*f_no_J[46]; 
  Jf[47] = jacob_vel_gauss[0]*f_no_J[47]; 
  Jf[48] = jacob_vel_gauss[0]*f_no_J[48]; 
  Jf[49] = jacob_vel_gauss[0]*f_no_J[49]; 
  Jf[50] = jacob_vel_gauss[0]*f_no_J[50]; 
  Jf[51] = jacob_vel_gauss[0]*f_no_J[51]; 
  Jf[52] = jacob_vel_gauss[0]*f_no_J[52]; 
  Jf[53] = jacob_vel_gauss[0]*f_no_J[53]; 
  Jf[54] = jacob_vel_gauss[0]*f_no_J[54]; 
  Jf[55] = jacob_vel_gauss[0]*f_no_J[55]; 
  Jf[56] = jacob_vel_gauss[0]*f_no_J[56]; 
  Jf[57] = jacob_vel_gauss[0]*f_no_J[57]; 
  Jf[58] = jacob_vel_gauss[0]*f_no_J[58]; 
  Jf[59] = jacob_vel_gauss[0]*f_no_J[59]; 
  Jf[60] = jacob_vel_gauss[0]*f_no_J[60]; 
  Jf[61] = jacob_vel_gauss[0]*f_no_J[61]; 
  Jf[62] = jacob_vel_gauss[0]*f_no_J[62]; 
  Jf[63] = jacob_vel_gauss[0]*f_no_J[63]; 
  Jf[64] = jacob_vel_gauss[0]*f_no_J[64]; 
  Jf[65] = jacob_vel_gauss[0]*f_no_J[65]; 
  Jf[66] = jacob_vel_gauss[0]*f_no_J[66]; 
  Jf[67] = jacob_vel_gauss[0]*f_no_J[67]; 
  Jf[68] = jacob_vel_gauss[0]*f_no_J[68]; 
  Jf[69] = jacob_vel_gauss[0]*f_no_J[69]; 
  Jf[70] = jacob_vel_gauss[0]*f_no_J[70]; 
  Jf[71] = jacob_vel_gauss[0]*f_no_J[71]; 
  Jf[72] = jacob_vel_gauss[0]*f_no_J[72]; 
  Jf[73] = jacob_vel_gauss[0]*f_no_J[73]; 
  Jf[74] = jacob_vel_gauss[0]*f_no_J[74]; 
  Jf[75] = jacob_vel_gauss[0]*f_no_J[75]; 
  Jf[76] = jacob_vel_gauss[0]*f_no_J[76]; 
  Jf[77] = jacob_vel_gauss[0]*f_no_J[77]; 
  Jf[78] = jacob_vel_gauss[0]*f_no_J[78]; 
  Jf[79] = jacob_vel_gauss[0]*f_no_J[79]; 
} 
