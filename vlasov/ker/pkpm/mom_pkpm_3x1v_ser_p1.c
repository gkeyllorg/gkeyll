#include <gkyl_mom_pkpm_kernels.h> 
GKYL_CU_DH void mom_pkpm_constraint_3x1v_ser_p1(const double *w, const double *dxv, const int *idx, const double *vmap, double mass, const double *f, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:   Cell-center coordinates (computational). 
  // dxv[NDIM]: Cell spacing (computational). 
  // vmap:      Velocity map of the cell (linear: w = vmap[0]/sqrt(2) + sqrt(3/2) vmap[1] eta). 
  // mass:      Mass of the species (the moments are mass weighted). 
  // f:         Stored distributions [F, G, M0_perp, N_perp] (velocity-space Jacobian included). 
  // out:       Incremented moments. 
  const double volFact = dxv[3]/2.0; 
  const double wvpar = 0.7071067811865475*vmap[0], dvpar = 2.449489742783178*vmap[1]; 
  const double wvpar_sq = wvpar*wvpar, dvpar_sq = dvpar*dvpar; 

  const double *F_0 = &f[0]; 
  const double *G_1 = &f[24]; 
  const double *M0x = &f[48]; 
  const double *M0y = &f[72]; 
  const double *M0z = &f[96]; 
  out[0] += 1.4142135623730951*F_0[0]*mass*volFact; 
  out[1] += 1.4142135623730951*F_0[1]*mass*volFact; 
  out[2] += 1.4142135623730951*F_0[2]*mass*volFact; 
  out[3] += 1.4142135623730951*F_0[3]*mass*volFact; 
  out[4] += 1.4142135623730951*F_0[5]*mass*volFact; 
  out[5] += 1.4142135623730951*F_0[6]*mass*volFact; 
  out[6] += 1.4142135623730951*F_0[7]*mass*volFact; 
  out[7] += 1.4142135623730951*F_0[12]*mass*volFact; 
  out[8] += mass*volFact*(1.4142135623730951*F_0[0]*wvpar_sq+0.8164965809277261*F_0[4]*dvpar*wvpar+0.10540925533894596*F_0[11]*dvpar_sq+0.11785113019775789*F_0[0]*dvpar_sq); 
  out[9] += mass*volFact*(1.4142135623730951*F_0[1]*wvpar_sq+0.8164965809277261*F_0[8]*dvpar*wvpar+0.105409255338946*F_0[16]*dvpar_sq+0.11785113019775789*F_0[1]*dvpar_sq); 
  out[10] += mass*volFact*(1.4142135623730951*F_0[2]*wvpar_sq+0.8164965809277261*F_0[9]*dvpar*wvpar+0.105409255338946*F_0[17]*dvpar_sq+0.11785113019775789*F_0[2]*dvpar_sq); 
  out[11] += mass*volFact*(1.4142135623730951*F_0[3]*wvpar_sq+0.8164965809277261*F_0[10]*dvpar*wvpar+0.105409255338946*F_0[18]*dvpar_sq+0.11785113019775789*F_0[3]*dvpar_sq); 
  out[12] += mass*volFact*(1.4142135623730951*F_0[5]*wvpar_sq+0.8164965809277261*F_0[13]*dvpar*wvpar+0.10540925533894596*F_0[20]*dvpar_sq+0.11785113019775789*F_0[5]*dvpar_sq); 
  out[13] += mass*volFact*(1.4142135623730951*F_0[6]*wvpar_sq+0.8164965809277261*F_0[14]*dvpar*wvpar+0.10540925533894596*F_0[21]*dvpar_sq+0.11785113019775789*F_0[6]*dvpar_sq); 
  out[14] += mass*volFact*(1.4142135623730951*F_0[7]*wvpar_sq+0.8164965809277261*F_0[15]*dvpar*wvpar+0.10540925533894596*F_0[22]*dvpar_sq+0.11785113019775789*F_0[7]*dvpar_sq); 
  out[15] += mass*volFact*(1.4142135623730951*F_0[12]*wvpar_sq+0.8164965809277261*F_0[19]*dvpar*wvpar+0.105409255338946*F_0[23]*dvpar_sq+0.11785113019775789*F_0[12]*dvpar_sq); 
  out[16] += 1.4142135623730951*G_1[0]*mass*volFact; 
  out[17] += 1.4142135623730951*G_1[1]*mass*volFact; 
  out[18] += 1.4142135623730951*G_1[2]*mass*volFact; 
  out[19] += 1.4142135623730951*G_1[3]*mass*volFact; 
  out[20] += 1.4142135623730951*G_1[5]*mass*volFact; 
  out[21] += 1.4142135623730951*G_1[6]*mass*volFact; 
  out[22] += 1.4142135623730951*G_1[7]*mass*volFact; 
  out[23] += 1.4142135623730951*G_1[12]*mass*volFact; 
  out[24] += mass*volFact*(1.4142135623730951*F_0[0]*wvpar+0.408248290463863*F_0[4]*dvpar); 
  out[25] += mass*volFact*(1.4142135623730951*F_0[1]*wvpar+0.408248290463863*F_0[8]*dvpar); 
  out[26] += mass*volFact*(1.4142135623730951*F_0[2]*wvpar+0.408248290463863*F_0[9]*dvpar); 
  out[27] += mass*volFact*(1.4142135623730951*F_0[3]*wvpar+0.408248290463863*F_0[10]*dvpar); 
  out[28] += mass*volFact*(1.4142135623730951*F_0[5]*wvpar+0.408248290463863*F_0[13]*dvpar); 
  out[29] += mass*volFact*(1.4142135623730951*F_0[6]*wvpar+0.408248290463863*F_0[14]*dvpar); 
  out[30] += mass*volFact*(1.4142135623730951*F_0[7]*wvpar+0.408248290463863*F_0[15]*dvpar); 
  out[31] += mass*volFact*(1.4142135623730951*F_0[12]*wvpar+0.408248290463863*F_0[19]*dvpar); 
  out[32] += 1.4142135623730951*M0x[0]*mass*volFact; 
  out[33] += 1.4142135623730951*M0x[1]*mass*volFact; 
  out[34] += 1.4142135623730951*M0x[2]*mass*volFact; 
  out[35] += 1.4142135623730951*M0x[3]*mass*volFact; 
  out[36] += 1.4142135623730951*M0x[5]*mass*volFact; 
  out[37] += 1.4142135623730951*M0x[6]*mass*volFact; 
  out[38] += 1.4142135623730951*M0x[7]*mass*volFact; 
  out[39] += 1.4142135623730951*M0x[12]*mass*volFact; 
  out[40] += 1.4142135623730951*M0y[0]*mass*volFact; 
  out[41] += 1.4142135623730951*M0y[1]*mass*volFact; 
  out[42] += 1.4142135623730951*M0y[2]*mass*volFact; 
  out[43] += 1.4142135623730951*M0y[3]*mass*volFact; 
  out[44] += 1.4142135623730951*M0y[5]*mass*volFact; 
  out[45] += 1.4142135623730951*M0y[6]*mass*volFact; 
  out[46] += 1.4142135623730951*M0y[7]*mass*volFact; 
  out[47] += 1.4142135623730951*M0y[12]*mass*volFact; 
  out[48] += 1.4142135623730951*M0z[0]*mass*volFact; 
  out[49] += 1.4142135623730951*M0z[1]*mass*volFact; 
  out[50] += 1.4142135623730951*M0z[2]*mass*volFact; 
  out[51] += 1.4142135623730951*M0z[3]*mass*volFact; 
  out[52] += 1.4142135623730951*M0z[5]*mass*volFact; 
  out[53] += 1.4142135623730951*M0z[6]*mass*volFact; 
  out[54] += 1.4142135623730951*M0z[7]*mass*volFact; 
  out[55] += 1.4142135623730951*M0z[12]*mass*volFact; 
} 
GKYL_CU_DH void mom_pkpm_update_3x1v_ser_p1(const double *w, const double *dxv, const int *idx, const double *vmap, double mass, const double *f, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:   Cell-center coordinates (computational). 
  // dxv[NDIM]: Cell spacing (computational). 
  // vmap:      Velocity map of the cell (linear: w = vmap[0]/sqrt(2) + sqrt(3/2) vmap[1] eta). 
  // mass:      Mass of the species (the moments are mass weighted). 
  // f:         Stored distributions [F, G, M0_perp, N_perp] (velocity-space Jacobian included). 
  // out:       Incremented moments. 
  const double volFact = dxv[3]/2.0; 
  const double wvpar = 0.7071067811865475*vmap[0], dvpar = 2.449489742783178*vmap[1]; 
  const double wvpar_sq = wvpar*wvpar, dvpar_sq = dvpar*dvpar; 
  const double wvpar_cu = wvpar*wvpar*wvpar, dvpar_cu = dvpar*dvpar*dvpar; 

  const double *F_0 = &f[0]; 
  const double *G_1 = &f[24]; 
  const double *M0x = &f[48]; 
  const double *M0y = &f[72]; 
  const double *M0z = &f[96]; 
  const double *Nx = &f[120]; 
  const double *Ny = &f[144]; 
  const double *Nz = &f[168]; 
  out[0] += 1.4142135623730951*F_0[0]*mass*volFact; 
  out[1] += 1.4142135623730951*F_0[1]*mass*volFact; 
  out[2] += 1.4142135623730951*F_0[2]*mass*volFact; 
  out[3] += 1.4142135623730951*F_0[3]*mass*volFact; 
  out[4] += 1.4142135623730951*F_0[5]*mass*volFact; 
  out[5] += 1.4142135623730951*F_0[6]*mass*volFact; 
  out[6] += 1.4142135623730951*F_0[7]*mass*volFact; 
  out[7] += 1.4142135623730951*F_0[12]*mass*volFact; 
  out[8] += mass*volFact*(1.4142135623730951*F_0[0]*wvpar_sq+0.8164965809277261*F_0[4]*dvpar*wvpar+0.10540925533894596*F_0[11]*dvpar_sq+0.11785113019775789*F_0[0]*dvpar_sq); 
  out[9] += mass*volFact*(1.4142135623730951*F_0[1]*wvpar_sq+0.8164965809277261*F_0[8]*dvpar*wvpar+0.105409255338946*F_0[16]*dvpar_sq+0.11785113019775789*F_0[1]*dvpar_sq); 
  out[10] += mass*volFact*(1.4142135623730951*F_0[2]*wvpar_sq+0.8164965809277261*F_0[9]*dvpar*wvpar+0.105409255338946*F_0[17]*dvpar_sq+0.11785113019775789*F_0[2]*dvpar_sq); 
  out[11] += mass*volFact*(1.4142135623730951*F_0[3]*wvpar_sq+0.8164965809277261*F_0[10]*dvpar*wvpar+0.105409255338946*F_0[18]*dvpar_sq+0.11785113019775789*F_0[3]*dvpar_sq); 
  out[12] += mass*volFact*(1.4142135623730951*F_0[5]*wvpar_sq+0.8164965809277261*F_0[13]*dvpar*wvpar+0.10540925533894596*F_0[20]*dvpar_sq+0.11785113019775789*F_0[5]*dvpar_sq); 
  out[13] += mass*volFact*(1.4142135623730951*F_0[6]*wvpar_sq+0.8164965809277261*F_0[14]*dvpar*wvpar+0.10540925533894596*F_0[21]*dvpar_sq+0.11785113019775789*F_0[6]*dvpar_sq); 
  out[14] += mass*volFact*(1.4142135623730951*F_0[7]*wvpar_sq+0.8164965809277261*F_0[15]*dvpar*wvpar+0.10540925533894596*F_0[22]*dvpar_sq+0.11785113019775789*F_0[7]*dvpar_sq); 
  out[15] += mass*volFact*(1.4142135623730951*F_0[12]*wvpar_sq+0.8164965809277261*F_0[19]*dvpar*wvpar+0.105409255338946*F_0[23]*dvpar_sq+0.11785113019775789*F_0[12]*dvpar_sq); 
  out[16] += 1.4142135623730951*G_1[0]*mass*volFact; 
  out[17] += 1.4142135623730951*G_1[1]*mass*volFact; 
  out[18] += 1.4142135623730951*G_1[2]*mass*volFact; 
  out[19] += 1.4142135623730951*G_1[3]*mass*volFact; 
  out[20] += 1.4142135623730951*G_1[5]*mass*volFact; 
  out[21] += 1.4142135623730951*G_1[6]*mass*volFact; 
  out[22] += 1.4142135623730951*G_1[7]*mass*volFact; 
  out[23] += 1.4142135623730951*G_1[12]*mass*volFact; 
  out[24] += mass*volFact*(1.4142135623730951*F_0[0]*wvpar+0.408248290463863*F_0[4]*dvpar); 
  out[25] += mass*volFact*(1.4142135623730951*F_0[1]*wvpar+0.408248290463863*F_0[8]*dvpar); 
  out[26] += mass*volFact*(1.4142135623730951*F_0[2]*wvpar+0.408248290463863*F_0[9]*dvpar); 
  out[27] += mass*volFact*(1.4142135623730951*F_0[3]*wvpar+0.408248290463863*F_0[10]*dvpar); 
  out[28] += mass*volFact*(1.4142135623730951*F_0[5]*wvpar+0.408248290463863*F_0[13]*dvpar); 
  out[29] += mass*volFact*(1.4142135623730951*F_0[6]*wvpar+0.408248290463863*F_0[14]*dvpar); 
  out[30] += mass*volFact*(1.4142135623730951*F_0[7]*wvpar+0.408248290463863*F_0[15]*dvpar); 
  out[31] += mass*volFact*(1.4142135623730951*F_0[12]*wvpar+0.408248290463863*F_0[19]*dvpar); 
  out[32] += 1.4142135623730951*M0x[0]*mass*volFact; 
  out[33] += 1.4142135623730951*M0x[1]*mass*volFact; 
  out[34] += 1.4142135623730951*M0x[2]*mass*volFact; 
  out[35] += 1.4142135623730951*M0x[3]*mass*volFact; 
  out[36] += 1.4142135623730951*M0x[5]*mass*volFact; 
  out[37] += 1.4142135623730951*M0x[6]*mass*volFact; 
  out[38] += 1.4142135623730951*M0x[7]*mass*volFact; 
  out[39] += 1.4142135623730951*M0x[12]*mass*volFact; 
  out[40] += 1.4142135623730951*M0y[0]*mass*volFact; 
  out[41] += 1.4142135623730951*M0y[1]*mass*volFact; 
  out[42] += 1.4142135623730951*M0y[2]*mass*volFact; 
  out[43] += 1.4142135623730951*M0y[3]*mass*volFact; 
  out[44] += 1.4142135623730951*M0y[5]*mass*volFact; 
  out[45] += 1.4142135623730951*M0y[6]*mass*volFact; 
  out[46] += 1.4142135623730951*M0y[7]*mass*volFact; 
  out[47] += 1.4142135623730951*M0y[12]*mass*volFact; 
  out[48] += 1.4142135623730951*M0z[0]*mass*volFact; 
  out[49] += 1.4142135623730951*M0z[1]*mass*volFact; 
  out[50] += 1.4142135623730951*M0z[2]*mass*volFact; 
  out[51] += 1.4142135623730951*M0z[3]*mass*volFact; 
  out[52] += 1.4142135623730951*M0z[5]*mass*volFact; 
  out[53] += 1.4142135623730951*M0z[6]*mass*volFact; 
  out[54] += 1.4142135623730951*M0z[7]*mass*volFact; 
  out[55] += 1.4142135623730951*M0z[12]*mass*volFact; 
  out[56] += mass*volFact*(1.224744871391589*F_0[4]*dvpar*wvpar_sq+1.4142135623730951*F_0[0]*wvpar_cu+0.3162277660168379*F_0[11]*dvpar_sq*wvpar+0.3535533905932737*F_0[0]*dvpar_sq*wvpar+0.06123724356957942*F_0[4]*dvpar_cu); 
  out[57] += mass*volFact*(1.224744871391589*F_0[8]*dvpar*wvpar_sq+1.4142135623730951*F_0[1]*wvpar_cu+0.31622776601683794*F_0[16]*dvpar_sq*wvpar+0.3535533905932737*F_0[1]*dvpar_sq*wvpar+0.06123724356957942*F_0[8]*dvpar_cu); 
  out[58] += mass*volFact*(1.224744871391589*F_0[9]*dvpar*wvpar_sq+1.4142135623730951*F_0[2]*wvpar_cu+0.31622776601683794*F_0[17]*dvpar_sq*wvpar+0.3535533905932737*F_0[2]*dvpar_sq*wvpar+0.06123724356957942*F_0[9]*dvpar_cu); 
  out[59] += mass*volFact*(1.224744871391589*F_0[10]*dvpar*wvpar_sq+1.4142135623730951*F_0[3]*wvpar_cu+0.31622776601683794*F_0[18]*dvpar_sq*wvpar+0.3535533905932737*F_0[3]*dvpar_sq*wvpar+0.06123724356957942*F_0[10]*dvpar_cu); 
  out[60] += mass*volFact*(1.224744871391589*F_0[13]*dvpar*wvpar_sq+1.4142135623730951*F_0[5]*wvpar_cu+0.3162277660168379*F_0[20]*dvpar_sq*wvpar+0.3535533905932737*F_0[5]*dvpar_sq*wvpar+0.06123724356957942*F_0[13]*dvpar_cu); 
  out[61] += mass*volFact*(1.224744871391589*F_0[14]*dvpar*wvpar_sq+1.4142135623730951*F_0[6]*wvpar_cu+0.3162277660168379*F_0[21]*dvpar_sq*wvpar+0.3535533905932737*F_0[6]*dvpar_sq*wvpar+0.06123724356957942*F_0[14]*dvpar_cu); 
  out[62] += mass*volFact*(1.224744871391589*F_0[15]*dvpar*wvpar_sq+1.4142135623730951*F_0[7]*wvpar_cu+0.3162277660168379*F_0[22]*dvpar_sq*wvpar+0.3535533905932737*F_0[7]*dvpar_sq*wvpar+0.06123724356957942*F_0[15]*dvpar_cu); 
  out[63] += mass*volFact*(1.224744871391589*F_0[19]*dvpar*wvpar_sq+1.4142135623730951*F_0[12]*wvpar_cu+0.31622776601683794*F_0[23]*dvpar_sq*wvpar+0.3535533905932737*F_0[12]*dvpar_sq*wvpar+0.06123724356957942*F_0[19]*dvpar_cu); 
  out[64] += mass*volFact*(1.4142135623730951*G_1[0]*wvpar+0.408248290463863*G_1[4]*dvpar); 
  out[65] += mass*volFact*(1.4142135623730951*G_1[1]*wvpar+0.408248290463863*G_1[8]*dvpar); 
  out[66] += mass*volFact*(1.4142135623730951*G_1[2]*wvpar+0.408248290463863*G_1[9]*dvpar); 
  out[67] += mass*volFact*(1.4142135623730951*G_1[3]*wvpar+0.408248290463863*G_1[10]*dvpar); 
  out[68] += mass*volFact*(1.4142135623730951*G_1[5]*wvpar+0.408248290463863*G_1[13]*dvpar); 
  out[69] += mass*volFact*(1.4142135623730951*G_1[6]*wvpar+0.408248290463863*G_1[14]*dvpar); 
  out[70] += mass*volFact*(1.4142135623730951*G_1[7]*wvpar+0.408248290463863*G_1[15]*dvpar); 
  out[71] += mass*volFact*(1.4142135623730951*G_1[12]*wvpar+0.408248290463863*G_1[19]*dvpar); 
  out[72] += mass*volFact*(1.4142135623730951*M0x[0]*wvpar+0.408248290463863*M0x[4]*dvpar); 
  out[73] += mass*volFact*(1.4142135623730951*M0x[1]*wvpar+0.408248290463863*M0x[8]*dvpar); 
  out[74] += mass*volFact*(1.4142135623730951*M0x[2]*wvpar+0.408248290463863*M0x[9]*dvpar); 
  out[75] += mass*volFact*(1.4142135623730951*M0x[3]*wvpar+0.408248290463863*M0x[10]*dvpar); 
  out[76] += mass*volFact*(1.4142135623730951*M0x[5]*wvpar+0.408248290463863*M0x[13]*dvpar); 
  out[77] += mass*volFact*(1.4142135623730951*M0x[6]*wvpar+0.408248290463863*M0x[14]*dvpar); 
  out[78] += mass*volFact*(1.4142135623730951*M0x[7]*wvpar+0.408248290463863*M0x[15]*dvpar); 
  out[79] += mass*volFact*(1.4142135623730951*M0x[12]*wvpar+0.408248290463863*M0x[19]*dvpar); 
  out[80] += mass*volFact*(1.4142135623730951*M0y[0]*wvpar+0.408248290463863*M0y[4]*dvpar); 
  out[81] += mass*volFact*(1.4142135623730951*M0y[1]*wvpar+0.408248290463863*M0y[8]*dvpar); 
  out[82] += mass*volFact*(1.4142135623730951*M0y[2]*wvpar+0.408248290463863*M0y[9]*dvpar); 
  out[83] += mass*volFact*(1.4142135623730951*M0y[3]*wvpar+0.408248290463863*M0y[10]*dvpar); 
  out[84] += mass*volFact*(1.4142135623730951*M0y[5]*wvpar+0.408248290463863*M0y[13]*dvpar); 
  out[85] += mass*volFact*(1.4142135623730951*M0y[6]*wvpar+0.408248290463863*M0y[14]*dvpar); 
  out[86] += mass*volFact*(1.4142135623730951*M0y[7]*wvpar+0.408248290463863*M0y[15]*dvpar); 
  out[87] += mass*volFact*(1.4142135623730951*M0y[12]*wvpar+0.408248290463863*M0y[19]*dvpar); 
  out[88] += mass*volFact*(1.4142135623730951*M0z[0]*wvpar+0.408248290463863*M0z[4]*dvpar); 
  out[89] += mass*volFact*(1.4142135623730951*M0z[1]*wvpar+0.408248290463863*M0z[8]*dvpar); 
  out[90] += mass*volFact*(1.4142135623730951*M0z[2]*wvpar+0.408248290463863*M0z[9]*dvpar); 
  out[91] += mass*volFact*(1.4142135623730951*M0z[3]*wvpar+0.408248290463863*M0z[10]*dvpar); 
  out[92] += mass*volFact*(1.4142135623730951*M0z[5]*wvpar+0.408248290463863*M0z[13]*dvpar); 
  out[93] += mass*volFact*(1.4142135623730951*M0z[6]*wvpar+0.408248290463863*M0z[14]*dvpar); 
  out[94] += mass*volFact*(1.4142135623730951*M0z[7]*wvpar+0.408248290463863*M0z[15]*dvpar); 
  out[95] += mass*volFact*(1.4142135623730951*M0z[12]*wvpar+0.408248290463863*M0z[19]*dvpar); 
  out[96] += mass*volFact*(0.7071067811865475*M0x[0]*wvpar_sq+0.408248290463863*M0x[4]*dvpar*wvpar+0.052704627669472974*M0x[11]*dvpar_sq+0.05892556509887893*M0x[0]*dvpar_sq+1.4142135623730951*Nx[0]); 
  out[97] += mass*volFact*(0.7071067811865475*M0x[1]*wvpar_sq+0.408248290463863*M0x[8]*dvpar*wvpar+0.052704627669472995*M0x[16]*dvpar_sq+0.05892556509887893*M0x[1]*dvpar_sq+1.4142135623730951*Nx[1]); 
  out[98] += mass*volFact*(0.7071067811865475*M0x[2]*wvpar_sq+0.408248290463863*M0x[9]*dvpar*wvpar+0.052704627669472995*M0x[17]*dvpar_sq+0.05892556509887893*M0x[2]*dvpar_sq+1.4142135623730951*Nx[2]); 
  out[99] += mass*volFact*(0.7071067811865475*M0x[3]*wvpar_sq+0.408248290463863*M0x[10]*dvpar*wvpar+0.052704627669472995*M0x[18]*dvpar_sq+0.05892556509887893*M0x[3]*dvpar_sq+1.4142135623730951*Nx[3]); 
  out[100] += mass*volFact*(0.7071067811865475*M0x[5]*wvpar_sq+0.408248290463863*M0x[13]*dvpar*wvpar+0.052704627669472974*M0x[20]*dvpar_sq+0.05892556509887893*M0x[5]*dvpar_sq+1.4142135623730951*Nx[5]); 
  out[101] += mass*volFact*(0.7071067811865475*M0x[6]*wvpar_sq+0.408248290463863*M0x[14]*dvpar*wvpar+0.052704627669472974*M0x[21]*dvpar_sq+0.05892556509887893*M0x[6]*dvpar_sq+1.4142135623730951*Nx[6]); 
  out[102] += mass*volFact*(0.7071067811865475*M0x[7]*wvpar_sq+0.408248290463863*M0x[15]*dvpar*wvpar+0.052704627669472974*M0x[22]*dvpar_sq+0.05892556509887893*M0x[7]*dvpar_sq+1.4142135623730951*Nx[7]); 
  out[103] += mass*volFact*(0.7071067811865475*M0x[12]*wvpar_sq+0.408248290463863*M0x[19]*dvpar*wvpar+0.052704627669472995*M0x[23]*dvpar_sq+0.05892556509887893*M0x[12]*dvpar_sq+1.4142135623730951*Nx[12]); 
  out[104] += mass*volFact*(0.7071067811865475*M0y[0]*wvpar_sq+0.408248290463863*M0y[4]*dvpar*wvpar+0.052704627669472974*M0y[11]*dvpar_sq+0.05892556509887893*M0y[0]*dvpar_sq+1.4142135623730951*Ny[0]); 
  out[105] += mass*volFact*(0.7071067811865475*M0y[1]*wvpar_sq+0.408248290463863*M0y[8]*dvpar*wvpar+0.052704627669472995*M0y[16]*dvpar_sq+0.05892556509887893*M0y[1]*dvpar_sq+1.4142135623730951*Ny[1]); 
  out[106] += mass*volFact*(0.7071067811865475*M0y[2]*wvpar_sq+0.408248290463863*M0y[9]*dvpar*wvpar+0.052704627669472995*M0y[17]*dvpar_sq+0.05892556509887893*M0y[2]*dvpar_sq+1.4142135623730951*Ny[2]); 
  out[107] += mass*volFact*(0.7071067811865475*M0y[3]*wvpar_sq+0.408248290463863*M0y[10]*dvpar*wvpar+0.052704627669472995*M0y[18]*dvpar_sq+0.05892556509887893*M0y[3]*dvpar_sq+1.4142135623730951*Ny[3]); 
  out[108] += mass*volFact*(0.7071067811865475*M0y[5]*wvpar_sq+0.408248290463863*M0y[13]*dvpar*wvpar+0.052704627669472974*M0y[20]*dvpar_sq+0.05892556509887893*M0y[5]*dvpar_sq+1.4142135623730951*Ny[5]); 
  out[109] += mass*volFact*(0.7071067811865475*M0y[6]*wvpar_sq+0.408248290463863*M0y[14]*dvpar*wvpar+0.052704627669472974*M0y[21]*dvpar_sq+0.05892556509887893*M0y[6]*dvpar_sq+1.4142135623730951*Ny[6]); 
  out[110] += mass*volFact*(0.7071067811865475*M0y[7]*wvpar_sq+0.408248290463863*M0y[15]*dvpar*wvpar+0.052704627669472974*M0y[22]*dvpar_sq+0.05892556509887893*M0y[7]*dvpar_sq+1.4142135623730951*Ny[7]); 
  out[111] += mass*volFact*(0.7071067811865475*M0y[12]*wvpar_sq+0.408248290463863*M0y[19]*dvpar*wvpar+0.052704627669472995*M0y[23]*dvpar_sq+0.05892556509887893*M0y[12]*dvpar_sq+1.4142135623730951*Ny[12]); 
  out[112] += mass*volFact*(0.7071067811865475*M0z[0]*wvpar_sq+0.408248290463863*M0z[4]*dvpar*wvpar+0.052704627669472974*M0z[11]*dvpar_sq+0.05892556509887893*M0z[0]*dvpar_sq+1.4142135623730951*Nz[0]); 
  out[113] += mass*volFact*(0.7071067811865475*M0z[1]*wvpar_sq+0.408248290463863*M0z[8]*dvpar*wvpar+0.052704627669472995*M0z[16]*dvpar_sq+0.05892556509887893*M0z[1]*dvpar_sq+1.4142135623730951*Nz[1]); 
  out[114] += mass*volFact*(0.7071067811865475*M0z[2]*wvpar_sq+0.408248290463863*M0z[9]*dvpar*wvpar+0.052704627669472995*M0z[17]*dvpar_sq+0.05892556509887893*M0z[2]*dvpar_sq+1.4142135623730951*Nz[2]); 
  out[115] += mass*volFact*(0.7071067811865475*M0z[3]*wvpar_sq+0.408248290463863*M0z[10]*dvpar*wvpar+0.052704627669472995*M0z[18]*dvpar_sq+0.05892556509887893*M0z[3]*dvpar_sq+1.4142135623730951*Nz[3]); 
  out[116] += mass*volFact*(0.7071067811865475*M0z[5]*wvpar_sq+0.408248290463863*M0z[13]*dvpar*wvpar+0.052704627669472974*M0z[20]*dvpar_sq+0.05892556509887893*M0z[5]*dvpar_sq+1.4142135623730951*Nz[5]); 
  out[117] += mass*volFact*(0.7071067811865475*M0z[6]*wvpar_sq+0.408248290463863*M0z[14]*dvpar*wvpar+0.052704627669472974*M0z[21]*dvpar_sq+0.05892556509887893*M0z[6]*dvpar_sq+1.4142135623730951*Nz[6]); 
  out[118] += mass*volFact*(0.7071067811865475*M0z[7]*wvpar_sq+0.408248290463863*M0z[15]*dvpar*wvpar+0.052704627669472974*M0z[22]*dvpar_sq+0.05892556509887893*M0z[7]*dvpar_sq+1.4142135623730951*Nz[7]); 
  out[119] += mass*volFact*(0.7071067811865475*M0z[12]*wvpar_sq+0.408248290463863*M0z[19]*dvpar*wvpar+0.052704627669472995*M0z[23]*dvpar_sq+0.05892556509887893*M0z[12]*dvpar_sq+1.4142135623730951*Nz[12]); 
} 
GKYL_CU_DH void mom_pkpm_diag_3x1v_ser_p1(const double *w, const double *dxv, const int *idx, const double *vmap, double mass, const double *f, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:   Cell-center coordinates (computational). 
  // dxv[NDIM]: Cell spacing (computational). 
  // vmap:      Velocity map of the cell (linear: w = vmap[0]/sqrt(2) + sqrt(3/2) vmap[1] eta). 
  // mass:      Mass of the species (the moments are mass weighted). 
  // f:         Stored distributions [F, G, M0_perp, N_perp] (velocity-space Jacobian included). 
  // out:       Incremented moments. 
  const double volFact = dxv[3]/2.0; 
  const double wvpar = 0.7071067811865475*vmap[0], dvpar = 2.449489742783178*vmap[1]; 
  const double wvpar_sq = wvpar*wvpar, dvpar_sq = dvpar*dvpar; 
  const double wvpar_cu = wvpar*wvpar*wvpar, dvpar_cu = dvpar*dvpar*dvpar; 
  const double wvpar_qu = wvpar*wvpar*wvpar*wvpar, dvpar_qu = dvpar*dvpar*dvpar*dvpar; 

  const double *F_0 = &f[0]; 
  const double *G_1 = &f[24]; 
  out[0] += 1.4142135623730951*F_0[0]*mass*volFact; 
  out[1] += 1.4142135623730951*F_0[1]*mass*volFact; 
  out[2] += 1.4142135623730951*F_0[2]*mass*volFact; 
  out[3] += 1.4142135623730951*F_0[3]*mass*volFact; 
  out[4] += 1.4142135623730951*F_0[5]*mass*volFact; 
  out[5] += 1.4142135623730951*F_0[6]*mass*volFact; 
  out[6] += 1.4142135623730951*F_0[7]*mass*volFact; 
  out[7] += 1.4142135623730951*F_0[12]*mass*volFact; 
  out[8] += mass*volFact*(1.4142135623730951*F_0[0]*wvpar+0.408248290463863*F_0[4]*dvpar); 
  out[9] += mass*volFact*(1.4142135623730951*F_0[1]*wvpar+0.408248290463863*F_0[8]*dvpar); 
  out[10] += mass*volFact*(1.4142135623730951*F_0[2]*wvpar+0.408248290463863*F_0[9]*dvpar); 
  out[11] += mass*volFact*(1.4142135623730951*F_0[3]*wvpar+0.408248290463863*F_0[10]*dvpar); 
  out[12] += mass*volFact*(1.4142135623730951*F_0[5]*wvpar+0.408248290463863*F_0[13]*dvpar); 
  out[13] += mass*volFact*(1.4142135623730951*F_0[6]*wvpar+0.408248290463863*F_0[14]*dvpar); 
  out[14] += mass*volFact*(1.4142135623730951*F_0[7]*wvpar+0.408248290463863*F_0[15]*dvpar); 
  out[15] += mass*volFact*(1.4142135623730951*F_0[12]*wvpar+0.408248290463863*F_0[19]*dvpar); 
  out[16] += mass*volFact*(1.4142135623730951*F_0[0]*wvpar_sq+0.8164965809277261*F_0[4]*dvpar*wvpar+0.10540925533894596*F_0[11]*dvpar_sq+0.11785113019775789*F_0[0]*dvpar_sq); 
  out[17] += mass*volFact*(1.4142135623730951*F_0[1]*wvpar_sq+0.8164965809277261*F_0[8]*dvpar*wvpar+0.105409255338946*F_0[16]*dvpar_sq+0.11785113019775789*F_0[1]*dvpar_sq); 
  out[18] += mass*volFact*(1.4142135623730951*F_0[2]*wvpar_sq+0.8164965809277261*F_0[9]*dvpar*wvpar+0.105409255338946*F_0[17]*dvpar_sq+0.11785113019775789*F_0[2]*dvpar_sq); 
  out[19] += mass*volFact*(1.4142135623730951*F_0[3]*wvpar_sq+0.8164965809277261*F_0[10]*dvpar*wvpar+0.105409255338946*F_0[18]*dvpar_sq+0.11785113019775789*F_0[3]*dvpar_sq); 
  out[20] += mass*volFact*(1.4142135623730951*F_0[5]*wvpar_sq+0.8164965809277261*F_0[13]*dvpar*wvpar+0.10540925533894596*F_0[20]*dvpar_sq+0.11785113019775789*F_0[5]*dvpar_sq); 
  out[21] += mass*volFact*(1.4142135623730951*F_0[6]*wvpar_sq+0.8164965809277261*F_0[14]*dvpar*wvpar+0.10540925533894596*F_0[21]*dvpar_sq+0.11785113019775789*F_0[6]*dvpar_sq); 
  out[22] += mass*volFact*(1.4142135623730951*F_0[7]*wvpar_sq+0.8164965809277261*F_0[15]*dvpar*wvpar+0.10540925533894596*F_0[22]*dvpar_sq+0.11785113019775789*F_0[7]*dvpar_sq); 
  out[23] += mass*volFact*(1.4142135623730951*F_0[12]*wvpar_sq+0.8164965809277261*F_0[19]*dvpar*wvpar+0.105409255338946*F_0[23]*dvpar_sq+0.11785113019775789*F_0[12]*dvpar_sq); 
  out[24] += 1.4142135623730951*G_1[0]*mass*volFact; 
  out[25] += 1.4142135623730951*G_1[1]*mass*volFact; 
  out[26] += 1.4142135623730951*G_1[2]*mass*volFact; 
  out[27] += 1.4142135623730951*G_1[3]*mass*volFact; 
  out[28] += 1.4142135623730951*G_1[5]*mass*volFact; 
  out[29] += 1.4142135623730951*G_1[6]*mass*volFact; 
  out[30] += 1.4142135623730951*G_1[7]*mass*volFact; 
  out[31] += 1.4142135623730951*G_1[12]*mass*volFact; 
  out[32] += mass*volFact*(1.224744871391589*F_0[4]*dvpar*wvpar_sq+1.4142135623730951*F_0[0]*wvpar_cu+0.3162277660168379*F_0[11]*dvpar_sq*wvpar+0.3535533905932737*F_0[0]*dvpar_sq*wvpar+0.06123724356957942*F_0[4]*dvpar_cu); 
  out[33] += mass*volFact*(1.224744871391589*F_0[8]*dvpar*wvpar_sq+1.4142135623730951*F_0[1]*wvpar_cu+0.31622776601683794*F_0[16]*dvpar_sq*wvpar+0.3535533905932737*F_0[1]*dvpar_sq*wvpar+0.06123724356957942*F_0[8]*dvpar_cu); 
  out[34] += mass*volFact*(1.224744871391589*F_0[9]*dvpar*wvpar_sq+1.4142135623730951*F_0[2]*wvpar_cu+0.31622776601683794*F_0[17]*dvpar_sq*wvpar+0.3535533905932737*F_0[2]*dvpar_sq*wvpar+0.06123724356957942*F_0[9]*dvpar_cu); 
  out[35] += mass*volFact*(1.224744871391589*F_0[10]*dvpar*wvpar_sq+1.4142135623730951*F_0[3]*wvpar_cu+0.31622776601683794*F_0[18]*dvpar_sq*wvpar+0.3535533905932737*F_0[3]*dvpar_sq*wvpar+0.06123724356957942*F_0[10]*dvpar_cu); 
  out[36] += mass*volFact*(1.224744871391589*F_0[13]*dvpar*wvpar_sq+1.4142135623730951*F_0[5]*wvpar_cu+0.3162277660168379*F_0[20]*dvpar_sq*wvpar+0.3535533905932737*F_0[5]*dvpar_sq*wvpar+0.06123724356957942*F_0[13]*dvpar_cu); 
  out[37] += mass*volFact*(1.224744871391589*F_0[14]*dvpar*wvpar_sq+1.4142135623730951*F_0[6]*wvpar_cu+0.3162277660168379*F_0[21]*dvpar_sq*wvpar+0.3535533905932737*F_0[6]*dvpar_sq*wvpar+0.06123724356957942*F_0[14]*dvpar_cu); 
  out[38] += mass*volFact*(1.224744871391589*F_0[15]*dvpar*wvpar_sq+1.4142135623730951*F_0[7]*wvpar_cu+0.3162277660168379*F_0[22]*dvpar_sq*wvpar+0.3535533905932737*F_0[7]*dvpar_sq*wvpar+0.06123724356957942*F_0[15]*dvpar_cu); 
  out[39] += mass*volFact*(1.224744871391589*F_0[19]*dvpar*wvpar_sq+1.4142135623730951*F_0[12]*wvpar_cu+0.31622776601683794*F_0[23]*dvpar_sq*wvpar+0.3535533905932737*F_0[12]*dvpar_sq*wvpar+0.06123724356957942*F_0[19]*dvpar_cu); 
  out[40] += mass*volFact*(1.4142135623730951*G_1[0]*wvpar+0.408248290463863*G_1[4]*dvpar); 
  out[41] += mass*volFact*(1.4142135623730951*G_1[1]*wvpar+0.408248290463863*G_1[8]*dvpar); 
  out[42] += mass*volFact*(1.4142135623730951*G_1[2]*wvpar+0.408248290463863*G_1[9]*dvpar); 
  out[43] += mass*volFact*(1.4142135623730951*G_1[3]*wvpar+0.408248290463863*G_1[10]*dvpar); 
  out[44] += mass*volFact*(1.4142135623730951*G_1[5]*wvpar+0.408248290463863*G_1[13]*dvpar); 
  out[45] += mass*volFact*(1.4142135623730951*G_1[6]*wvpar+0.408248290463863*G_1[14]*dvpar); 
  out[46] += mass*volFact*(1.4142135623730951*G_1[7]*wvpar+0.408248290463863*G_1[15]*dvpar); 
  out[47] += mass*volFact*(1.4142135623730951*G_1[12]*wvpar+0.408248290463863*G_1[19]*dvpar); 
  out[48] += mass*volFact*(0.6324555320336759*F_0[11]*dvpar_sq*wvpar_sq+0.7071067811865475*F_0[0]*dvpar_sq*wvpar_sq+1.4142135623730951*F_0[0]*wvpar_qu+1.6329931618554527*F_0[4]*dvpar*wvpar_cu+0.2449489742783178*F_0[4]*dvpar_cu*wvpar+0.022587697572631273*F_0[11]*dvpar_qu+0.01767766952966368*F_0[0]*dvpar_qu); 
  out[49] += mass*volFact*(0.632455532033676*F_0[16]*dvpar_sq*wvpar_sq+0.7071067811865475*F_0[1]*dvpar_sq*wvpar_sq+1.4142135623730951*F_0[1]*wvpar_qu+1.6329931618554527*F_0[8]*dvpar*wvpar_cu+0.2449489742783178*F_0[8]*dvpar_cu*wvpar+0.02258769757263128*F_0[16]*dvpar_qu+0.01767766952966368*F_0[1]*dvpar_qu); 
  out[50] += mass*volFact*(0.632455532033676*F_0[17]*dvpar_sq*wvpar_sq+0.7071067811865475*F_0[2]*dvpar_sq*wvpar_sq+1.4142135623730951*F_0[2]*wvpar_qu+1.6329931618554527*F_0[9]*dvpar*wvpar_cu+0.2449489742783178*F_0[9]*dvpar_cu*wvpar+0.02258769757263128*F_0[17]*dvpar_qu+0.01767766952966368*F_0[2]*dvpar_qu); 
  out[51] += mass*volFact*(0.632455532033676*F_0[18]*dvpar_sq*wvpar_sq+0.7071067811865475*F_0[3]*dvpar_sq*wvpar_sq+1.4142135623730951*F_0[3]*wvpar_qu+1.6329931618554527*F_0[10]*dvpar*wvpar_cu+0.2449489742783178*F_0[10]*dvpar_cu*wvpar+0.02258769757263128*F_0[18]*dvpar_qu+0.01767766952966368*F_0[3]*dvpar_qu); 
  out[52] += mass*volFact*(0.6324555320336759*F_0[20]*dvpar_sq*wvpar_sq+0.7071067811865475*F_0[5]*dvpar_sq*wvpar_sq+1.4142135623730951*F_0[5]*wvpar_qu+1.6329931618554527*F_0[13]*dvpar*wvpar_cu+0.2449489742783178*F_0[13]*dvpar_cu*wvpar+0.022587697572631273*F_0[20]*dvpar_qu+0.01767766952966368*F_0[5]*dvpar_qu); 
  out[53] += mass*volFact*(0.6324555320336759*F_0[21]*dvpar_sq*wvpar_sq+0.7071067811865475*F_0[6]*dvpar_sq*wvpar_sq+1.4142135623730951*F_0[6]*wvpar_qu+1.6329931618554527*F_0[14]*dvpar*wvpar_cu+0.2449489742783178*F_0[14]*dvpar_cu*wvpar+0.022587697572631273*F_0[21]*dvpar_qu+0.01767766952966368*F_0[6]*dvpar_qu); 
  out[54] += mass*volFact*(0.6324555320336759*F_0[22]*dvpar_sq*wvpar_sq+0.7071067811865475*F_0[7]*dvpar_sq*wvpar_sq+1.4142135623730951*F_0[7]*wvpar_qu+1.6329931618554527*F_0[15]*dvpar*wvpar_cu+0.2449489742783178*F_0[15]*dvpar_cu*wvpar+0.022587697572631273*F_0[22]*dvpar_qu+0.01767766952966368*F_0[7]*dvpar_qu); 
  out[55] += mass*volFact*(0.632455532033676*F_0[23]*dvpar_sq*wvpar_sq+0.7071067811865475*F_0[12]*dvpar_sq*wvpar_sq+1.4142135623730951*F_0[12]*wvpar_qu+1.6329931618554527*F_0[19]*dvpar*wvpar_cu+0.2449489742783178*F_0[19]*dvpar_cu*wvpar+0.02258769757263128*F_0[23]*dvpar_qu+0.01767766952966368*F_0[12]*dvpar_qu); 
  out[56] += mass*volFact*(1.4142135623730951*G_1[0]*wvpar_sq+0.8164965809277261*G_1[4]*dvpar*wvpar+0.10540925533894596*G_1[11]*dvpar_sq+0.11785113019775789*G_1[0]*dvpar_sq); 
  out[57] += mass*volFact*(1.4142135623730951*G_1[1]*wvpar_sq+0.8164965809277261*G_1[8]*dvpar*wvpar+0.105409255338946*G_1[16]*dvpar_sq+0.11785113019775789*G_1[1]*dvpar_sq); 
  out[58] += mass*volFact*(1.4142135623730951*G_1[2]*wvpar_sq+0.8164965809277261*G_1[9]*dvpar*wvpar+0.105409255338946*G_1[17]*dvpar_sq+0.11785113019775789*G_1[2]*dvpar_sq); 
  out[59] += mass*volFact*(1.4142135623730951*G_1[3]*wvpar_sq+0.8164965809277261*G_1[10]*dvpar*wvpar+0.105409255338946*G_1[18]*dvpar_sq+0.11785113019775789*G_1[3]*dvpar_sq); 
  out[60] += mass*volFact*(1.4142135623730951*G_1[5]*wvpar_sq+0.8164965809277261*G_1[13]*dvpar*wvpar+0.10540925533894596*G_1[20]*dvpar_sq+0.11785113019775789*G_1[5]*dvpar_sq); 
  out[61] += mass*volFact*(1.4142135623730951*G_1[6]*wvpar_sq+0.8164965809277261*G_1[14]*dvpar*wvpar+0.10540925533894596*G_1[21]*dvpar_sq+0.11785113019775789*G_1[6]*dvpar_sq); 
  out[62] += mass*volFact*(1.4142135623730951*G_1[7]*wvpar_sq+0.8164965809277261*G_1[15]*dvpar*wvpar+0.10540925533894596*G_1[22]*dvpar_sq+0.11785113019775789*G_1[7]*dvpar_sq); 
  out[63] += mass*volFact*(1.4142135623730951*G_1[12]*wvpar_sq+0.8164965809277261*G_1[19]*dvpar*wvpar+0.105409255338946*G_1[23]*dvpar_sq+0.11785113019775789*G_1[12]*dvpar_sq); 
} 
