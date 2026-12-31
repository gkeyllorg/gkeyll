#include <gkyl_pkpm_remap_flux_kernels.h> 
GKYL_CU_DH void pkpm_remap_flux_trace_y_3x1v_ser_p1(double jvinv, const double *f_l, const double *f_r,
  double* GKYL_RESTRICT G_l, double* GKYL_RESTRICT G_r) 
{ 
  // jvinv:     Reciprocal of the velocity-space Jacobian of the velocity cell. 
  // f_l/f_r:   Jacobian-weighted blocks J [F, G, M0_perp, N_perp] of one velocity cell in the left/right cell. 
  // G_l/G_r:   Output modal traces of the eight blocks on the face of direction y: 
  //            G[c*12 + a*3 + m], a transverse mode, m Legendre mode in w. 
  for (int c = 0; c < 8; ++c) { 
    const double *fl = &f_l[c*24], *fr = &f_r[c*24]; 
    double *gl = &G_l[c*12], *gr = &G_r[c*12]; 
    gl[0] = jvinv*(1.224744871391589*fl[2]+0.7071067811865475*fl[0]); 
    gl[1] = jvinv*(1.224744871391589*fl[9]+0.7071067811865475*fl[4]); 
    gl[2] = jvinv*(1.224744871391589*fl[17]+0.7071067811865475*fl[11]); 
    gl[3] = jvinv*(1.224744871391589*fl[5]+0.7071067811865475*fl[1]); 
    gl[4] = jvinv*(1.224744871391589*fl[13]+0.7071067811865475*fl[8]); 
    gl[5] = jvinv*(1.224744871391589*fl[20]+0.7071067811865475*fl[16]); 
    gl[6] = jvinv*(1.224744871391589*fl[7]+0.7071067811865475*fl[3]); 
    gl[7] = jvinv*(1.224744871391589*fl[15]+0.7071067811865475*fl[10]); 
    gl[8] = jvinv*(1.224744871391589*fl[22]+0.7071067811865475*fl[18]); 
    gl[9] = jvinv*(1.224744871391589*fl[12]+0.7071067811865475*fl[6]); 
    gl[10] = jvinv*(1.224744871391589*fl[19]+0.7071067811865475*fl[14]); 
    gl[11] = jvinv*(1.224744871391589*fl[23]+0.7071067811865475*fl[21]); 
    gr[0] = jvinv*(0.7071067811865475*fr[0]-1.224744871391589*fr[2]); 
    gr[1] = jvinv*(0.7071067811865475*fr[4]-1.224744871391589*fr[9]); 
    gr[2] = jvinv*(0.7071067811865475*fr[11]-1.224744871391589*fr[17]); 
    gr[3] = jvinv*(0.7071067811865475*fr[1]-1.224744871391589*fr[5]); 
    gr[4] = jvinv*(0.7071067811865475*fr[8]-1.224744871391589*fr[13]); 
    gr[5] = jvinv*(0.7071067811865475*fr[16]-1.224744871391589*fr[20]); 
    gr[6] = jvinv*(0.7071067811865475*fr[3]-1.224744871391589*fr[7]); 
    gr[7] = jvinv*(0.7071067811865475*fr[10]-1.224744871391589*fr[15]); 
    gr[8] = jvinv*(0.7071067811865475*fr[18]-1.224744871391589*fr[22]); 
    gr[9] = jvinv*(0.7071067811865475*fr[6]-1.224744871391589*fr[12]); 
    gr[10] = jvinv*(0.7071067811865475*fr[14]-1.224744871391589*fr[19]); 
    gr[11] = jvinv*(0.7071067811865475*fr[21]-1.224744871391589*fr[23]); 
  } 
} 
