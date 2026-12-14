#include <gkyl_pkpm_kinetic_kernels.h> 
#include <gkyl_pkpm_vel_flux_stages_1x1v_p1.h> 

GKYL_CU_DH void pkpm_vel_flux_nodes_1x_ser_p1(const double *wn, const double *theta, const double *bvar, const double *alpha_0,
  const double *c_h, double* GKYL_RESTRICT nv) 
{ 
  // wn:      Raw w-flux values at the 5 nodes [node][PKPM_HS_W_END] (the build of the stored operator). 
  // theta:   T_perp/T. 
  // bvar:    Magnetic field unit vector [bx, by, bz]. 
  // alpha_0: Pressure force a_P/xi. 
  // c_h:     Heating rate. 
  // nv:      Output node values [5 nodes][PKPM_HS_NODE_NV]. 
  double fld[30]; 
  for (int i = 0; i < 5; ++i) { 
    pkpm_vel_flux_p1_row_1x(i, theta, &fld[0]); 
    pkpm_vel_flux_p1_row_1x(i, &bvar[0], &fld[5]); 
    pkpm_vel_flux_p1_row_1x(i, &bvar[2], &fld[10]); 
    pkpm_vel_flux_p1_row_1x(i, &bvar[4], &fld[15]); 
    pkpm_vel_flux_p1_row_1x(i, alpha_0, &fld[20]); 
    pkpm_vel_flux_p1_row_1x(i, c_h, &fld[25]); 
  } 
  for (int n = 0; n < 5; ++n) { 
    double *v = &nv[n*PKPM_HS_NODE_NV]; 
    for (int s = 0; s < PKPM_HS_W_END; ++s) v[s] = wn[n*PKPM_HS_W_END + s]; 
    pkpm_vel_flux_node_fields_1x(n, fld, v); 
  } 
} 
