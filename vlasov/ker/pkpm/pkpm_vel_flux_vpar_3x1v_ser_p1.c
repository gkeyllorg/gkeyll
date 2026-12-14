#include <gkyl_pkpm_kinetic_kernels.h> 
#include <gkyl_pkpm_vel_flux_stages_3x1v_p1.h> 

GKYL_CU_DH void pkpm_vel_flux_vpar_3x1v_ser_p1(const double *w, const double *dxv, const double *vmap,
  const double *jacob_vel_l, const double *jacob_vel_r, const double *nv,
  const double *f_l, const double *f_r, double* GKYL_RESTRICT flux) 
{ 
  // w[NDIM]:   Cell-center coordinates (computational, current cell). 
  // dxv[NDIM]: Cell spacing (computational, current cell). 
  // vmap:      Velocity map of the current cell (linear: w = vmap[0]/sqrt(2) + sqrt(3/2) vmap[1] eta). 
  // jacob_vel_l/jacob_vel_r: Velocity-space Jacobian of the cell below/current cell (constant in the cell). 
  // nv:        Node values [125 nodes][PKPM_HS_NODE_NV] of the w flux of the configuration cell. 
  // f_l/f_r:   Stored distributions [F, G, M0_perp, N_perp] (velocity-space Jacobian included) in the 
  //            cell below/current cell; each trace is divided by the Jacobian of its own cell. 
  // flux:      Output surface fluxes [8 blocks] on the lower w face (stored face format). 
  // (The time-step rate of the w fluxes is the column rate of the closure kernel.) 
  const double v_face = pkpm_vel_flux_face_w_3x1v(vmap); 
  const double jl_inv = 1.0/jacob_vel_l[0], jr_inv = 1.0/jacob_vel_r[0]; 
  double tl[8], tr[8], ul[8][125], ur[8][125]; 
  for (int c = 0; c < 8; ++c) { 
    pkpm_vel_flux_trace_3x1v(1.0, jl_inv, &f_l[c*24], tl); 
    pkpm_vel_flux_trace_3x1v(-1.0, jr_inv, &f_r[c*24], tr); 
    for (int i = 0; i < 5; ++i) { 
      pkpm_vel_flux_p1_row_3x(i, tl, ul[c]); pkpm_vel_flux_p1_row_3x(i, tr, ur[c]); 
    } 
  } 
  for (int n = 0; n < 125; ++n) { 
    double U_l[8], U_r[8], Fn[8]; 
    for (int c = 0; c < 8; ++c) { U_l[c] = ul[c][n]; U_r[c] = ur[c][n]; } 
    pkpm_harm_node_wflux(&nv[n*PKPM_HS_NODE_NV], v_face, U_l, U_r, Fn); 
    for (int c = 0; c < 8; ++c) ul[c][n] = Fn[c]; 
  } 
  for (int c = 0; c < 8; ++c) { 
    pkpm_vel_flux_prj_half_3x(0, ul[c], &flux[c*8]); pkpm_vel_flux_prj_half_3x(1, ul[c], &flux[c*8]); 
  } 
} 
