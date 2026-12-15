#include <gkyl_pkpm_vars_kernels.h> 
#include <gkyl_pkpm_harm_coeffs.h> 

// The p=1 field f (gkyl basis) at the 25 Gauss-Legendre nodes (5 per direction, row-major: the 
// last direction fastest), direction by direction. 
GKYL_CU_DH static inline void pkpm_vars_closure_2x_ser_p1_p1(const double *f, double* GKYL_RESTRICT fn) 
{ 
  double ev1[10]; 
  ev1[0] = 0.7071067811865475*f[0]-1.1098391188717989*f[1]; 
  ev1[1] = 0.7071067811865475*f[2]-1.1098391188717989*f[3]; 
  ev1[2] = 0.7071067811865475*f[0]-0.6594875259537023*f[1]; 
  ev1[3] = 0.7071067811865475*f[2]-0.6594875259537023*f[3]; 
  ev1[4] = 0.7071067811865475*f[0]; 
  ev1[5] = 0.7071067811865475*f[2]; 
  ev1[6] = 0.6594875259537023*f[1]+0.7071067811865475*f[0]; 
  ev1[7] = 0.6594875259537023*f[3]+0.7071067811865475*f[2]; 
  ev1[8] = 1.1098391188717989*f[1]+0.7071067811865475*f[0]; 
  ev1[9] = 1.1098391188717989*f[3]+0.7071067811865475*f[2]; 
  fn[0] = 0.7071067811865475*ev1[0]-1.1098391188717989*ev1[1]; 
  fn[1] = 0.7071067811865475*ev1[0]-0.6594875259537023*ev1[1]; 
  fn[2] = 0.7071067811865475*ev1[0]; 
  fn[3] = 0.6594875259537023*ev1[1]+0.7071067811865475*ev1[0]; 
  fn[4] = 1.1098391188717989*ev1[1]+0.7071067811865475*ev1[0]; 
  fn[5] = 0.7071067811865475*ev1[2]-1.1098391188717989*ev1[3]; 
  fn[6] = 0.7071067811865475*ev1[2]-0.6594875259537023*ev1[3]; 
  fn[7] = 0.7071067811865475*ev1[2]; 
  fn[8] = 0.6594875259537023*ev1[3]+0.7071067811865475*ev1[2]; 
  fn[9] = 1.1098391188717989*ev1[3]+0.7071067811865475*ev1[2]; 
  fn[10] = 0.7071067811865475*ev1[4]-1.1098391188717989*ev1[5]; 
  fn[11] = 0.7071067811865475*ev1[4]-0.6594875259537023*ev1[5]; 
  fn[12] = 0.7071067811865475*ev1[4]; 
  fn[13] = 0.6594875259537023*ev1[5]+0.7071067811865475*ev1[4]; 
  fn[14] = 1.1098391188717989*ev1[5]+0.7071067811865475*ev1[4]; 
  fn[15] = 0.7071067811865475*ev1[6]-1.1098391188717989*ev1[7]; 
  fn[16] = 0.7071067811865475*ev1[6]-0.6594875259537023*ev1[7]; 
  fn[17] = 0.7071067811865475*ev1[6]; 
  fn[18] = 0.6594875259537023*ev1[7]+0.7071067811865475*ev1[6]; 
  fn[19] = 1.1098391188717989*ev1[7]+0.7071067811865475*ev1[6]; 
  fn[20] = 0.7071067811865475*ev1[8]-1.1098391188717989*ev1[9]; 
  fn[21] = 0.7071067811865475*ev1[8]-0.6594875259537023*ev1[9]; 
  fn[22] = 0.7071067811865475*ev1[8]; 
  fn[23] = 0.6594875259537023*ev1[9]+0.7071067811865475*ev1[8]; 
  fn[24] = 1.1098391188717989*ev1[9]+0.7071067811865475*ev1[8]; 
} 

// Projection of node values onto the p=1 basis (orthonormal coefficients, gkyl order). 
GKYL_CU_DH static inline void pkpm_vars_closure_2x_ser_p1_prj(const double *v, double* GKYL_RESTRICT out) 
{ 
  double pr1[10]; 
  pr1[0] = 0.16753260706863699*v[20]+0.33844157858040363*v[15]+0.4022651910750137*v[10]+0.33844157858040363*v[5]+0.16753260706863699*v[0]; 
  pr1[1] = 0.16753260706863699*v[21]+0.33844157858040363*v[16]+0.4022651910750137*v[11]+0.33844157858040363*v[6]+0.16753260706863699*v[1]; 
  pr1[2] = 0.16753260706863699*v[22]+0.33844157858040363*v[17]+0.4022651910750137*v[12]+0.33844157858040363*v[7]+0.16753260706863699*v[2]; 
  pr1[3] = 0.16753260706863699*v[23]+0.33844157858040363*v[18]+0.4022651910750137*v[13]+0.33844157858040363*v[8]+0.16753260706863699*v[3]; 
  pr1[4] = 0.16753260706863699*v[24]+0.33844157858040363*v[19]+0.4022651910750137*v[14]+0.33844157858040363*v[9]+0.16753260706863699*v[4]; 
  pr1[5] = 0.26295072534780084*v[20]+0.31564963775813704*v[15]-0.31564963775813704*v[5]-0.26295072534780084*v[0]; 
  pr1[6] = 0.26295072534780084*v[21]+0.31564963775813704*v[16]-0.31564963775813704*v[6]-0.26295072534780084*v[1]; 
  pr1[7] = 0.26295072534780084*v[22]+0.31564963775813704*v[17]-0.31564963775813704*v[7]-0.26295072534780084*v[2]; 
  pr1[8] = 0.26295072534780084*v[23]+0.31564963775813704*v[18]-0.31564963775813704*v[8]-0.26295072534780084*v[3]; 
  pr1[9] = 0.26295072534780084*v[24]+0.31564963775813704*v[19]-0.31564963775813704*v[9]-0.26295072534780084*v[4]; 
  out[0] = 0.16753260706863699*pr1[4]+0.33844157858040363*pr1[3]+0.4022651910750137*pr1[2]+0.33844157858040363*pr1[1]+0.16753260706863699*pr1[0]; 
  out[2] = 0.26295072534780084*pr1[4]+0.31564963775813704*pr1[3]-0.31564963775813704*pr1[1]-0.26295072534780084*pr1[0]; 
  out[1] = 0.16753260706863699*pr1[9]+0.33844157858040363*pr1[8]+0.4022651910750137*pr1[7]+0.33844157858040363*pr1[6]+0.16753260706863699*pr1[5]; 
  out[3] = 0.26295072534780084*pr1[9]+0.31564963775813704*pr1[8]-0.31564963775813704*pr1[6]-0.26295072534780084*pr1[5]; 
} 

// The p=1 field f (gkyl basis) at the 25 w-face nodes. 
GKYL_CU_DH void pkpm_vars_closure_2x_ser_p1_nodes(const double *f, double* GKYL_RESTRICT fn) 
{ 
  pkpm_vars_closure_2x_ser_p1_p1(f, fn); 
} 

// Projection of the values at the 25 w-face nodes onto the p=1 basis. 
GKYL_CU_DH void pkpm_vars_closure_2x_ser_p1_proj(const double *v, double* GKYL_RESTRICT out) 
{ 
  pkpm_vars_closure_2x_ser_p1_prj(v, out); 
} 

// The trace of one block fblk of a stored distribution (velocity-space Jacobian included) at the 
// lower (e = 0) or upper (e = 1) edge of its velocity cell, at the 25 w-face nodes. 
GKYL_CU_DH void pkpm_vars_closure_2x_ser_p1_trace_nodes(int e, const double *fblk, double* GKYL_RESTRICT un) 
{ 
  double tr[4]; 
  if (e == 0) { 
    tr[0] = 1.5811388300841895*fblk[7]-1.224744871391589*fblk[3]+0.7071067811865475*fblk[0]; 
    tr[1] = 1.5811388300841895*fblk[9]-1.224744871391589*fblk[5]+0.7071067811865475*fblk[1]; 
    tr[2] = 1.5811388300841895*fblk[10]-1.224744871391589*fblk[6]+0.7071067811865475*fblk[2]; 
    tr[3] = 1.5811388300841895*fblk[11]-1.224744871391589*fblk[8]+0.7071067811865475*fblk[4]; 
  } else { 
    tr[0] = 1.5811388300841895*fblk[7]+1.224744871391589*fblk[3]+0.7071067811865475*fblk[0]; 
    tr[1] = 1.5811388300841895*fblk[9]+1.224744871391589*fblk[5]+0.7071067811865475*fblk[1]; 
    tr[2] = 1.5811388300841895*fblk[10]+1.224744871391589*fblk[6]+0.7071067811865475*fblk[2]; 
    tr[3] = 1.5811388300841895*fblk[11]+1.224744871391589*fblk[8]+0.7071067811865475*fblk[4]; 
  } 
  pkpm_vars_closure_2x_ser_p1_p1(tr, un); 
} 

// The edge fluxes at w-face node n, constructed as on the interior w faces (traces, raw node 
// values, HLL against the empty exterior with the previous closures): 
// Phi_e = K_e + (alpha_0 + c w_e) g_e, K_e = wf (k_e U + T(U)) + wu U, g_e = wf U, e = lower, upper. 
// un: [e][block][node] traces at the w-face nodes (pkpm_vars_closure_2x_ser_p1_trace_nodes). 
// fld: [theta, b_x, b_y, b_z, alpha_0_prev, c_h_prev][node] at the w-face nodes (pkpm_vars_closure_2x_ser_p1_nodes). 
// Kn, gn: output [e][block][node]; Kn may alias un (node n reads and writes only its own entries). 
// kw_rest: output [4]: the coefficient -K of w in the w-flux speed and the coefficients of the 
//          rest of its bound (pkpm_harm_node_speed_rest_coeffs). 
// s_cell: the scale of the speeds of the new closures of the cell (pkpm_vars_closure_speed_scale). 
GKYL_CU_DH void pkpm_vars_closure_2x_ser_p1_wnode(int n, double w_lo, double w_up, double jlo_inv, double jup_inv,
  double s_cell, const double *wn, const double *un, const double *fld, double *Kn,
  double* GKYL_RESTRICT gn, double* GKYL_RESTRICT kw_rest) 
{ 
  const double *th_n = &fld[0], *b0_n = &fld[25], *b1_n = &fld[50], *b2_n = &fld[75]; 
  const double *a0_n = &fld[100], *ch_n = &fld[125]; 
  double nv[PKPM_HS_NODE_NV]; 
  for (int s = 0; s < PKPM_HS_W_END; ++s) nv[s] = wn[n*PKPM_HS_W_END + s]; 
  nv[PKPM_HS_NODE_THETA] = th_n[n]; 
  nv[PKPM_HS_NODE_B] = b0_n[n]; nv[PKPM_HS_NODE_B + 1] = b1_n[n]; nv[PKPM_HS_NODE_B + 2] = b2_n[n]; 
  nv[PKPM_HS_NODE_A0] = a0_n[n]; nv[PKPM_HS_NODE_CH] = ch_n[n]; 
  pkpm_harm_node_spec(nv); 
  kw_rest[0] = nv[PKPM_HS_KW]; 
  pkpm_harm_node_speed_rest_coeffs(nv, &kw_rest[1]); 
  // the margin of the edge fans: PKPM_CLOSURE_FAN_TOL of the speed scale of the node, the bound 
  // of the w-flux speed at |w| <= max(|w_lo|, |w_up|) with the previous closures plus s_cell 
  const double w_max = fmax(fabs(w_lo), fabs(w_up)); 
  double rate_prev[3]; 
  pkpm_vars_closure_node_rate(kw_rest, nv[PKPM_HS_NODE_A0], nv[PKPM_HS_NODE_CH], rate_prev); 
  const double fan_margin = PKPM_CLOSURE_FAN_TOL*(s_cell + rate_prev[0] + (rate_prev[1] + rate_prev[2]*w_max)*w_max); 
  for (int e = 0; e < 2; ++e) { 
    const double w = e == 0 ? w_lo : w_up; 
    double U[8], T[8], lo, hi; 
    for (int c = 0; c < 8; ++c) U[c] = e == 0 ? jlo_inv*un[c*25 + n] : jup_inv*un[(8 + c)*25 + n]; 
    pkpm_harm_node_coupling(nv, w, U, T); 
    pkpm_harm_node_bounds(nv, w, &lo, &hi); 
    const double k = pkpm_harm_node_alpha_k(nv, w); 
    const double ap = nv[PKPM_HS_NODE_A0] + nv[PKPM_HS_NODE_CH]*w + k; 
    // the fan widened by the margin on both sides (still HLL bounds): speeds below the margin, 
    // round-off of a degenerate fan, give wf -> 1/2 instead of a weight decided by round-off 
    const double sl = ap + lo - fan_margin, sr = ap + hi + fan_margin; 
    // the HLL flux against the empty exterior (below the lower edge, above the upper one): 
    // wf (alpha U + T(U)) + wu U 
    double wf = 0.0, wu = 0.0; 
    if (e == 0) { 
      if (sr < 0.0) { 
        wf = 1.0; 
      } else if (sl < 0.0) { 
        wf = -sl/(sr - sl); wu = sl*sr/(sr - sl); 
      } 
    } else { 
      if (sl > 0.0) { 
        wf = 1.0; 
      } else if (sr > 0.0) { 
        wf = sr/(sr - sl); wu = -sl*sr/(sr - sl); 
      } 
    } 
    for (int c = 0; c < 8; ++c) { 
      Kn[(8*e + c)*25 + n] = wf*(k*U[c] + T[c]) + wu*U[c]; 
      gn[(8*e + c)*25 + n] = wf*U[c]; 
    } 
  } 
} 

// The p=1 field h (gkyl basis) at the 4 Gauss-Legendre closure nodes. 
GKYL_CU_DH void pkpm_vars_closure_2x_ser_p1_gauss(const double *h, double* GKYL_RESTRICT hq) 
{ 
  hq[0] = 0.5*h[3]-0.5*h[2]-0.5*h[1]+0.5*h[0]; 
  hq[1] = -(0.5*h[3])+0.5*h[2]-0.5*h[1]+0.5*h[0]; 
  hq[2] = -(0.5*h[3])-0.5*h[2]+0.5*h[1]+0.5*h[0]; 
  hq[3] = 0.5*h[3]+0.5*h[2]+0.5*h[1]+0.5*h[0]; 
} 

// The closures at Gauss-Legendre node n, with the edge fluxes there. 
// q: [field][node] values at the closure nodes (pkpm_vars_closure_2x_ser_p1_gauss) of the fields 
//    [norm_moms (7), rhs_moms (7), bvar (3), K_lo (8), K_up (8), g_lo (8), g_up (8)]. 
// sol: output [field][node]: [c_0, alpha_0, c_h, a_perp (3), flux_lo (8), flux_up (8)] (unset where 
//      the closures are undefined). 
// cond: output [1]: the determinant of the 3x3 system relative to its edge-free value (1 where that 
//       is not positive). 
// Returns 1 where the closures are undefined (M0 <= 0 or a non-positive determinant), 0 otherwise. 
GKYL_CU_DH int pkpm_vars_closure_2x_ser_p1_solve_node(int n, double w_lo, double w_up, const double *q,
  double* GKYL_RESTRICT sol, double* GKYL_RESTRICT cond) 
{ 
  const double n0_q = q[n], n2_q = q[4 + n], nG_q = q[8 + n], n1_q = q[12 + n]; 
  const double mu_q[3] = {q[16 + n], q[20 + n], q[24 + n]}; 
  const double r0_q = q[28 + n], r1_q = q[40 + n]; 
  const double r2_q = q[32 + n] + 2.0*(q[36 + n]); 
  const double rM_q[3] = {q[44 + n], q[48 + n], q[52 + n]}; 
  const double b_q[3] = {q[56 + n], q[60 + n], q[64 + n]}; 
  // the p=1 projections of the edge fluxes' parts at the node 
  double Klo[8], Kup[8], glo[8], gup[8]; 
  for (int c = 0; c < 8; ++c) { 
    Klo[c] = q[(17 + c)*4 + n]; Kup[c] = q[(25 + c)*4 + n]; 
    glo[c] = q[(33 + c)*4 + n]; gup[c] = q[(41 + c)*4 + n]; 
  } 
  // edge contributions to the moment rates: the k-th moment gains sgn_e w_e^k Phi_e per edge, 
  // sgn_e = +1 lo, -1 up: closure part (alpha_0 + c w_e) g_e and known part K_e 
  const double eF0 = glo[0] - gup[0]; 
  const double eF1 = w_lo*glo[0] - w_up*gup[0]; 
  const double eF2 = w_lo*w_lo*glo[0] - w_up*w_up*gup[0]; 
  const double eF3 = w_lo*w_lo*w_lo*glo[0] - w_up*w_up*w_up*gup[0]; 
  const double eG0 = glo[1] - gup[1]; 
  const double eG1 = w_lo*glo[1] - w_up*gup[1]; 
  const double KF0 = Klo[0] - Kup[0]; 
  const double KF1 = w_lo*Klo[0] - w_up*Kup[0]; 
  const double KF2 = w_lo*w_lo*Klo[0] - w_up*w_up*Kup[0]; 
  const double KG0 = Klo[1] - Kup[1]; 
  // perpendicular rows M0 a_perp + (c_0 + c) Q + alpha_0 A_a + c A_c = -P (b is a unit vector here) 
  double P[3], Q[3], Aa[3], Ac[3], v[3]; 
  for (int a = 0; a < 3; ++a) v[a] = rM_q[a] + Klo[2 + a] - Kup[2 + a]; 
  pkpm_harm_perp(b_q, v, P); 
  pkpm_harm_perp(b_q, mu_q, Q); 
  for (int a = 0; a < 3; ++a) v[a] = glo[2 + a] - gup[2 + a]; 
  pkpm_harm_perp(b_q, v, Aa); 
  for (int a = 0; a < 3; ++a) v[a] = w_lo*glo[2 + a] - w_up*gup[2 + a]; 
  pkpm_harm_perp(b_q, v, Ac); 
  // eliminated into the energy row, which carries 2 mu . a_perp (Schur complement) 
  const double fac = n0_q > 0.0 ? 2.0/n0_q : 0.0; 
  const double sQQ = pkpm_harm_dot(Q, Q), sQP = pkpm_harm_dot(Q, P), sQA = pkpm_harm_dot(Q, Aa), sQC = pkpm_harm_dot(Q, Ac); 
  // 3x3 system A [c_0, alpha_0, c] = rhs: configuration-pass rates + interior velocity-pass rates + edge rates = 0 
  const double A00 = n0_q, A01 = eF0, A02 = eF1; 
  const double A10 = n1_q, A11 = n0_q + eF1, A12 = n1_q + eF2; 
  const double A20 = n2_q + 2.0*nG_q - fac*sQQ, A21 = 2.0*n1_q + eF2 + 2.0*eG0 - fac*sQA, A22 = 2.0*(n2_q + 2.0*nG_q) + eF3 + 2.0*eG1 - fac*(sQQ + sQC); 
  const double b0 = -r0_q - KF0, b1 = -r1_q - KF1, b2 = -r2_q - KF2 - 2.0*KG0 + fac*sQP; 
  const double det = A00*(A11*A22 - A12*A21) - A01*(A10*A22 - A12*A20) + A02*(A10*A21 - A11*A20); 
  // conditioning proxy: the determinant relative to its edge-free value 
  // n0 (2 n0 (M2 + 2 M0G) - 2 M1^2) (positive for admissible moments); a small or negative 
  // ratio means the traces at the velocity-domain edges are not small 
  const double det0 = n0_q*(2.0*n0_q*(n2_q + 2.0*nG_q) - 2.0*n1_q*n1_q); 
  cond[0] = det0 > 0.0 ? det/det0 : 1.0; 
  if (n0_q > 0.0 && det > 0.0) { 
    const double c0_q = (b0*(A11*A22 - A12*A21) - A01*(b1*A22 - A12*b2) + A02*(b1*A21 - A11*b2))/det; 
    const double a0_q = (A00*(b1*A22 - A12*b2) - b0*(A10*A22 - A12*A20) + A02*(A10*b2 - b1*A20))/det; 
    const double c_q = (A00*(A11*b2 - b1*A21) - A01*(A10*b2 - b1*A20) + b0*(A10*A21 - A11*A20))/det; 
    sol[n] = c0_q; sol[4 + n] = a0_q; sol[8 + n] = c_q; 
    for (int a = 0; a < 3; ++a) 
      sol[(3 + a)*4 + n] = -(P[a] + (c0_q + c_q)*Q[a] + Aa[a]*a0_q + Ac[a]*c_q)/n0_q; 
    for (int c = 0; c < 8; ++c) { 
      sol[(6 + c)*4 + n] = (a0_q + c_q*w_lo)*glo[c] + Klo[c]; 
      sol[(14 + c)*4 + n] = (a0_q + c_q*w_up)*gup[c] + Kup[c]; 
    } 
    return 0; 
  } 
  return 1; 
} 

// The closures c_0, alpha_0, c_h (p=1) from their values sol at the closure nodes (pkpm_vars_closure_2x_ser_p1_solve_node). 
GKYL_CU_DH void pkpm_vars_closure_2x_ser_p1_modal_closures(const double *sol, double* GKYL_RESTRICT c_0,
  double* GKYL_RESTRICT alpha_0, double* GKYL_RESTRICT c_h) 
{ 
  const double *c0_s = &sol[0], *a0_s = &sol[4], *c_s = &sol[8]; 
  c_0[0] = 0.5*c0_s[3]+0.5*c0_s[2]+0.5*c0_s[1]+0.5*c0_s[0]; 
  c_0[1] = 0.5*c0_s[3]+0.5*c0_s[2]-0.5*c0_s[1]-0.5*c0_s[0]; 
  c_0[2] = 0.5*c0_s[3]-0.5*c0_s[2]+0.5*c0_s[1]-0.5*c0_s[0]; 
  c_0[3] = 0.5*c0_s[3]-0.5*c0_s[2]-0.5*c0_s[1]+0.5*c0_s[0]; 
  alpha_0[0] = 0.5*a0_s[3]+0.5*a0_s[2]+0.5*a0_s[1]+0.5*a0_s[0]; 
  alpha_0[1] = 0.5*a0_s[3]+0.5*a0_s[2]-0.5*a0_s[1]-0.5*a0_s[0]; 
  alpha_0[2] = 0.5*a0_s[3]-0.5*a0_s[2]+0.5*a0_s[1]-0.5*a0_s[0]; 
  alpha_0[3] = 0.5*a0_s[3]-0.5*a0_s[2]-0.5*a0_s[1]+0.5*a0_s[0]; 
  c_h[0] = 0.5*c_s[3]+0.5*c_s[2]+0.5*c_s[1]+0.5*c_s[0]; 
  c_h[1] = 0.5*c_s[3]+0.5*c_s[2]-0.5*c_s[1]-0.5*c_s[0]; 
  c_h[2] = 0.5*c_s[3]-0.5*c_s[2]+0.5*c_s[1]-0.5*c_s[0]; 
  c_h[3] = 0.5*c_s[3]-0.5*c_s[2]-0.5*c_s[1]+0.5*c_s[0]; 
} 

// One component of a_perp (p=1) from its values ap_s at the closure nodes. 
GKYL_CU_DH void pkpm_vars_closure_2x_ser_p1_modal_perp(const double *ap_s, double* GKYL_RESTRICT a_perp) 
{ 
  a_perp[0] = (0.5)*ap_s[0] + (0.5)*ap_s[1] + (0.5)*ap_s[2] + (0.5)*ap_s[3]; 
  a_perp[1] = (-0.5)*ap_s[0] + (-0.5)*ap_s[1] + (0.5)*ap_s[2] + (0.5)*ap_s[3]; 
  a_perp[2] = (-0.5)*ap_s[0] + (0.5)*ap_s[1] + (-0.5)*ap_s[2] + (0.5)*ap_s[3]; 
  a_perp[3] = (0.5)*ap_s[0] + (-0.5)*ap_s[1] + (-0.5)*ap_s[2] + (0.5)*ap_s[3]; 
} 

// The edge flux of one block in the stored face format from its values fl_s at the closure nodes. 
GKYL_CU_DH void pkpm_vars_closure_2x_ser_p1_modal_flux(const double *fl_s, double* GKYL_RESTRICT flux) 
{ 
  flux[0] = (1.0)*fl_s[0] + (1.0)*fl_s[1] + (1.0)*fl_s[2] + (1.0)*fl_s[3]; 
  flux[1] = (-1.4433756729740645)*fl_s[0] + (-1.4433756729740645)*fl_s[1] + (1.4433756729740645)*fl_s[2] + (1.4433756729740645)*fl_s[3]; 
  flux[2] = (-1.4433756729740645)*fl_s[0] + (1.4433756729740645)*fl_s[1] + (-1.4433756729740645)*fl_s[2] + (1.4433756729740645)*fl_s[3]; 
  flux[3] = (2.0833333333333335)*fl_s[0] + (-2.0833333333333335)*fl_s[1] + (-2.0833333333333335)*fl_s[2] + (2.0833333333333335)*fl_s[3]; 
} 

// The rate of the closure sources: max over the cell of |c_0| + 3 |c_h|, bounded by the absolute 
// modal coefficients times the largest value of each mode. 
GKYL_CU_DH double pkpm_vars_closure_2x_ser_p1_src(const double *c_0, const double *c_h) 
{ 
  double src = 0.0; 
  src += 0.5*(fabs(c_0[0]) + 3.0*fabs(c_h[0])); 
  src += 0.8660254037844386*(fabs(c_0[1]) + 3.0*fabs(c_h[1])); 
  src += 0.8660254037844386*(fabs(c_0[2]) + 3.0*fabs(c_h[2])); 
  src += 1.5*(fabs(c_0[3]) + 3.0*fabs(c_h[3])); 
  return src; 
} 

GKYL_CU_DH int pkpm_vars_closure_2x_ser_p1(double w_lo, double w_up, const double *jacob_vel_lo, const double *jacob_vel_up,
  const double *norm_moms, const double *rhs_moms,
  const double *bvar, const double *wn, const double *theta, const double *alpha_0_prev, const double *c_h_prev,
  const double *f_lo, const double *f_up,
  double* GKYL_RESTRICT c_0, double* alpha_0, double* c_h, double* GKYL_RESTRICT a_perp,
  double* GKYL_RESTRICT flux_lo, double* GKYL_RESTRICT flux_up, double* GKYL_RESTRICT rate_coef,
  double* GKYL_RESTRICT cond) 
{ 
  // w_lo, w_up:   Velocity domain edges (physical). 
  // jacob_vel_lo, jacob_vel_up: Velocity-space Jacobian of the lowest and of the uppermost velocity cell. 
  // norm_moms:    Input constraint moments [M0, M2, M0_G, M1, mu (x, y, z)] of the normalized distributions (stage state). 
  // rhs_moms:     Input moments of the right-hand sides of the configuration-space pass, same layout. 
  // bvar:         Magnetic field unit vector [bx, by, bz]. 
  // wn:           Raw w-flux values at the 25 w-face nodes [node][PKPM_HS_W_END] (the build of the stored operator). 
  // theta:        T_perp/T. 
  // alpha_0_prev, c_h_prev: closures of the previous stage (may alias the outputs), for the edge speeds. 
  // f_lo, f_up:   Stored [F, G, M0_perp, N_perp] (velocity-space Jacobian included) of the lowest and 
  //               uppermost velocity cells of this configuration cell. 
  // c_0, alpha_0, c_h, a_perp: Output closures at the 4 Gauss-Legendre nodes, interpolated to p=1. 
  // flux_lo, flux_up: Output edge fluxes [8 blocks] in the stored face format. 
  // rate_coef:    Output [25 nodes][3]: the bound q0 + q1 W + q2 W^2 of the w-flux speed at |w| <= W, per w-face 
  //               node; then [75]: the rate of the closure sources. 
  // cond:         Output [1]: the smallest determinant of the 3x3 system over the nodes relative to 
  //               its edge-free value (1 when the edge terms vanish; small or negative when the 
  //               velocity-domain edges carry a non-negligible trace: too small velocity extents). 
  // Returns the number of nodes where the closures are undefined (everything is zero in the cell then). 
 
  const double jlo_inv = 1.0/jacob_vel_lo[0], jup_inv = 1.0/jacob_vel_up[0]; 
  // the edge traces [e][block] and the fields of the w flux at the w-face nodes 
  double un[400], fld[150]; 
  for (int c = 0; c < 8; ++c) { 
    pkpm_vars_closure_2x_ser_p1_trace_nodes(0, &f_lo[c*12], &un[c*25]); 
    pkpm_vars_closure_2x_ser_p1_trace_nodes(1, &f_up[c*12], &un[(8 + c)*25]); 
  } 
  pkpm_vars_closure_2x_ser_p1_p1(theta, &fld[0]); 
  pkpm_vars_closure_2x_ser_p1_p1(&bvar[0], &fld[25]); 
  pkpm_vars_closure_2x_ser_p1_p1(&bvar[4], &fld[50]); 
  pkpm_vars_closure_2x_ser_p1_p1(&bvar[8], &fld[75]); 
  pkpm_vars_closure_2x_ser_p1_p1(alpha_0_prev, &fld[100]); 
  pkpm_vars_closure_2x_ser_p1_p1(c_h_prev, &fld[125]); 
  // the scale of the speeds of the new closures (the margin of the edge fans) 
  const double s_cell = pkpm_vars_closure_speed_scale(4, fmax(fabs(w_lo), fabs(w_up)), norm_moms, rhs_moms); 
  // the edge fluxes' parts at the w-face nodes and their p=1 projections [K, g][e][block] 
  double Kn[400], gn[400], kw_rest[25][4]; 
  for (int n = 0; n < 25; ++n) 
    pkpm_vars_closure_2x_ser_p1_wnode(n, w_lo, w_up, jlo_inv, jup_inv, s_cell, wn, un, fld, Kn, gn, kw_rest[n]); 
  double KG[128]; 
  for (int j = 0; j < 16; ++j) { 
    pkpm_vars_closure_2x_ser_p1_prj(&Kn[j*25], &KG[j*4]); 
    pkpm_vars_closure_2x_ser_p1_prj(&gn[j*25], &KG[(16 + j)*4]); 
  } 
  // the fields at the closure nodes and the closures there 
  double q[196]; 
  for (int j = 0; j < 7; ++j) { 
    pkpm_vars_closure_2x_ser_p1_gauss(&norm_moms[j*4], &q[j*4]); 
    pkpm_vars_closure_2x_ser_p1_gauss(&rhs_moms[j*4], &q[(7 + j)*4]); 
  } 
  for (int j = 0; j < 3; ++j) pkpm_vars_closure_2x_ser_p1_gauss(&bvar[j*4], &q[(14 + j)*4]); 
  for (int j = 0; j < 32; ++j) pkpm_vars_closure_2x_ser_p1_gauss(&KG[j*4], &q[(17 + j)*4]); 
  double sol[88], cond_min = 1.0; 
  int num_null = 0; 
  for (int n = 0; n < 4; ++n) { 
    double cond_n; 
    num_null += pkpm_vars_closure_2x_ser_p1_solve_node(n, w_lo, w_up, q, sol, &cond_n); 
    cond_min = fmin(cond_min, cond_n); 
  } 
  cond[0] = cond_min; 
  if (num_null > 0) { 
    // a node with M0 <= 0 or a non-positive determinant zeroes everything in the cell (the 
    // closures it would have needed are not applied); the rate is that of the known w fluxes 
    for (int n = 0; n < 25; ++n) 
      pkpm_vars_closure_node_rate(kw_rest[n], 0.0, 0.0, &rate_coef[3*n]); 
    rate_coef[75] = 0.0; 
    for (int k = 0; k < 4; ++k) { 
      c_0[k] = 0.0; alpha_0[k] = 0.0; c_h[k] = 0.0; 
    } 
    for (int k = 0; k < 12; ++k) { 
      a_perp[k] = 0.0; 
    } 
    for (int k = 0; k < 32; ++k) { 
      flux_lo[k] = 0.0; flux_up[k] = 0.0; 
    } 
    return num_null; 
  } 
  pkpm_vars_closure_2x_ser_p1_modal_closures(sol, c_0, alpha_0, c_h); 
  for (int a = 0; a < 3; ++a) pkpm_vars_closure_2x_ser_p1_modal_perp(&sol[(3 + a)*4], &a_perp[a*4]); 
  for (int c = 0; c < 8; ++c) { 
    pkpm_vars_closure_2x_ser_p1_modal_flux(&sol[(6 + c)*4], &flux_lo[c*4]); 
    pkpm_vars_closure_2x_ser_p1_modal_flux(&sol[(14 + c)*4], &flux_up[c*4]); 
  } 
 
  // the bound of the w-flux speed at the nodes and the source rate, with the new closures 
  double a0f[25], cf[25]; 
  pkpm_vars_closure_2x_ser_p1_p1(alpha_0, a0f); 
  pkpm_vars_closure_2x_ser_p1_p1(c_h, cf); 
  for (int n = 0; n < 25; ++n) 
    pkpm_vars_closure_node_rate(kw_rest[n], a0f[n], cf[n], &rate_coef[3*n]); 
  rate_coef[75] = pkpm_vars_closure_2x_ser_p1_src(c_0, c_h); 
  return 0; 
} 
