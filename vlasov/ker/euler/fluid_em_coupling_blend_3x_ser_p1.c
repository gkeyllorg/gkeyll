#include <gkyl_fluid_em_coupling_start_kernels.h> 
GKYL_CU_DH void fluid_em_coupling_blend_3x_ser_p1(int num_species, const int ncomp[GKYL_MAX_SPECIES],
  const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], const double *jacob, double w,
  const double *const *fluid_old, double *const *fluid, const double *em_old, double *em) 
{ 
  // num_species:       number of species. 
  // ncomp:             number of components of the state of each species (4: isothermal Euler, 5: 
  //                    Euler, PKPM or relativistic Euler, 10: ten-moment). 
  // has_energy:        whether the state of each species carries an energy. 
  // is_sr, sr_eos:     whether each species is special relativistic, and its equation of state. 
  // jacob:             Jacobian of the grid at the 8 nodes, carried by the fluid states (NULL: 1). 
  // w:                 weight of the state after the step. 
  // fluid_old:         the states before the step. 
  // fluid:             the states after the step in, the blended states out (with (1 - w) e_old + w e 
  //                    of the internal energies e: E - |M|^2/(2 rho), or the pressure tensor of a 
  //                    ten-moment species). 
  // em_old, em:        the same for the field (E only; NULL: no field). 
  // X_w = (1 - w) X_old + w X with (1 - w) e_old + w e of the internal energies e: the total 
  // energy (or second moment) less w (1 - w) dM dM/(2 rho) (dM_i dM_j/rho) 
  const double ww = w * (1.0 - w); 
  for (int s = 0; s < num_species; ++s) { 
    double rhoq[8], dMq[3][8], Mo[3][8], Mn[3][8], eno[8], enn[8]; 
    fluid_em_coupling_3x_ser_p1_nodal(&fluid_old[s][0], rhoq); 
    for (int c = 0; c < 3; ++c) { 
      fluid_em_coupling_3x_ser_p1_nodal(&fluid_old[s][(1 + c) * 8], Mo[c]); 
      fluid_em_coupling_3x_ser_p1_nodal(&fluid[s][(1 + c) * 8], Mn[c]); 
      for (int n = 0; n < 8; ++n) { 
        dMq[c][n] = Mn[c][n] - Mo[c][n]; 
      } 
    } 
    const bool is_euler = ncomp[s] != 10 && has_energy[s] && !is_sr[s]; 
    if (is_euler && w > 1.0) { 
      fluid_em_coupling_3x_ser_p1_nodal(&fluid_old[s][4 * 8], eno); 
      fluid_em_coupling_3x_ser_p1_nodal(&fluid[s][4 * 8], enn); 
    } 
    for (int k = 0; k < ncomp[s] * 8; ++k) { 
      fluid[s][k] = fluid_old[s][k] + w * (fluid[s][k] - fluid_old[s][k]); 
    } 
    if (ncomp[s] == 10) { 
      const int ci[6] = {0, 0, 0, 1, 1, 2}, cj[6] = {0, 1, 2, 1, 2, 2}; 
      for (int k = 0; k < 6; ++k) { 
        double corr[8], corr_m[8]; 
        for (int n = 0; n < 8; ++n) { 
          corr[n] = ww * dMq[ci[k]][n] * dMq[cj[k]][n] / rhoq[n]; 
        } 
        fluid_em_coupling_3x_ser_p1_modal(corr, corr_m); 
        for (int b = 0; b < 8; ++b) { 
          fluid[s][(4 + k) * 8 + b] -= corr_m[b]; 
        } 
      } 
    } else if (has_energy[s]) { 
      double corr[8], corr_m[8], enq[8], Mq[3][8]; 
      if (is_sr[s]) { 
        fluid_em_coupling_3x_ser_p1_nodal(&fluid[s][4 * 8], enq); 
        for (int c = 0; c < 3; ++c) { 
          fluid_em_coupling_3x_ser_p1_nodal(&fluid[s][(1 + c) * 8], Mq[c]); 
        } 
      } 
      for (int n = 0; n < 8; ++n) { 
        const double dm2 = dMq[0][n] * dMq[0][n] + dMq[1][n] * dMq[1][n] + dMq[2][n] * dMq[2][n]; 
        if (is_sr[s]) { 
          // the inertia D h W of the blended state, which carries the Jacobian as the states do 
          const double jac = jacob ? jacob[n] : 1.0, rjac = 1.0 / jac; 
          const double q5[5] = { 
            rjac * rhoq[n], rjac * Mq[0][n], rjac * Mq[1][n], rjac * Mq[2][n], rjac * enq[n] 
          }; 
          struct sr_euler_prim prim; 
          sr_euler_prim_vars(&sr_eos[s], q5, &prim); 
          double hm1, dh; 
          sr_euler_eos_hm1_dh(&sr_eos[s], prim.theta, &hm1, &dh); 
          const double inertia = rhoq[n] * (1.0 + hm1) * prim.w; 
          const double s2 = Mq[0][n] * Mq[0][n] + Mq[1][n] * Mq[1][n] + Mq[2][n] * Mq[2][n]; 
          const double tau_min = s2 / (sqrt(rhoq[n] * rhoq[n] + s2) + rhoq[n]); 
          corr[n] = fmin(0.5 * ww * dm2 / inertia, 0.5 * (enq[n] - tau_min)); 
        } else { 
          corr[n] = 0.5 * ww * dm2 / rhoq[n]; 
          if (w > 1.0) { 
            // an extrapolation keeps at least half of the internal energy after the step 
            double ko = 0.0, kn = 0.0; 
            for (int c = 0; c < 3; ++c) { 
              ko += Mo[c][n] * Mo[c][n]; 
              kn += Mn[c][n] * Mn[c][n]; 
            } 
            const double eo = eno[n] - 0.5 * ko / rhoq[n], en = enn[n] - 0.5 * kn / rhoq[n]; 
            const double ew = eo + w * (en - eo); 
            if (ew < 0.5 * en) { 
              corr[n] -= 0.5 * en - ew; 
            } 
          } 
        } 
      } 
      fluid_em_coupling_3x_ser_p1_modal(corr, corr_m); 
      for (int b = 0; b < 8; ++b) { 
        fluid[s][4 * 8 + b] -= corr_m[b]; 
      } 
    } 
  } 
  for (int k = 0; em && k < 3 * 8; ++k) { 
    em[k] = em_old[k] + w * (em[k] - em_old[k]); 
  } 
} 
