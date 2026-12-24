#include <gkyl_fluid_em_coupling_step_kernels.h> 
GKYL_CU_DH void fluid_em_coupling_blend_2x_ser_p1(int num_species, const int ncomp[GKYL_MAX_SPECIES],
  const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], const double *jacob, double w,
  const double *const *fluid_old, double *const *fluid, const double *em_old, double *em) 
{ 
  // num_species:       number of species. 
  // ncomp:             number of components of the state of each species (4: isothermal Euler, 5: 
  //                    Euler, PKPM or relativistic Euler, 10: ten-moment). 
  // has_energy:        whether the state of each species carries an energy. 
  // is_sr, sr_eos:     whether each species is special relativistic, and its equation of state. 
  // jacob:             Jacobian of the grid at the 4 nodes, carried by the fluid states (NULL: 1). 
  // w:                 weight of the state after the step (0 <= w <= 1). 
  // fluid_old:         the states before the step. 
  // fluid:             the states after the step in, the blended states out (with (1 - w) e_old + w e 
  //                    of the internal energies e: E - |M|^2/(2 rho), or the pressure tensor of a 
  //                    ten-moment species; a relativistic species blends the energies tau of the two 
  //                    states taken to the blended momentum on their isentropes). 
  // em_old, em:        the same for the field (E only; NULL: no field). 
  // X_w = (1 - w) X_old + w X with (1 - w) e_old + w e of the internal energies e: the total 
  // energy (or second moment) less w (1 - w) dM dM/(2 rho) (dM_i dM_j/rho). Of a relativistic 
  // species (D the same in both states), the energy is (1 - w) tau_a + w tau_b of the two states 
  // kicked to the blended momentum at fixed D and entropy (fluid_em_coupling_sr_kick): that of a 
  // species without collisions, whose states share an isentrope, keeps it, and any blend has a 
  // positive pressure (tau above its least value at the blended D and momentum in both). 
  const double ww = w * (1.0 - w); 
  for (int s = 0; s < num_species; ++s) { 
    double rhoq[4], dMq[3][4], Mo[3][4], Mn[3][4], eo[4], en[4]; 
    fluid_em_coupling_2x_ser_p1_nodal(&fluid_old[s][0], rhoq); 
    for (int c = 0; c < 3; ++c) { 
      fluid_em_coupling_2x_ser_p1_nodal(&fluid_old[s][(1 + c) * 4], Mo[c]); 
      fluid_em_coupling_2x_ser_p1_nodal(&fluid[s][(1 + c) * 4], Mn[c]); 
      for (int n = 0; n < 4; ++n) { 
        dMq[c][n] = Mn[c][n] - Mo[c][n]; 
      } 
    } 
    if (is_sr[s]) { 
      fluid_em_coupling_2x_ser_p1_nodal(&fluid_old[s][4 * 4], eo); 
      fluid_em_coupling_2x_ser_p1_nodal(&fluid[s][4 * 4], en); 
    } 
    for (int k = 0; k < ncomp[s] * 4; ++k) { 
      fluid[s][k] = fluid_old[s][k] + w * (fluid[s][k] - fluid_old[s][k]); 
    } 
    if (ncomp[s] == 10) { 
      const int ci[6] = {0, 0, 0, 1, 1, 2}, cj[6] = {0, 1, 2, 1, 2, 2}; 
      for (int k = 0; k < 6; ++k) { 
        double corr[4], corr_m[4]; 
        for (int n = 0; n < 4; ++n) { 
          corr[n] = ww * dMq[ci[k]][n] * dMq[cj[k]][n] / rhoq[n]; 
        } 
        fluid_em_coupling_2x_ser_p1_modal(corr, corr_m); 
        for (int b = 0; b < 4; ++b) { 
          fluid[s][(4 + k) * 4 + b] -= corr_m[b]; 
        } 
      } 
    } else if (has_energy[s]) { 
      double corr[4], corr_m[4]; 
      for (int n = 0; n < 4; ++n) { 
        if (is_sr[s]) { 
          // the physical values (the states carry the Jacobian) 
          const double jac = jacob ? jacob[n] : 1.0, rjac = 1.0 / jac; 
          double Ma[3], Mb[3], dMa[3], dMb[3], tau_a = rjac * eo[n], tau_b = rjac * en[n]; 
          for (int c = 0; c < 3; ++c) { 
            Ma[c] = rjac * Mo[c][n]; 
            Mb[c] = rjac * Mn[c][n]; 
            dMa[c] = w * rjac * dMq[c][n]; 
            dMb[c] = -(1.0 - w) * rjac * dMq[c][n]; 
          } 
          if (w > 0.0) { 
            fluid_em_coupling_sr_kick(&sr_eos[s], true, rjac * rhoq[n], &tau_a, Ma, dMa); 
          } 
          if (w < 1.0) { 
            fluid_em_coupling_sr_kick(&sr_eos[s], true, rjac * rhoq[n], &tau_b, Mb, dMb); 
          } 
          corr[n] = (1.0 - w) * eo[n] + w * en[n] - jac * ((1.0 - w) * tau_a + w * tau_b); 
        } else { 
          const double dm2 = dMq[0][n] * dMq[0][n] + dMq[1][n] * dMq[1][n] + dMq[2][n] * dMq[2][n]; 
          corr[n] = 0.5 * ww * dm2 / rhoq[n]; 
        } 
      } 
      fluid_em_coupling_2x_ser_p1_modal(corr, corr_m); 
      for (int b = 0; b < 4; ++b) { 
        fluid[s][4 * 4 + b] -= corr_m[b]; 
      } 
    } 
  } 
  for (int k = 0; em && k < 3 * 4; ++k) { 
    em[k] = em_old[k] + w * (em[k] - em_old[k]); 
  } 
} 
