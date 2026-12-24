#include <gkyl_fluid_em_coupling_step_kernels.h> 
GKYL_CU_DH void fluid_em_coupling_step_2x_ser_p1(int num_species, const double *mass,
  const double *cv, const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt_old,
  double dt_new, bool is_sync, const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em,
  const double *app_current, const double *curl_current, const double *sigma, const double *jacob,
  const double *jacob_em, int num_pairs, const int (*pair)[2], const double *const *coef,
  const double *const *fric, const double *const *force, const double *const *share_old,
  double *const *avg, double *const *proj, double *rep, double *wshare,
  double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double* GKYL_RESTRICT em) 
{ 
  // num_species:       number of species (momentum equations). 
  // mass:              mass of each species, with collisions among the species (NULL: none). 
  // cv:                heat capacity per particle c of each species, e = c n T (NULL: 3/2). 
  // has_energy:        whether the state of each species carries an energy (not isothermal Euler). 
  // is_sr, sr_eos:     whether each species is special relativistic, and its equation of state (a solve 
  //                    with relativistic species has no collisions). 
  // qbym:              charge/mass ratio of each species. 
  // epsilon0:          permittivity of free space. 
  // is_field_static:   true if the self-consistent electric field takes no fluid current. 
  // dt_old, dt_new:    the transport steps before (0 at the start of a run) and after the source step, 
  //                    whose solve is over (dt_old + dt_new)/2. 
  // is_sync:           the source step of the output (dt_old = dt_new, the share that of the step before). 
  // app_accel:         applied accelerations [ax, ay, az] per species. 
  // ext_em:            external fields [Ex, Ey, Ez, Bx, By, Bz] at each of the 4 nodes (node n: ext_em[6*n + c]). 
  // app_current:       applied current [Jx, Jy, Jz] at each of the 4 nodes (node n: app_current[3*n + c]). 
  // curl_current:      expansions of the other known currents of the step [Jx, Jy, Jz] (the effective 
  //                    current of the curl of B and the currents of species outside the solve). 
  // sigma:             resistive layer, the damping rate of E at the 4 nodes (NULL: none). 
  // jacob:             Jacobian of the grid at the 4 nodes, carried by the fluid states (NULL: 1). 
  // jacob_em:          Jacobian of the grid at the 4 nodes, carried by em and curl_current (NULL: 1). 
  // num_pairs, pair:   number of pairs of colliding species, and the two species of each. 
  // coef:              exchange coefficient K of each pair at the 4 nodes (node n: coef[p][n]). 
  // fric:              collisions of each species with static species at the 4 nodes (node n: 
  //                    fric[s][FLUID_EM_COUPLING_COLL_NUM_STATIC*n + c]; NULL, or NULL for a species: none). 
  // force:             force of the transport step on each species, expansions [Fx, Fy, Fz] times the 
  //                    Jacobian of the grid. 
  //                    coef and fric are NULL where the solve has none. 
  // avg:               output with collisions, the averages of the solve of each species at the 4 
  //                    nodes (node n: avg[s][FLUID_EM_COUPLING_COLL_NUM_AVG*n + c]; NULL: not written). 
  // share_old:         the share of the force the transport step before took back, its work per unit 
  //                    time at the flows of its stages and the share of its second stage less that of 
  //                    its first, expansions [Px, Py, Pz, W, Dx, Dy, Dz] times the Jacobian of the grid 
  //                    (FLUID_EM_COUPLING_COLL_NUM_SPLIT; NULL, or NULL for a species: none). 
  // proj:              output, the projector of the share of the force of the transport step after at 
  //                    the 4 nodes: proj[s][num_species*n + r] the weight of the force of species r in the 
  //                    share of species s at node n, which that step takes back stage by stage (not written 
  //                    for the output; NULL, or NULL for a species: not written). 
  // rep:               output, the work of the kicks of the momenta less that of the offsets at the 
  //                    time-centred flows, summed over the species, the expansion times the Jacobian of 
  //                    the grid (NULL: not written). 
  // wshare:            output, the work of the impulse of the share in the solve at its flows, summed 
  //                    over the species, the expansion times the Jacobian of the grid (NULL: not 
  //                    written). 
  // fluid, em:         the staggered state in, the next one out (fluid_em_coupling_coll_node_split_step, 
  //                    fluid_em_coupling_sr_node_split_step; the density is unchanged). 
  const double dt = 0.5 * (dt_old + dt_new); 
  double emq[6][4], Jq[3][4], repq[4], wshq[4]; 
  double flq[GKYL_MAX_SPECIES][5][4], aq[GKYL_MAX_SPECIES][3][4], Fq[GKYL_MAX_SPECIES][3][4]; 
  double shoq[GKYL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_SPLIT][4]; 
  bool any_sr = false; 
  for (int c = 0; c < 6; ++c) { 
    fluid_em_coupling_2x_ser_p1_nodal(&em[c * 4], emq[c]); 
  } 
  for (int c = 0; c < 3; ++c) { 
    fluid_em_coupling_2x_ser_p1_nodal(&curl_current[c * 4], Jq[c]); 
  } 
  for (int s = 0; s < num_species; ++s) { 
    any_sr = any_sr || is_sr[s]; 
    for (int c = 0; c < (has_energy[s] ? 5 : 4); ++c) { 
      fluid_em_coupling_2x_ser_p1_nodal(&fluid[s][c * 4], flq[s][c]); 
    } 
    for (int c = 0; c < 3; ++c) { 
      fluid_em_coupling_2x_ser_p1_nodal(&app_accel[s][c * 4], aq[s][c]); 
      fluid_em_coupling_2x_ser_p1_nodal(&force[s][c * 4], Fq[s][c]); 
    } 
    for (int c = 0; c < FLUID_EM_COUPLING_COLL_NUM_SPLIT; ++c) { 
      if (share_old && share_old[s]) { 
        fluid_em_coupling_2x_ser_p1_nodal(&share_old[s][c * 4], shoq[s][c]); 
      } else { 
        for (int n = 0; n < 4; ++n) { 
          shoq[s][c][n] = 0.0; 
        } 
      } 
    } 
  } 
 
  for (int n = 0; n < 4; ++n) { 
    const double jac = jacob ? jacob[n] : 1.0, rjac = 1.0 / jac; 
    const double jac_em = jacob_em ? jacob_em[n] : 1.0, rjac_em = 1.0 / jac_em; 
    double E_n[3], extE_n[3], B_n[3], J_n[3]; 
    for (int c = 0; c < 3; ++c) { 
      E_n[c] = rjac_em * emq[c][n]; 
      extE_n[c] = ext_em[6 * n + c]; 
      B_n[c] = rjac_em * emq[3 + c][n] + ext_em[6 * n + 3 + c]; 
      J_n[c] = rjac_em * Jq[c][n] + app_current[3 * n + c]; 
    } 
    double rho_n[GKYL_MAX_SPECIES], en_n[GKYL_MAX_SPECIES], den_n[GKYL_MAX_SPECIES]; 
    double M_n[3 * GKYL_MAX_SPECIES], M_old[3 * GKYL_MAX_SPECIES], a_n[3 * GKYL_MAX_SPECIES]; 
    double F_n[3 * GKYL_MAX_SPECIES], eint_n[GKYL_MAX_SPECIES], eint_old[GKYL_MAX_SPECIES]; 
    double sho_n[GKYL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_SPLIT]; 
    const double *fric_n[GKYL_MAX_SPECIES]; 
    for (int s = 0; s < num_species; ++s) { 
      double m2 = 0.0; 
      rho_n[s] = rjac * flq[s][0][n]; 
      en_n[s] = has_energy[s] ? rjac * flq[s][4][n] : 0.0; 
      for (int c = 0; c < 3; ++c) { 
        M_n[3 * s + c] = rjac * flq[s][1 + c][n]; 
        M_old[3 * s + c] = M_n[3 * s + c]; 
        a_n[3 * s + c] = aq[s][c][n]; 
        F_n[3 * s + c] = rjac * Fq[s][c][n]; 
        m2 += M_n[3 * s + c] * M_n[3 * s + c]; 
      } 
      for (int c = 0; c < FLUID_EM_COUPLING_COLL_NUM_SPLIT; ++c) { 
        sho_n[s][c] = rjac * shoq[s][c][n]; 
      } 
      eint_n[s] = has_energy[s] ? en_n[s] - 0.5 * m2 / rho_n[s] : 0.0; 
      eint_old[s] = eint_n[s]; 
      fric_n[s] = fric && fric[s] ? &fric[s][FLUID_EM_COUPLING_COLL_NUM_STATIC * n] : 0; 
    } 
    const double sigma_dt = (sigma ? sigma[n] : 0.0) * dt; 
    double rep_n = 0.0, wsh_n = 0.0; 
    if (any_sr) { 
      fluid_em_coupling_sr_node_split_step( 
        num_species, qbym, is_sr, sr_eos, epsilon0, is_field_static, dt_old, dt_new, sigma_dt, rho_n, 
        en_n, a_n, F_n, extE_n, B_n, J_n, M_n, E_n, den_n, &rep_n 
      ); 
      for (int s = 0; s < num_species; ++s) { 
        for (int r = 0; !is_sync && proj && proj[s] && r < num_species; ++r) { 
          proj[s][num_species * n + r] = 0.0; 
        } 
      } 
    } else { 
      double K_n[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES]; 
      for (int s = 0; s < num_species; ++s) { 
        for (int r = 0; r < num_species; ++r) { 
          K_n[s][r] = 0.0; 
        } 
      } 
      for (int p = 0; p < num_pairs; ++p) { 
        K_n[pair[p][0]][pair[p][1]] = coef[p][n]; 
        K_n[pair[p][1]][pair[p][0]] = coef[p][n]; 
      } 
      double avg_n[GKYL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_AVG]; 
      double proj_n[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES]; 
      fluid_em_coupling_coll_node_split_step( 
        num_species, mass, cv, qbym, epsilon0, is_field_static, dt_old, dt_new, is_sync, sigma_dt, 
        has_energy, rho_n, a_n, fric_n, (const double (*)[GKYL_MAX_SPECIES])K_n, F_n, 
        share_old ? (const double (*)[FLUID_EM_COUPLING_COLL_NUM_SPLIT])sho_n : 0, extE_n, B_n, J_n, 
        M_n, eint_n, E_n, avg_n, proj_n, &rep_n, &wsh_n 
      ); 
      for (int s = 0; s < num_species; ++s) { 
        for (int c = 0; avg && avg[s] && c < FLUID_EM_COUPLING_COLL_NUM_AVG; ++c) { 
          avg[s][FLUID_EM_COUPLING_COLL_NUM_AVG * n + c] = avg_n[s][c]; 
        } 
        for (int r = 0; !is_sync && proj && proj[s] && r < num_species; ++r) { 
          proj[s][num_species * n + r] = proj_n[s][r]; 
        } 
        // the change of |M|^2/(2 rho) as a product, and of the internal energy 
        double dm2 = 0.0; 
        for (int c = 0; c < 3; ++c) { 
          dm2 += (M_n[3 * s + c] - M_old[3 * s + c]) * (M_n[3 * s + c] + M_old[3 * s + c]); 
        } 
        den_n[s] = 0.5 * dm2 / rho_n[s] + (eint_n[s] - eint_old[s]); 
      } 
    } 
    repq[n] = jac * rep_n; 
    wshq[n] = jac * wsh_n; 
    for (int c = 0; c < 3; ++c) { 
      emq[c][n] = jac_em * E_n[c]; 
    } 
    for (int s = 0; s < num_species; ++s) { 
      for (int c = 0; c < 3; ++c) { 
        flq[s][1 + c][n] = jac * M_n[3 * s + c]; 
      } 
      if (has_energy[s]) { 
        flq[s][4][n] += jac * den_n[s]; 
      } 
    } 
  } 
 
  if (!is_field_static) { 
    for (int c = 0; c < 3; ++c) { 
      fluid_em_coupling_2x_ser_p1_modal(emq[c], &em[c * 4]); 
    } 
  } 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 1; c < (has_energy[s] ? 5 : 4); ++c) { 
      fluid_em_coupling_2x_ser_p1_modal(flq[s][c], &fluid[s][c * 4]); 
    } 
  } 
  if (rep) { 
    fluid_em_coupling_2x_ser_p1_modal(repq, rep); 
  } 
  if (wshare) { 
    fluid_em_coupling_2x_ser_p1_modal(wshq, wshare); 
  } 
} 
