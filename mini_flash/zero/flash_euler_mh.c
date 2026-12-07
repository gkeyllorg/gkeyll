#include <gkyl_flash_euler_mh.h>
#include <gkyl_flash_euler_mh_priv.h>
#include <gkyl_util.h>
#include <gkyl_wv_euler.h>

#include <float.h>

struct gkyl_flash_euler_mh *
gkyl_flash_euler_mh_inew(const struct gkyl_flash_euler_mh_inp *inp)
{
  if (inp->use_gpu) {
    gkyl_exit("gkyl_flash_euler_mh: GPU not supported.\n");
  }
  if (inp->grid->ndim != 1) {
    gkyl_exit("gkyl_flash_euler_mh: only 1D is supported.\n");
  }
  if (inp->equation->type != GKYL_EQN_EULER) {
    gkyl_exit("gkyl_flash_euler_mh: equation must be Euler.\n");
  }
  if (inp->equation->num_waves > FLASH_EULER_MH_MAX_WAVES) {
    gkyl_exit("gkyl_flash_euler_mh: Riemann solver has too many waves.\n");
  }
  if (inp->entropy_fix && inp->rp_type != WV_EULER_RP_ROE) {
    gkyl_exit("gkyl_flash_euler_mh: the entropy fix requires the Roe solver.\n");
  }
  if (!(inp->cfl > 0.0 && inp->cfl < 1.0)) {
    gkyl_exit("gkyl_flash_euler_mh: CFL must be in (0, 1).\n");
  }

  struct gkyl_flash_euler_mh *up = gkyl_malloc(sizeof(*up));

  up->grid = *inp->grid;
  up->local_ext = *inp->local_ext;
  up->equation = gkyl_wv_eqn_acquire(inp->equation);
  up->gas_gamma = gkyl_wv_euler_gas_gamma(inp->equation);
  up->cfl = inp->cfl;
  up->entropy_fix = inp->entropy_fix;

  up->face_states = gkyl_array_new(GKYL_DOUBLE, 2 * FLASH_EULER_MH_NEQ, up->local_ext.volume);
  up->flux = gkyl_array_new(GKYL_DOUBLE, FLASH_EULER_MH_NEQ, up->local_ext.volume);

  return up;
}

double
gkyl_flash_euler_mh_max_dt(
  const struct gkyl_flash_euler_mh *up, const struct gkyl_range *update_rng,
  const struct gkyl_array *qin
)
{
  double gas_gamma = up->gas_gamma;
  double max_rate = 0.0; // max (|u|+c)/dx.

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, update_rng);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&up->local_ext, iter.idx);
    double v[FLASH_EULER_MH_NEQ];
    flash_euler_mh_cons_to_prim(gas_gamma, gkyl_array_cfetch(qin, loc), v);
    double rate = (fabs(v[1]) + sqrt(gas_gamma * v[4] / v[0])) / up->grid.dx[0];
    // fmax would silently drop a NaN rate; propagate it instead.
    max_rate = (rate > max_rate || isnan(rate)) ? rate : max_rate;
  }
  return max_rate > 0.0 ? up->cfl / max_rate : (isnan(max_rate) ? max_rate : DBL_MAX);
}

void
gkyl_flash_euler_mh_advance(
  struct gkyl_flash_euler_mh *up, double dt, const struct gkyl_range *update_rng,
  const struct gkyl_array *qin, struct gkyl_array *qout
)
{
  const int dir = 0; // HARDCODE: 1D only.
  double gas_gamma = up->gas_gamma;
  double dtdx = dt / up->grid.dx[dir];
  int idx_nb[GKYL_MAX_DIM];
  struct gkyl_range_iter iter;

  // Extrapolation Stage: Determine the interface states for each cell at the half timestep
  // with characteristic tracing.
  // One ghost layer beyond update_rng is needed for the fluxes on the boundary faces.
  struct gkyl_range trace_rng;
  int ext_one[GKYL_MAX_DIM] = {0};
  ext_one[dir] = 1;
  gkyl_range_extend(&trace_rng, update_rng, ext_one, ext_one);

  gkyl_range_iter_init(&iter, &trace_rng);
  while (gkyl_range_iter_next(&iter)) {
    double v_nb[3][FLASH_EULER_MH_NEQ]; // V_{i-1}, V_i, V_{i+1}.
    for (int s = 0; s < 3; ++s) {
      gkyl_copy_int_arr(update_rng->ndim, iter.idx, idx_nb);
      idx_nb[dir] += s - 1;
      long loc_nb = gkyl_range_idx(&up->local_ext, idx_nb);
      flash_euler_mh_cons_to_prim(gas_gamma, gkyl_array_cfetch(qin, loc_nb), v_nb[s]);
    }

    long loc = gkyl_range_idx(&up->local_ext, iter.idx);
    double *states = gkyl_array_fetch(up->face_states, loc);
    flash_euler_mh_char_trace(
      gas_gamma, dtdx, v_nb[0], v_nb[1], v_nb[2], &states[0], &states[FLASH_EULER_MH_NEQ]
    );
  }

  // Riemann Problem: Solve the RP at the lower face of each cell and the upper face
  // of the last cell.
  struct gkyl_range face_rng;
  int ext_zero[GKYL_MAX_DIM] = {0};
  gkyl_range_extend(&face_rng, update_rng, ext_zero, ext_one);

  gkyl_range_iter_init(&iter, &face_rng);
  while (gkyl_range_iter_next(&iter)) {
    gkyl_copy_int_arr(update_rng->ndim, iter.idx, idx_nb);
    idx_nb[dir] -= 1;
    long loc_l = gkyl_range_idx(&up->local_ext, idx_nb);
    long loc = gkyl_range_idx(&up->local_ext, iter.idx);

    const double *states_l = gkyl_array_cfetch(up->face_states, loc_l);
    const double *states_r = gkyl_array_cfetch(up->face_states, loc);
    flash_euler_mh_riemann_flux(
      up->equation, gas_gamma, up->entropy_fix, &states_l[FLASH_EULER_MH_NEQ], &states_r[0],
      gkyl_array_fetch(up->flux, loc)
    );
  }

  // Final update: update cell-centered conserved variables according to
  // qout = qin - dt/dx*(F_{i+1/2} - F_{i-1/2}).
  gkyl_range_iter_init(&iter, update_rng);
  while (gkyl_range_iter_next(&iter)) {
    gkyl_copy_int_arr(update_rng->ndim, iter.idx, idx_nb);
    idx_nb[dir] += 1;
    long loc_up = gkyl_range_idx(&up->local_ext, idx_nb);
    long loc = gkyl_range_idx(&up->local_ext, iter.idx);

    const double *flux_lo = gkyl_array_cfetch(up->flux, loc);
    const double *flux_up = gkyl_array_cfetch(up->flux, loc_up);
    const double *q_in = gkyl_array_cfetch(qin, loc);
    double *q_out = gkyl_array_fetch(qout, loc);
    for (int k = 0; k < FLASH_EULER_MH_NEQ; ++k) {
      q_out[k] = q_in[k] - dtdx * (flux_up[k] - flux_lo[k]);
    }
  }
}

void
gkyl_flash_euler_mh_release(struct gkyl_flash_euler_mh *up)
{
  gkyl_wv_eqn_release(up->equation);
  gkyl_array_release(up->face_states);
  gkyl_array_release(up->flux);
  gkyl_free(up);
}
