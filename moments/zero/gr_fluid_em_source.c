#include <gkyl_alloc.h>
#include <gkyl_fluid_em_coupling_sr_node.h>
#include <gkyl_gr_fluid_em_source.h>

// Orthonormal frame of the Eulerian observer at the centre of a cell.
struct gr_fluid_em_frame {
  double lapse; // alpha.
  double sqrt_det; // sqrt(det gamma_ij).
  double shift[3]; // beta^i.
  double triad[3][3]; // e_i^a (coordinate index i, leg index a).
  double triad_inv[3][3]; // e_a^i (leg index a, coordinate index i).
};

struct gkyl_gr_fluid_em_source {
  struct gkyl_range range, range_ext; // Update range and the range of the arrays.
  int num_species; // Number of fluids.
  double qbym[GKYL_MAX_SPECIES]; // Charge to mass ratio of each fluid.
  struct sr_euler_eos eos[GKYL_MAX_SPECIES]; // Equation of state of each fluid.
  bool is_sr[GKYL_MAX_SPECIES]; // Whether each fluid is relativistic (all are).
  struct gkyl_array *frame; // Frame of each cell.
  struct gkyl_array *mask; // Cells with a negative value are left as they are (may be 0).
};

gkyl_gr_fluid_em_source *
gkyl_gr_fluid_em_source_inew(const struct gkyl_gr_fluid_em_source_inp *inp)
{
  gkyl_gr_fluid_em_source *up = gkyl_malloc(sizeof(*up));
  up->range = *inp->range;
  up->range_ext = *inp->range_ext;
  up->num_species = inp->num_species;
  for (int s = 0; s < inp->num_species; ++s) {
    if (inp->equation[s]->type != GKYL_EQN_GR_EULER) {
      gkyl_exit("gkyl_gr_fluid_em_source_inew: the equation of a fluid is not gkyl_wv_gr_euler.");
    }
    // The base of the general relativistic object is its special relativistic object.
    up->eos[s] = container_of(inp->equation[s], struct wv_sr_euler, eqn)->eos;
    up->qbym[s] = inp->qbym[s];
    up->is_sr[s] = true;
  }
  up->mask = inp->mask ? gkyl_array_acquire(inp->mask) : 0;
  up->frame = gkyl_array_new(GKYL_USER, sizeof(struct gr_fluid_em_frame), up->range_ext.volume);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&up->range_ext, iter.idx);
    if (up->mask && ((const double *)gkyl_array_cfetch(up->mask, loc))[0] < 0.0) {
      continue;
    }
    double xc[3] = {0.0, 0.0, 0.0}, xp[3] = {0.0, 0.0, 0.0};
    gkyl_rect_grid_cell_center(inp->grid, iter.idx, xc);
    if (inp->mapc2p) {
      inp->mapc2p(0.0, xc, xp, inp->c2p_ctx);
    } else {
      gkyl_copy_double_arr(3, xc, xp);
    }
    struct gkyl_gr_metric_point mp;
    inp->spacetime->metric_point_func(inp->spacetime, 0.0, xp[0], xp[1], xp[2], &mp);

    struct gr_fluid_em_frame *fr = gkyl_array_fetch(up->frame, loc);
    fr->lapse = mp.lapse;
    gkyl_gr_metric_point_triad(3, &mp, fr->triad, fr->triad_inv);
    // the triad is a triangular matrix
    fr->sqrt_det = fr->triad[0][0] * fr->triad[1][1] * fr->triad[2][2];
    gkyl_copy_double_arr(3, mp.shift, fr->shift);
  }
  return up;
}

// Coupling over a time step dt in one cell, with the charge density of the background times
// sqrt(gamma).
static void
gr_fluid_em_source_cell(
  const gkyl_gr_fluid_em_source *up, const struct gr_fluid_em_frame *fr, double dt,
  double *q[GKYL_MAX_SPECIES], double *em, double background
)
{
  int ns = up->num_species;
  double inv_det = 1.0 / fr->sqrt_det;

  // The state in the frame, without the factor sqrt(gamma): S_a = e_a^i S_i and D^a = e_i^a D^i.
  double rho[GKYL_MAX_SPECIES], energy[GKYL_MAX_SPECIES], denergy[GKYL_MAX_SPECIES];
  double mom[3 * GKYL_MAX_SPECIES], accel[3 * GKYL_MAX_SPECIES];
  double rho_q = 0.0, inertia = 0.0, mom_tot[3] = {0.0, 0.0, 0.0};
  for (int s = 0; s < ns; ++s) {
    rho[s] = inv_det * q[s][0];
    energy[s] = inv_det * q[s][4];
    rho_q += up->qbym[s] * rho[s];
    inertia += rho[s] + energy[s];
    for (int a = 0; a < 3; ++a) {
      const double *leg = fr->triad_inv[a];
      mom[3 * s + a] = inv_det * (leg[0] * q[s][1] + leg[1] * q[s][2] + leg[2] * q[s][3]);
      accel[3 * s + a] = 0.0;
      mom_tot[a] += mom[3 * s + a];
    }
  }
  double rho_bg = inv_det * background;
  double E[3], B[3], current[3];
  const double ext_E[3] = {0.0, 0.0, 0.0};
  for (int a = 0; a < 3; ++a) {
    double shift = 0.0;
    E[a] = B[a] = 0.0;
    for (int i = 0; i < 3; ++i) {
      E[a] += inv_det * fr->triad[i][a] * em[i];
      B[a] += inv_det * fr->triad[i][a] * em[3 + i];
      shift += fr->triad[i][a] * fr->shift[i];
    }
    // Without the current of the charge density that moves with the bulk flow, alpha v - beta. The
    // shift has cancelled for the charge of the fluids, but not for the background, without current.
    current[a] = -(rho_q + rho_bg) * mom_tot[a] / inertia + rho_bg * shift / fr->lapse;
  }

  // (1, 1, 1/2): the coefficients of a point outside of any resistive layer
  fluid_em_coupling_sr_node_solve(
    ns, up->qbym, up->is_sr, up->eos, 1.0, false, fr->lapse * dt, 1.0, 1.0, 0.5, rho, energy, accel,
    ext_E, B, current, mom, E, denergy
  );

  for (int s = 0; s < ns; ++s) {
    for (int i = 0; i < 3; ++i) {
      const double *co = fr->triad[i];
      q[s][1 + i] =
        fr->sqrt_det * (co[0] * mom[3 * s] + co[1] * mom[3 * s + 1] + co[2] * mom[3 * s + 2]);
    }
    q[s][4] += fr->sqrt_det * denergy[s];
  }
  for (int i = 0; i < 3; ++i) {
    em[i] = fr->sqrt_det *
            (fr->triad_inv[0][i] * E[0] + fr->triad_inv[1][i] * E[1] + fr->triad_inv[2][i] * E[2]);
  }
}

void
gkyl_gr_fluid_em_source_bulk_velocity(
  const gkyl_gr_fluid_em_source *up, struct gkyl_array *const fluid[], struct gkyl_array *vel
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&up->range_ext, iter.idx);
    double *w = gkyl_array_fetch(vel, loc);
    if (up->mask && ((const double *)gkyl_array_cfetch(up->mask, loc))[0] < 0.0) {
      w[0] = w[1] = w[2] = 0.0;
      continue;
    }
    double inertia = 0.0, mom[3] = {0.0, 0.0, 0.0};
    for (int s = 0; s < up->num_species; ++s) {
      const double *q = gkyl_array_cfetch(fluid[s], loc);
      inertia += q[0] + q[4];
      for (int i = 0; i < 3; ++i) {
        mom[i] += q[1 + i];
      }
    }
    // w^i = alpha e_a^i v^a - beta^i, with v^a = e_a^i S_i / (D + tau)
    const struct gr_fluid_em_frame *fr = gkyl_array_cfetch(up->frame, loc);
    for (int i = 0; i < 3; ++i) {
      w[i] = -fr->shift[i];
    }
    for (int a = 0; a < 3; ++a) {
      const double *leg = fr->triad_inv[a];
      double v = (leg[0] * mom[0] + leg[1] * mom[1] + leg[2] * mom[2]) / inertia;
      for (int i = 0; i < 3; ++i) {
        w[i] += fr->lapse * leg[i] * v;
      }
    }
  }
}

void
gkyl_gr_fluid_em_source_advance(
  const gkyl_gr_fluid_em_source *up, double dt, struct gkyl_array *const fluid[],
  struct gkyl_array *em, const struct gkyl_array *background
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&up->range_ext, iter.idx);
    if (up->mask && ((const double *)gkyl_array_cfetch(up->mask, loc))[0] < 0.0) {
      continue;
    }
    double *q[GKYL_MAX_SPECIES];
    for (int s = 0; s < up->num_species; ++s) {
      q[s] = gkyl_array_fetch(fluid[s], loc);
    }
    double rho_bg = background ? ((const double *)gkyl_array_cfetch(background, loc))[0] : 0.0;
    gr_fluid_em_source_cell(
      up, gkyl_array_cfetch(up->frame, loc), dt, q, gkyl_array_fetch(em, loc), rho_bg
    );
  }
}

void
gkyl_gr_fluid_em_source_release(gkyl_gr_fluid_em_source *up)
{
  gkyl_array_release(up->frame);
  if (up->mask) {
    gkyl_array_release(up->mask);
  }
  gkyl_free(up);
}
