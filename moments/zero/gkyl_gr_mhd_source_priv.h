#pragma once

// Geometric source of general relativistic ideal MHD (gkyl_wv_gr_mhd.h) on a stationary
// spacetime, for the state sqrt(gamma) [D, S_i, tau, B^i, psi].
//
// Momentum and energy (Valencia, Anton et al., ApJ 637, 296 (2006)), with E = tau + D:
//   d_t (sqrt(gamma) S_j) = sqrt(gamma) [alpha S^ik d_j gamma_ik / 2 + S_i d_j beta^i - E d_j alpha],
//   d_t (sqrt(gamma) tau) = sqrt(gamma) [S^j_k d_j beta^k + S^ij beta^k d_k gamma_ij / 2 - S^j d_j alpha],
// the last the form of alpha S^ij K_ij - S^j d_j alpha for a metric that does not depend on time,
// with the stress of the gas and of the field seen by the Eulerian observer, in its orthonormal
// frame S^ab = rho h W^2 v^a v^b + (p + (B^2 + E^2)/2) delta^ab - E^a E^b - B^a B^b, E = -v x B.
//
// Induction: the flux of the field through a face is lenr F - shift q of its frame components
// (gkyl_wv_gr_mhd.h), that of
//   d_t (sqrt(gamma) B^i) + d_j [sqrt(gamma) ((alpha v^j - beta^j) B^i - alpha v^i B^j)] = 0,
// which is the induction equation of Valencia without the term -beta^i d_j (sqrt(gamma) B^j) (zero
// without divergence) and without the term
//   d_t (sqrt(gamma) B^i) = -sqrt(gamma) B^j d_j beta^i,
// applied here. Dropping the first makes the divergence waves move with the Eulerian observer,
// inside the light cone (inward inside the horizon).
//
// GLM: the flux form of gkyl_wv_gr_mhd.h is that of
//   (d_t - beta^i d_i) psi = -alpha c_h D_i B^i (+ damping),
//   d_t B^i + (induction) = -alpha c_h D^i psi,
// which leaves out of the flux the terms
//   d_t (sqrt(gamma) psi) = c_h sqrt(gamma) B^i d_i alpha - psi d_i (sqrt(gamma) beta^i),
//   d_t (sqrt(gamma) B^i) = c_h psi d_j (sqrt(gamma) alpha gamma^ij).
// The first keeps psi = 0 for a field without divergence where the lapse varies along it (the
// flux of psi, alpha c_h sqrt(gamma) B^i, then has a divergence); the others act on psi alone.
//
// In the terms with sqrt(gamma) B^j, d_j alpha and d_j beta^i are differences across the cell in
// direction j (of the metric at the centres of its faces, where the solver takes it): the flux of
// a face then cancels them for a field with sqrt(gamma) B^j uniform along direction j (and psi =
// 0), which stays as it is.

#include <math.h>

#include <gkyl_gr_metric_point.h>
#include <gkyl_sr_mhd_frame.h>
#include <gkyl_wv_gr_mhd_priv.h>

// Metric at a cell centre with its orthonormal frame.
struct gr_mhd_source_cell {
  struct gkyl_gr_metric_point mp; // Metric and its gradient.
  struct gr_mhd_frame frame; // Frame of the metric (gr_mhd_frame_from_metric).
  // Gradients of the lapse and of the shift in the terms with sqrt(gamma) B^j: dlapse_face[j] =
  // (alpha(x + dx_j/2) - alpha(x - dx_j/2))/dx_j, dshift_face[j][i] the same of beta^i.
  double dlapse_face[3];
  double dshift_face[3][3];
  // Whether any gradient of the metric is nonzero (the rate of a cell without one is zero).
  bool has_source;
};

/**
 * Rates of the momentum and of the energy from the stress seen by the Eulerian observer (see the
 * top of this header), per unit of the density factor of the state.
 *
 * @param mp Metric and its gradient at the point.
 * @param sij Stress S^ij.
 * @param smix Stress S^i_j.
 * @param scov Momentum S_i.
 * @param scon Momentum S^i.
 * @param energy Energy density E = tau + D.
 * @param rate_mom On output, the rate of the momentum.
 * @return Rate of the energy tau.
 */
GKYL_CU_DH static inline double
gr_mhd_source_stress_rate(
  const struct gkyl_gr_metric_point *mp, const double sij[3][3], const double smix[3][3],
  const double *scov, const double *scon, double energy, double *rate_mom
)
{
  for (int j = 0; j < 3; ++j) {
    double acc = -energy * mp->dlapse[j];
    for (int i = 0; i < 3; ++i) {
      acc += scov[i] * mp->dshift[j][i];
      for (int k = 0; k < 3; ++k) {
        acc += 0.5 * mp->lapse * sij[i][k] * mp->dmetric[j][i][k];
      }
    }
    rate_mom[j] = acc;
  }
  double acc = 0.0;
  for (int j = 0; j < 3; ++j) {
    acc -= scon[j] * mp->dlapse[j];
    for (int k = 0; k < 3; ++k) {
      acc += smix[j][k] * mp->dshift[j][k];
      for (int i = 0; i < 3; ++i) {
        acc += 0.5 * sij[i][j] * mp->shift[k] * mp->dmetric[k][i][j];
      }
    }
  }
  return acc;
}

/**
 * Rates of the field and of psi by the geometric source (see the top of this header), carrying the
 * density factor of the state.
 *
 * @param ch Speed of the GLM correction in the fluxes (0 without GLM).
 * @param mp Metric and its gradient at the point.
 * @param q State sq [D, S_i, tau, B^i, psi].
 * @param dlapse_b Gradient of the lapse in the terms with B^j (d_j alpha).
 * @param dshift_b Gradient of the shift in the terms with B^j (dshift_b[j][i] = d_j beta^i).
 * @param rate On output, the rates of the components 5 to 8 of q (the others are not written).
 */
GKYL_CU_DH static inline void
gr_mhd_source_field_rate(
  double ch, const struct gkyl_gr_metric_point *mp, const double *q, const double *dlapse_b,
  const double (*dshift_b)[3], double *rate
)
{
  // Induction: -sqrt(gamma) B^j d_j beta^i.
  for (int i = 0; i < 3; ++i) {
    double acc_b = 0.0;
    for (int j = 0; j < 3; ++j) {
      acc_b -= q[5 + j] * dshift_b[j][i];
    }
    rate[5 + i] = acc_b;
  }
  rate[8] = 0.0;

  // GLM: d_j ln sqrt(gamma) = gamma^kl d_j gamma_kl / 2, d_j gamma^ij = -gamma^ik gamma^jl d_j gamma_kl.
  if (ch > 0.0) {
    double inv[3][3], dlnsq[3];
    gkyl_gr_metric_point_inv(mp, inv);
    for (int j = 0; j < 3; ++j) {
      dlnsq[j] = 0.0;
      for (int k = 0; k < 3; ++k) {
        for (int l = 0; l < 3; ++l) {
          dlnsq[j] += 0.5 * inv[k][l] * mp->dmetric[j][k][l];
        }
      }
    }
    double div_shift = 0.0, b_dlapse = 0.0;
    for (int i = 0; i < 3; ++i) {
      div_shift += mp->dshift[i][i] + mp->shift[i] * dlnsq[i];
      b_dlapse += q[5 + i] * dlapse_b[i];
      // d_j (sqrt(gamma) alpha gamma^ij) / sqrt(gamma).
      double dg = 0.0;
      for (int j = 0; j < 3; ++j) {
        dg += inv[i][j] * (mp->dlapse[j] + mp->lapse * dlnsq[j]);
        for (int k = 0; k < 3; ++k) {
          for (int l = 0; l < 3; ++l) {
            dg -= mp->lapse * inv[i][k] * inv[j][l] * mp->dmetric[j][k][l];
          }
        }
      }
      rate[5 + i] += ch * q[8] * dg;
    }
    rate[8] = ch * b_dlapse - q[8] * div_shift;
  }
}

/**
 * Rate of change of a state by the geometric source (see the top of this header), from its
 * components and primitive variables in an orthonormal frame at the point. The state is densitized
 * by a factor sq (sqrt(gamma)), and so is the rate.
 *
 * @param ch Speed of the GLM correction in the fluxes (0 without GLM).
 * @param mp Metric and its gradient at the point.
 * @param fr Orthonormal frame at the point (its legs and their reciprocals; sqrt_det is not read).
 * @param sq Factor of the state.
 * @param q State sq [D, S_i, tau, B^i, psi].
 * @param ql The state over sq in the frame (gr_mhd_to_frame).
 * @param prim Primitive variables of ql.
 * @param dlapse_b Gradient of the lapse in the terms with B^j (d_j alpha).
 * @param dshift_b Gradient of the shift in the terms with B^j (dshift_b[j][i] = d_j beta^i).
 * @param rate On output, the rate of change of q.
 */
GKYL_CU_DH static inline void
gr_mhd_source_rate_prim(
  double ch, const struct gkyl_gr_metric_point *mp, const struct gr_mhd_frame *fr, double sq,
  const double *q, const double *ql, const struct gkyl_sr_mhd_prim *prim, const double *dlapse_b,
  const double (*dshift_b)[3], double *rate
)
{
  double rsq = 1.0 / sq;
  const struct gkyl_sr_mhd_prim p = *prim;
  const double *v = p.v, *B = &ql[5];
  double ef[3] = {
    -(v[1] * B[2] - v[2] * B[1]), -(v[2] * B[0] - v[0] * B[2]), -(v[0] * B[1] - v[1] * B[0])
  };
  double pr = p.rho * p.theta, rhw2 = p.rho * p.h * p.w * p.w;
  double ptot = pr + 0.5 * (B[0] * B[0] + B[1] * B[1] + B[2] * B[2] + ef[0] * ef[0] +
                            ef[1] * ef[1] + ef[2] * ef[2]);
  double sab[3][3];
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) {
      sab[a][b] = rhw2 * v[a] * v[b] - ef[a] * ef[b] - B[a] * B[b] + (a == b ? ptot : 0.0);
    }
  }

  // Coordinate components: S^ij = e_a^i e_b^j S^ab, S^j_k = e_a^j e^b_k S^ab, S^j = e_a^j S_a.
  double sij[3][3], smix[3][3], scon[3], scov[3];
  for (int i = 0; i < 3; ++i) {
    scov[i] = q[1 + i] * rsq;
    scon[i] = 0.0;
    for (int a = 0; a < 3; ++a) {
      scon[i] += fr->e[a][i] * ql[1 + a];
    }
    for (int j = 0; j < 3; ++j) {
      double acc_ij = 0.0, acc_mix = 0.0;
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          acc_ij += fr->e[a][i] * fr->e[b][j] * sab[a][b];
          acc_mix += fr->e[a][i] * fr->co[b][j] * sab[a][b];
        }
      }
      sij[i][j] = acc_ij;
      smix[i][j] = acc_mix;
    }
  }
  double energy = ql[4] + ql[0];

  double rate_mom[3];
  rate[0] = 0.0;
  rate[4] = sq * gr_mhd_source_stress_rate(mp, sij, smix, scov, scon, energy, rate_mom);
  for (int j = 0; j < 3; ++j) {
    rate[1 + j] = sq * rate_mom[j];
  }
  gr_mhd_source_field_rate(ch, mp, q, dlapse_b, dshift_b, rate);
}

/**
 * Rate of change of a state by the geometric source at a volume node of the DG solver
 * (vlasov/zero/gkyl_dg_gr_mhd.h), from the node primitive variables (as gr_euler_source_node_rate)
 * and with the gradients of the metric at the node in the terms with B^j. The stress is that of the
 * momentum flux, S^ij = S^i v^j - b^i B^j/W + p* gamma^ij, with b^i/W = B^i/W^2 + (v.B) v^i and
 * p* = p + b^2/2.
 *
 * @param ch Speed of the GLM correction (0 without GLM).
 * @param mp Metric and its gradient at the node.
 * @param rjac Reciprocal of the density factor of the state.
 * @param q State J [D, S_i, tau, B^i, psi].
 * @param prim Primitive variables of the node (gr_mhd_node_prim).
 * @param fld Terms of the magnetic field at the node (gr_mhd_node_field_init).
 * @param rate On output, the rate of change of q.
 */
GKYL_CU_DH static inline void
gr_mhd_source_node_rate(
  double ch, const struct gkyl_gr_metric_point *mp, double rjac, const double *q,
  const double *prim, const struct gr_mhd_node_field *fld, double *rate
)
{
  double scov[3], scon[3], b_winv[3];
  for (int i = 0; i < 3; ++i) {
    scov[i] = rjac * q[1 + i];
    b_winv[i] = fld->B[i] * fld->winv2 + fld->vb * prim[i];
  }
  double sij[3][3], smix[3][3];
  for (int i = 0; i < 3; ++i) {
    scon[i] = fld->inv[i][0] * scov[0] + fld->inv[i][1] * scov[1] + fld->inv[i][2] * scov[2];
    for (int j = 0; j < 3; ++j) {
      sij[i][j] = scon[i] * prim[j] - b_winv[i] * fld->B[j] + fld->pstar * fld->inv[i][j];
      smix[i][j] =
        scon[i] * fld->v_cov[j] - b_winv[i] * fld->B_cov[j] + (i == j ? fld->pstar : 0.0);
    }
  }
  double sq = 1.0 / rjac, rate_mom[3];
  rate[0] = 0.0;
  rate[4] =
    sq * gr_mhd_source_stress_rate(mp, sij, smix, scov, scon, rjac * (q[4] + q[0]), rate_mom);
  for (int j = 0; j < 3; ++j) {
    rate[1 + j] = sq * rate_mom[j];
  }
  gr_mhd_source_field_rate(ch, mp, q, mp->dlapse, mp->dshift, rate);
}

/**
 * Rate of change of a state by the geometric source (see the top of this header), in the frame of
 * the metric at a cell centre, with the face-centre differences of the lapse and of the shift in
 * the terms with sqrt(gamma) B^j.
 *
 * @param eos Equation of state.
 * @param ch Speed of the GLM correction in the fluxes (0 without GLM).
 * @param cell Metric and its frame at the point.
 * @param q State sqrt(gamma) [D, S_i, tau, B^i, psi], in the invariant domain.
 * @param rate On output, the rate of change of q.
 */
GKYL_CU_DH static inline void
gr_mhd_source_rate(
  const struct sr_euler_eos *eos, double ch, const struct gr_mhd_source_cell *cell, const double *q,
  double *rate
)
{
  const struct gr_mhd_frame *fr = &cell->frame;
  double sq = fr->sqrt_det, rsq = 1.0 / sq;

  // State and primitive variables in the frame of the metric.
  double ql[9];
  gr_mhd_to_frame(fr, q, ql);
  for (int i = 0; i < 9; ++i) {
    ql[i] *= rsq;
  }
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_frame_prim(eos, ql, &p);
  gr_mhd_source_rate_prim(
    ch, &cell->mp, fr, sq, q, ql, &p, cell->dlapse_face, (const double(*)[3])cell->dshift_face, rate
  );
}

/**
 * Whether a state is in the invariant domain: D > 0 and a recovery without correction, in the
 * frame of the metric.
 *
 * @param eos Equation of state.
 * @param frame Frame of the metric.
 * @param q State sqrt(gamma) [D, S_i, tau, B^i, psi].
 * @return Whether q is admissible.
 */
GKYL_CU_DH static inline bool
gr_mhd_source_admissible(
  const struct sr_euler_eos *eos, const struct gr_mhd_frame *frame, const double *q
)
{
  if (!(q[0] > 0.0)) {
    return false;
  }
  double ql[9], rsq = 1.0 / frame->sqrt_det;
  gr_mhd_to_frame(frame, q, ql);
  for (int i = 0; i < 9; ++i) {
    ql[i] *= rsq;
  }
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_frame_prim(eos, ql, &p);
  return !p.corrected;
}

/**
 * One forward Euler step of the source, with the step halved (up to 30 times, then not taken)
 * until the state stays in the invariant domain.
 *
 * @param eos Equation of state.
 * @param ch Speed of the GLM correction in the fluxes (0 without GLM).
 * @param cell Metric and its frame at the point.
 * @param dt Time-step.
 * @param q State, in the invariant domain.
 * @param qout On output, the state after the step.
 */
GKYL_CU_DH static inline void
gr_mhd_source_forward_euler(
  const struct sr_euler_eos *eos, double ch, const struct gr_mhd_source_cell *cell, double dt,
  const double *q, double *qout
)
{
  double rate[9], frac = 1.0;
  gr_mhd_source_rate(eos, ch, cell, q, rate);
  for (int it = 0; it < 31; ++it) {
    for (int i = 0; i < 9; ++i) {
      qout[i] = q[i] + frac * dt * rate[i];
    }
    if (gr_mhd_source_admissible(eos, &cell->frame, qout)) {
      return;
    }
    frac = it < 29 ? 0.5 * frac : 0.0;
  }
}

/**
 * One step of the source with the three-stage strong-stability-preserving Runge-Kutta scheme.
 *
 * @param eos Equation of state.
 * @param ch Speed of the GLM correction in the fluxes (0 without GLM).
 * @param cell Metric and its frame at the point.
 * @param dt Time-step.
 * @param q State, in the invariant domain; updated in place.
 */
GKYL_CU_DH static inline void
gr_mhd_source_step(
  const struct sr_euler_eos *eos, double ch, const struct gr_mhd_source_cell *cell, double dt,
  double *q
)
{
  double q1[9], q2[9], qe[9];
  gr_mhd_source_forward_euler(eos, ch, cell, dt, q, q1);
  gr_mhd_source_forward_euler(eos, ch, cell, dt, q1, qe);
  for (int i = 0; i < 9; ++i) {
    q2[i] = 0.75 * q[i] + 0.25 * qe[i];
  }
  gr_mhd_source_forward_euler(eos, ch, cell, dt, q2, qe);
  for (int i = 0; i < 9; ++i) {
    q[i] = (1.0 / 3.0) * q[i] + (2.0 / 3.0) * qe[i];
  }
}
