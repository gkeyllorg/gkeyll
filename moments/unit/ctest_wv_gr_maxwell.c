#include <acutest.h>

#include <math.h>

#include <gkyl_maxwell_frame.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_gr_maxwell.h>

// Fluctuations of a face between the states ql and qr with the masks phil and phir.
static void
face_fluct(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, double phil, double phir,
  double *amdq, double *apdq
)
{
  double delta[8], waves[6 * 8], speeds[6];
  for (int i = 0; i < 8; ++i) {
    delta[i] = qr[i] - ql[i];
  }
  gkyl_wv_eqn_waves(eqn, GKYL_WV_HIGH_ORDER_FLUX, delta, ql, qr, phil, phir, waves, speeds);
  gkyl_wv_eqn_qfluct(eqn, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, phil, phir, waves, speeds, amdq, apdq);
}

// The masked side of a face of the surface of the masked cells is, by the boundary condition of
// the surface, the state of the unmasked cell (copy), empty (absorb) or the state the masked cell
// holds (fixed function): the fluctuations of the unmasked cell are those of the face between the
// cell and that state as a second unmasked cell, and the masked cell takes none. Next to a copy the
// unmasked cell takes none either, to round-off. A face between two masked cells has no
// fluctuations. On the face
// of the Cartesian chart of flat space, with both Riemann solvers.
static void
test_masked_side(void)
{
  enum gkyl_maxwell_frame_rp rp_types[2] = {GKYL_MAXWELL_FRAME_RP_LAX, GKYL_MAXWELL_FRAME_RP_ROE};
  enum gkyl_wv_excision_bc bcs[3] = {
    GKYL_WV_EXCISION_COPY, GKYL_WV_EXCISION_ABSORB, GKYL_WV_EXCISION_FIXED_FUNC
  };
  double q_live[8] = {0.3, -0.7, 0.2, 1.1, 0.4, -0.5, 0.25, -0.35};
  double q_masked[8] = {7.0, -3.0, 5.0, 2.0, 9.0, -4.0, 6.0, 8.0};
  double q_empty[8] = {0.0};
  const double *q_side[3] = {q_live, q_empty, q_masked};
  for (int r = 0; r < 2; ++r) {
    for (int b = 0; b < 3; ++b) {
      struct gkyl_wv_eqn *eqn = gkyl_wv_gr_maxwell_inew(&(struct gkyl_wv_gr_maxwell_inp){
        .e_fact = 0.6,
        .b_fact = 1.3,
        .rp_type = rp_types[r],
        .excision_bc = bcs[b],
      });
      TEST_CHECK(gkyl_wv_gr_maxwell_excision_bc(eqn) == bcs[b]);
      double worst = 0.0, worst_masked = 0.0, size = 0.0;
      // The masked cell on the right, then on the left.
      double amdq[8], apdq[8], amdq_ref[8], apdq_ref[8];
      face_fluct(eqn, q_live, q_masked, 1.0, -1.0, amdq, apdq);
      face_fluct(eqn, q_live, q_side[b], 1.0, 1.0, amdq_ref, apdq_ref);
      for (int i = 0; i < 8; ++i) {
        worst = fmax(worst, fabs(amdq[i] - amdq_ref[i]));
        worst_masked = fmax(worst_masked, fabs(apdq[i]));
        size = fmax(size, fabs(amdq[i]));
      }
      face_fluct(eqn, q_masked, q_live, -1.0, 1.0, amdq, apdq);
      face_fluct(eqn, q_side[b], q_live, 1.0, 1.0, amdq_ref, apdq_ref);
      for (int i = 0; i < 8; ++i) {
        worst = fmax(worst, fabs(apdq[i] - apdq_ref[i]));
        worst_masked = fmax(worst_masked, fabs(amdq[i]));
        size = fmax(size, fabs(apdq[i]));
      }
      TEST_CHECK(worst < 1.0e-15);
      TEST_MSG("solver %d, condition %d: unmasked cell, largest difference %g", r, b, worst);
      TEST_CHECK(worst_masked == 0.0);
      TEST_MSG("solver %d, condition %d: fluctuation of the masked cell %g", r, b, worst_masked);
      TEST_CHECK(bcs[b] == GKYL_WV_EXCISION_COPY ? size < 1.0e-15 : size > 0.1);
      TEST_MSG("solver %d, condition %d: fluctuation of the unmasked cell %g", r, b, size);

      // A face between two masked cells.
      double worst_both = 0.0;
      face_fluct(eqn, q_masked, q_live, -1.0, -1.0, amdq, apdq);
      for (int i = 0; i < 8; ++i) {
        worst_both = fmax(worst_both, fmax(fabs(amdq[i]), fabs(apdq[i])));
      }
      TEST_CHECK(worst_both == 0.0);
      gkyl_wv_eqn_release(eqn);
    }
  }
}

TEST_LIST = {{"masked_side", test_masked_side}, {NULL, NULL}};
