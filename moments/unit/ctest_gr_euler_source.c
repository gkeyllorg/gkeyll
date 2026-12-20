#include <acutest.h>

#include <gkyl_array.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_euler_source.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wv_gr_euler.h>

// Shift of the mapping of the test (binary fractions, so that the mapped cell centres are those of
// the unmapped grid to the last bit).
static const double shift_x = 16.0, shift_y = -8.0;

static void
mapc2p_shift(double t, const double *xc, double *xp, void *ctx)
{
  xp[0] = xc[0] + shift_x;
  xp[1] = xc[1] + shift_y;
}

// Fluid after one step of the source on the grid [lower, upper] with 4 x 2 cells.
static struct gkyl_array *
source_step(
  const double *lower, const double *upper, evalf_t mapc2p, const struct gkyl_wv_eqn *eqn,
  const struct gkyl_gr_spacetime *spacetime
)
{
  int cells[] = {4, 2}, nghost[] = {2, 2};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, lower, upper, cells);
  struct gkyl_range range, range_ext;
  gkyl_create_grid_ranges(&grid, nghost, &range_ext, &range);

  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 5, range_ext.volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    double *q = gkyl_array_fetch(fluid, gkyl_range_idx(&range_ext, iter.idx));
    q[0] = 1.0 + 0.1 * iter.idx[0];
    q[1] = 0.2;
    q[2] = -0.1 * iter.idx[1];
    q[3] = 0.05;
    q[4] = 2.0;
  }

  gkyl_gr_euler_source *src = gkyl_gr_euler_source_inew(&(struct gkyl_gr_euler_source_inp){
    .grid = &grid,
    .range = &range,
    .range_ext = &range_ext,
    .equation = eqn,
    .spacetime = spacetime,
    .mapc2p = mapc2p,
  });
  gkyl_gr_euler_source_advance(src, 0.01, fluid);
  gkyl_gr_euler_source_release(src);
  return fluid;
}

// The source on a mapped grid takes the metric at the physical positions of the cell centres: a
// grid whose mapping is a shift gives the fluid of the unmapped grid at the same positions, and
// not that of the unmapped grid at its computational positions.
void
test_mapped(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.5, 0.0, 0.0, 0.0);
  struct gkyl_wv_eqn *eqn =
    gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){.gas_gamma = 5.0 / 3.0});

  double lower_phys[] = {3.0, 1.0}, upper_phys[] = {7.0, 3.0};
  double lower_comp[] = {3.0 - shift_x, 1.0 - shift_y},
         upper_comp[] = {7.0 - shift_x, 3.0 - shift_y};

  struct gkyl_array *fluid_phys = source_step(lower_phys, upper_phys, 0, eqn, spacetime);
  struct gkyl_array *fluid_mapped =
    source_step(lower_comp, upper_comp, mapc2p_shift, eqn, spacetime);
  struct gkyl_array *fluid_comp = source_step(lower_comp, upper_comp, 0, eqn, spacetime);

  int num_same = 0, num_diff = 0;
  for (long loc = 0; loc < fluid_phys->size; ++loc) {
    const double *q_phys = gkyl_array_cfetch(fluid_phys, loc);
    const double *q_mapped = gkyl_array_cfetch(fluid_mapped, loc);
    const double *q_comp = gkyl_array_cfetch(fluid_comp, loc);
    for (int c = 0; c < 5; ++c) {
      TEST_CHECK(q_mapped[c] == q_phys[c]);
      num_same += q_mapped[c] == q_phys[c];
    }
    num_diff += q_comp[1] != q_phys[1];
  }
  TEST_CHECK(num_same == 5 * fluid_phys->size);
  // The 8 cells of the update range feel a different metric at the computational positions.
  TEST_CHECK(num_diff == 8);

  gkyl_array_release(fluid_phys);
  gkyl_array_release(fluid_mapped);
  gkyl_array_release(fluid_comp);
  gkyl_wv_eqn_release(eqn);
  gkyl_gr_spacetime_release(spacetime);
}

TEST_LIST = {{"mapped", test_mapped}, {NULL, NULL}};
