// Tests for the Euler (fluid) DG equation object constructor.
//
#include <acutest.h>

#include <gkyl_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_euler.h>
#include <gkyl_dg_euler_priv.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_wv_euler.h>
#include <gkyl_wv_iso_euler.h>

static void
mk_grid(
  struct gkyl_rect_grid *grid, struct gkyl_range *range, int ndim, const double *lower,
  const double *upper, const int *cells
)
{
  gkyl_rect_grid_init(grid, ndim, lower, upper, cells);
  gkyl_range_init_from_shape(range, ndim, cells);
}

// An Euler equation object on the grid, with the records of its geometry (the identity map).
struct euler_eqn_test {
  struct gkyl_dg_metric_records *records;
  struct gkyl_array *conf_flux_surf; // numerical fluxes on the lower faces of each cell
  struct gkyl_dg_eqn *eqn;
};

static struct euler_eqn_test
mk_eqn(
  const struct gkyl_basis *cbasis, const struct gkyl_rect_grid *grid,
  const struct gkyl_range *crange, const struct gkyl_wv_eqn *wv,
  const enum gkyl_dg_fluid_flux_bc *bc
)
{
  struct euler_eqn_test et;
  et.records = gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
    .grid = grid,
    .conf_basis = cbasis,
    .range = crange,
  });
  et.conf_flux_surf = gkyl_array_new(
    GKYL_DOUBLE, gkyl_dg_conf_flux_surf_num_comp(cbasis, wv->num_equations), crange->volume
  );
  struct gkyl_dg_euler_inp inp = {
    .cbasis = cbasis,
    .conf_range = crange,
    .wv_eqn = wv,
    .records = et.records,
    .conf_flux_surf = et.conf_flux_surf,
    .use_gpu = false,
  };
  for (int e = 0; e < 2 * cbasis->ndim; ++e) {
    inp.bc[e] = bc ? bc[e] : GKYL_DG_FLUID_FLUX_BC_NONE;
  }
  et.eqn = gkyl_dg_euler_inew(&inp);
  return et;
}

static void
release_eqn(struct euler_eqn_test *et)
{
  gkyl_dg_eqn_release(et->eqn);
  gkyl_array_release(et->conf_flux_surf);
  gkyl_dg_metric_records_release(et->records);
}

void
test_euler_1x_p1()
{
  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 1);

  struct gkyl_rect_grid grid;
  struct gkyl_range crange;
  mk_grid(&grid, &crange, 1, (double[]){0.0}, (double[]){1.0}, (int[]){16});

  double gas_gamma = 1.4;
  struct gkyl_wv_eqn *wv = gkyl_wv_euler_new(gas_gamma, false);

  struct euler_eqn_test et = mk_eqn(&cbasis, &grid, &crange, wv, 0);
  struct gkyl_dg_eqn *eqn = et.eqn;

  // Euler has 5 conserved variables (rho, momentum x3, energy)
  TEST_CHECK(eqn->num_equations == 5);
  TEST_CHECK(eqn->num_equations == wv->num_equations);

  TEST_CHECK(eqn->vol_term != 0);
  TEST_CHECK(eqn->surf_term != 0);
  // the faces with a flux boundary condition store its flux: no boundary surface term
  TEST_CHECK(eqn->boundary_surf_term == 0);
  TEST_CHECK(eqn->on_dev == eqn);

  struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  TEST_CHECK(euler->conf_range.volume == 16);
  TEST_CHECK(euler->conf_range.ndim == 1);
  TEST_CHECK(euler->surf[0] != 0);

  // the arrays of the input and the kernels of the volume and surface terms
  TEST_CHECK(euler->face_frame == et.records->face);
  TEST_CHECK(euler->face_map == et.records->face_map);
  TEST_CHECK(euler->metric_vol == et.records->vol);
  TEST_CHECK(euler->vol_map == et.records->vol_map);
  TEST_CHECK(euler->chart_src == 0);
  TEST_CHECK(euler->conf_flux_surf == et.conf_flux_surf);
  TEST_CHECK(euler->num_surf == 1);
  TEST_CHECK(euler->surf[0] == euler_surfx_1x_ser_p1);
  TEST_CHECK(euler->vol == euler_vol_1x_ser_p1);
  TEST_CHECK(euler->flux_surf[0] == euler_flux_surfx_1x_ser_p1);
  TEST_CHECK(euler->edge_flux_surf[0] == euler_edge_flux_surfx_1x_ser_p1);

  release_eqn(&et);
  gkyl_wv_eqn_release(wv);
}

void
test_euler_2x_p1()
{
  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, 2, 1);

  struct gkyl_rect_grid grid;
  struct gkyl_range crange;
  mk_grid(&grid, &crange, 2, (double[]){0.0, 0.0}, (double[]){1.0, 1.0}, (int[]){8, 4});

  double gas_gamma = 5.0 / 3.0;
  struct gkyl_wv_eqn *wv = gkyl_wv_euler_new(gas_gamma, false);

  struct euler_eqn_test et = mk_eqn(&cbasis, &grid, &crange, wv, 0);
  struct gkyl_dg_eqn *eqn = et.eqn;

  TEST_CHECK(eqn->num_equations == 5);
  TEST_CHECK(eqn->vol_term != 0);

  struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  TEST_CHECK(euler->conf_range.volume == 32);
  TEST_CHECK(euler->conf_range.ndim == 2);
  TEST_CHECK(euler->surf[0] != 0);
  TEST_CHECK(euler->surf[1] != 0);

  release_eqn(&et);
  gkyl_wv_eqn_release(wv);
}

void
test_euler_3x_p1()
{
  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, 3, 1);

  struct gkyl_rect_grid grid;
  struct gkyl_range crange;
  mk_grid(&grid, &crange, 3, (double[]){0.0, 0.0, 0.0}, (double[]){1.0, 1.0, 1.0}, (int[]){4, 3, 2});

  struct gkyl_wv_eqn *wv = gkyl_wv_euler_new(1.4, false);

  struct euler_eqn_test et = mk_eqn(&cbasis, &grid, &crange, wv, 0);
  struct gkyl_dg_eqn *eqn = et.eqn;

  TEST_CHECK(eqn->num_equations == 5);

  struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  TEST_CHECK(euler->conf_range.volume == 24);
  TEST_CHECK(euler->conf_range.ndim == 3);
  TEST_CHECK(euler->surf[0] != 0);
  TEST_CHECK(euler->surf[1] != 0);
  TEST_CHECK(euler->surf[2] != 0);

  release_eqn(&et);
  gkyl_wv_eqn_release(wv);
}

// The flux boundary conditions of the edges: an edge with one has a boundary face-flux term, its
// kind, and for a copy edge the exterior state on the face of the cell opposite to the edge.
void
test_edge_types()
{
  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, 2, 1);
  struct gkyl_rect_grid grid;
  struct gkyl_range crange;
  mk_grid(&grid, &crange, 2, (double[]){0.0, 0.0}, (double[]){1.0, 1.0}, (int[]){8, 4});
  struct gkyl_wv_eqn *wv = gkyl_wv_euler_new(1.4, false);

  // Lower x, lower y, upper x, upper y.
  enum gkyl_dg_fluid_flux_bc bc[4] = {
    GKYL_DG_FLUID_FLUX_BC_COPY, GKYL_DG_FLUID_FLUX_BC_NONE, GKYL_DG_FLUID_FLUX_BC_ABSORB,
    GKYL_DG_FLUID_FLUX_BC_REFLECT
  };
  enum gkyl_fluid_edge_type edge_type[4] = {
    GKYL_FLUID_EDGE_OPEN, GKYL_FLUID_EDGE_OPEN, GKYL_FLUID_EDGE_ABSORB, GKYL_FLUID_EDGE_REFLECT
  };
  struct euler_eqn_test et = mk_eqn(&cbasis, &grid, &crange, wv, bc);
  struct dg_euler *euler = container_of(et.eqn, struct dg_euler, eqn);
  for (int e = 0; e < 4; ++e) {
    TEST_CHECK((et.eqn->boundary_face_flux_term[e] != 0) == (bc[e] != GKYL_DG_FLUID_FLUX_BC_NONE));
    TEST_CHECK(euler->edge_type[e] == edge_type[e]);
  }
  TEST_CHECK(euler->ext_side[0] == 1);

  release_eqn(&et);
  gkyl_wv_eqn_release(wv);
}

// Isothermal Euler: four conserved variables (rho, momentum x3) and the kernels of every direction.
static void
test_iso_euler(int cdim)
{
  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  struct gkyl_rect_grid grid;
  struct gkyl_range crange;
  mk_grid(
    &grid, &crange, cdim, (double[]){0.0, 0.0, 0.0}, (double[]){1.0, 1.0, 1.0}, (int[]){4, 3, 2}
  );

  double vt = 0.7;
  struct gkyl_wv_eqn *wv = gkyl_wv_iso_euler_new(vt, false);
  struct euler_eqn_test et = mk_eqn(&cbasis, &grid, &crange, wv, 0);
  struct gkyl_dg_eqn *eqn = et.eqn;

  TEST_CHECK(eqn->num_equations == 4);
  TEST_CHECK(eqn->num_equations == wv->num_equations);
  TEST_CHECK(eqn->vol_term != 0);
  TEST_CHECK(eqn->surf_term != 0);
  TEST_CHECK(eqn->on_dev == eqn);

  struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  TEST_CHECK(euler->eqn_type == GKYL_EQN_ISO_EULER);
  for (int d = 0; d < cdim; ++d) {
    TEST_CHECK(euler->surf[d] != 0);
  }
  TEST_CHECK(euler->conf_flux_surf == et.conf_flux_surf);

  release_eqn(&et);
  gkyl_wv_eqn_release(wv);
}

void
test_iso_euler_1x_p1()
{
  test_iso_euler(1);
}

void
test_iso_euler_2x_p1()
{
  test_iso_euler(2);
}

void
test_iso_euler_3x_p1()
{
  test_iso_euler(3);
}

// At polynomial order 1 the Serendipity and tensor bases coincide: the Euler and isothermal Euler
// equation objects take the same kernels for both, in 1x to 3x.
void
test_p1_tensor_kernels()
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
    int cells[3] = {2, 2, 2};
    struct gkyl_rect_grid grid;
    struct gkyl_range crange;
    mk_grid(&grid, &crange, cdim, lower, upper, cells);
    struct gkyl_basis basis[2];
    gkyl_cart_modal_serendip(&basis[0], cdim, 1);
    gkyl_cart_modal_tensor(&basis[1], cdim, 1);
    struct gkyl_wv_eqn *wv[2] = {
      gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
        .gas_gamma = 5.0 / 3.0,
        .rp_type = WV_EULER_RP_ROE,
        .use_gpu = false,
      }),
      gkyl_wv_iso_euler_new(0.7, false)
    };
    for (int e = 0; e < 2; ++e) {
      struct euler_eqn_test et[2];
      for (int b = 0; b < 2; ++b) {
        et[b] = mk_eqn(&basis[b], &grid, &crange, wv[e], 0);
      }
      struct dg_euler *ser = container_of(et[0].eqn, struct dg_euler, eqn);
      struct dg_euler *ten = container_of(et[1].eqn, struct dg_euler, eqn);
      TEST_CHECK(ser->eqn.vol_term && ser->eqn.vol_term == ten->eqn.vol_term);
      TEST_CHECK(ser->eqn.surf_term && ser->eqn.surf_term == ten->eqn.surf_term);
      TEST_CHECK(ser->vol && ser->vol == ten->vol);
      for (int d = 0; d < cdim; ++d) {
        TEST_CHECK(ser->surf[d] && ser->surf[d] == ten->surf[d]);
      }
      for (int b = 0; b < 2; ++b) {
        release_eqn(&et[b]);
      }
      gkyl_wv_eqn_release(wv[e]);
    }
  }
}

TEST_LIST = {
  {"p1_tensor_kernels", test_p1_tensor_kernels},
  {"edge_types", test_edge_types},
  {"euler_1x_p1", test_euler_1x_p1},
  {"euler_2x_p1", test_euler_2x_p1},
  {"euler_3x_p1", test_euler_3x_p1},
  {"iso_euler_1x_p1", test_iso_euler_1x_p1},
  {"iso_euler_2x_p1", test_iso_euler_2x_p1},
  {"iso_euler_3x_p1", test_iso_euler_3x_p1},
  {NULL, NULL}
};
