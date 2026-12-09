#include <acutest.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_reduce.h>
#include <gkyl_basis.h>
#include <gkyl_dg_maxwell.h>
#include <gkyl_dg_vlasov_calc_hamil.h>
#include <gkyl_dg_vlasov.h>
#include <gkyl_dg_vlasov_priv.h>
#include <gkyl_dg_vlasov_colless_1x2v_p2_priv.h>
#include <gkyl_dg_vlasov_colless_1x3v_p2_priv.h>
#include <gkyl_dg_vlasov_colless_2x2v_p2_priv.h>
#include <gkyl_dg_vlasov_colless_2x3v_p2_priv.h>
#include <gkyl_dg_vlasov_colless_3x3v_p1_priv.h>
#include <gkyl_dg_vlasov_vel_flux_surf.h>
#include <gkyl_vlasov_velocity_map.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_hyper_dg_priv.h>
#include <gkyl_mom_calc.h>
#include <gkyl_mom_vlasov.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_rect_decomp.h>

static struct gkyl_array *
mkarr1(bool use_gpu, long nc, long size)
{
  struct gkyl_array *a;
  if (use_gpu) {
    a = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size);
  } else {
    a = gkyl_array_new(GKYL_DOUBLE, nc, size);
  }
  return a;
}

void
test_dg_vlasov_ho()
{
  int cdim = 1, vdim = 1, pdim = 2;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 1);
  gkyl_cart_modal_serendip(&vbasis, 1, 1);
  gkyl_cart_modal_serendip(&pbasis, 2, 1);

  int cells[] = {100, 12};
  int ghost[] = {1, 0};
  double lower[] = {0., -1.};
  double upper[] = {1., 1.};

  int velcells[] = {12};
  int velghost[] = {0};
  double vellower[] = {-1.};
  double velupper[] = {1.};

  struct gkyl_rect_grid confGrid;
  struct gkyl_range confRange, confRange_ext;
  gkyl_rect_grid_init(&confGrid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&confGrid, ghost, &confRange_ext, &confRange);

  struct gkyl_rect_grid velGrid;
  struct gkyl_range velRange, velRange_ext;
  gkyl_rect_grid_init(&velGrid, vdim, vellower, velupper, velcells);
  gkyl_create_grid_ranges(&velGrid, velghost, &velRange_ext, &velRange);

  struct gkyl_rect_grid phaseGrid;
  struct gkyl_range phaseRange, phaseRange_ext;
  gkyl_rect_grid_init(&phaseGrid, pdim, lower, upper, cells);
  gkyl_create_grid_ranges(&phaseGrid, ghost, &phaseRange_ext, &phaseRange);

  // initialize eqn
  enum gkyl_field_id field_id = GKYL_FIELD_E_B;
  enum gkyl_model_id model_id = GKYL_MODEL_DEFAULT;

  // build hamil and gamma_inv
  struct gkyl_array *hamil = mkarr1(false, vbasis.num_basis, velRange.volume);
  struct gkyl_array *gamma_inv = mkarr1(false, vbasis.num_basis, velRange.volume);
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vel_map =
    gkyl_vlasov_velocity_map_new(&velGrid, &velRange, &vbasis, inp_vmap, false, false);
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_map =
    gkyl_vlasov_position_map_new(&confGrid, &confRange, &confRange_ext, &cbasis, inp_pmap, false);

  gkyl_dg_vlasov_calc_hamil(
    &velGrid, &vbasis, &velRange, GKYL_MODEL_DEFAULT, vel_map, hamil, gamma_inv, false
  );

  // Sturcture pointers for input objects (but not used)
  int num_pt_indices[3] = {1, 6, 18};
  struct gkyl_array *poisson_tensor_conf =
    mkarr1(false, cbasis.num_basis * num_pt_indices[vdim - 1], confRange.volume);
  struct gkyl_array *pot_tot = mkarr1(false, cbasis.num_basis * 4, confRange_ext.volume);
  struct gkyl_array *vel_flux_surf = mkarr1(false, pbasis.num_basis * vdim, phaseRange_ext.volume);
  struct gkyl_array *f_no_J = mkarr1(false, pbasis.num_basis, phaseRange_ext.volume);
  ;
  struct gkyl_array *rad = mkarr1(false, vdim * vbasis.num_basis, velRange.volume);
  struct gkyl_array *qmem = mkarr1(false, 8 * cbasis.num_basis, confRange_ext.volume);

  struct gkyl_dg_vlasov_inp inp_eqn = {
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .conf_range = &confRange,
    .hamil_range = &velRange,
    .phase_range = &phaseRange,
    .vel_map = vel_map,
    .pos_map = pos_map,
    .skip_cell_thresh = 0.0,
    .model_id = model_id,
    .hamil_id = gkyl_hamil_id_from_model_id(model_id),
    .has_E = true,
    .has_phi = false,
    .has_B = true,
    .has_rad = false,
    .poisson_tensor_conf = poisson_tensor_conf,
    .hamil = hamil,
    .qmem = qmem,
    .pot_tot = pot_tot,
    .vel_flux_surf = vel_flux_surf,
    .f_no_J = f_no_J,
    .rad = rad,
    .use_lo = false,
    .use_gpu = false,
  };
  struct gkyl_dg_eqn *eqn = gkyl_dg_vlasov_inew(&inp_eqn);

  TEST_CHECK(eqn->num_equations == 1);

  // this is not possible from user code and should NOT be done. This
  // is for testing only
  struct dg_vlasov *vlasov = container_of(eqn, struct dg_vlasov, eqn);

  TEST_CHECK(vlasov->cdim == 1);
  TEST_CHECK(vlasov->pdim == 2);
  TEST_CHECK(vlasov->conf_range.volume == 100);

  gkyl_dg_eqn_release(eqn);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_vlasov_position_map_release(pos_map);
  gkyl_array_release(qmem);
  gkyl_array_release(hamil);
  gkyl_array_release(gamma_inv);
  gkyl_array_release(poisson_tensor_conf);
  gkyl_array_release(pot_tot);
  gkyl_array_release(vel_flux_surf);
  gkyl_array_release(f_no_J);
  gkyl_array_release(rad);
}

#ifdef GKYL_HAVE_CUDA

void
test_dg_vlasov_dev()
{
  int cdim = 1, vdim = 1, pdim = 2;
  struct gkyl_basis cbasis, vbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 1, 1);
  gkyl_cart_modal_serendip(&vbasis, 1, 1);
  gkyl_cart_modal_serendip(&pbasis, 2, 1);

  int cells[] = {100, 12};
  int ghost[] = {1, 0};
  double lower[] = {0., -1.};
  double upper[] = {1., 1.};

  int velcells[] = {12};
  int velghost[] = {0};
  double vellower[] = {-1.};
  double velupper[] = {1.};

  struct gkyl_rect_grid confGrid;
  struct gkyl_range confRange, confRange_ext;
  gkyl_rect_grid_init(&confGrid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&confGrid, ghost, &confRange_ext, &confRange);

  struct gkyl_rect_grid velGrid;
  struct gkyl_range velRange, velRange_ext;
  gkyl_rect_grid_init(&velGrid, vdim, vellower, velupper, velcells);
  gkyl_create_grid_ranges(&velGrid, velghost, &velRange_ext, &velRange);

  struct gkyl_rect_grid phaseGrid;
  struct gkyl_range phaseRange, phaseRange_ext;
  gkyl_rect_grid_init(&phaseGrid, pdim, lower, upper, cells);
  gkyl_create_grid_ranges(&phaseGrid, ghost, &phaseRange_ext, &phaseRange);

  // initialize eqn
  enum gkyl_field_id field_id = GKYL_FIELD_E_B;
  enum gkyl_model_id model_id = GKYL_MODEL_DEFAULT;

  // build hamil and gamma_inv
  struct gkyl_array *hamil = mkarr1(true, vbasis.num_basis, velRange.volume);
  struct gkyl_array *gamma_inv = mkarr1(true, vbasis.num_basis, velRange.volume);
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vel_map =
    gkyl_vlasov_velocity_map_new(&velGrid, &velRange, &vbasis, inp_vmap, false, true);
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_map =
    gkyl_vlasov_position_map_new(&confGrid, &confRange, &confRange_ext, &cbasis, inp_pmap, true);

  gkyl_dg_vlasov_calc_hamil(
    &velGrid, &vbasis, &velRange, GKYL_MODEL_DEFAULT, vel_map, hamil, gamma_inv, true
  );

  // Sturcture pointers for input objects (but not used)
  int num_pt_indices[3] = {1, 6, 18};
  struct gkyl_array *poisson_tensor_conf =
    mkarr1(true, cbasis.num_basis * num_pt_indices[vdim - 1], confRange.volume);
  struct gkyl_array *pot_tot = mkarr1(true, cbasis.num_basis * 4, confRange_ext.volume);
  struct gkyl_array *vel_flux_surf = mkarr1(true, pbasis.num_basis * vdim, phaseRange_ext.volume);
  struct gkyl_array *f_no_J = mkarr1(true, pbasis.num_basis, phaseRange_ext.volume);
  ;
  struct gkyl_array *rad = mkarr1(true, vdim * vbasis.num_basis, velRange.volume);
  struct gkyl_array *qmem = mkarr1(true, 8 * cbasis.num_basis, confRange_ext.volume);

  struct gkyl_dg_vlasov_inp inp_eqn = {
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .conf_range = &confRange,
    .hamil_range = &velRange,
    .phase_range = &phaseRange,
    .vel_map = vel_map,
    .pos_map = pos_map,
    .skip_cell_thresh = 0.0,
    .model_id = model_id,
    .hamil_id = gkyl_hamil_id_from_model_id(model_id),
    .has_E = true,
    .has_phi = false,
    .has_B = true,
    .has_rad = false,
    .poisson_tensor_conf = poisson_tensor_conf,
    .hamil = hamil,
    .qmem = qmem,
    .pot_tot = pot_tot,
    .vel_flux_surf = vel_flux_surf,
    .f_no_J = f_no_J,
    .rad = rad,
    .use_lo = false,
    .use_gpu = true,
  };
  struct gkyl_dg_eqn *eqn = gkyl_dg_vlasov_inew(&inp_eqn);

  TEST_CHECK(eqn->num_equations == 1);

  // this is not possible from user code and should NOT be done. This
  // is for testing only
  struct dg_vlasov *vlasov = container_of(eqn, struct dg_vlasov, eqn);

  TEST_CHECK(vlasov->cdim == 1);
  TEST_CHECK(vlasov->pdim == 2);
  TEST_CHECK(vlasov->conf_range.volume == 100);

  gkyl_dg_eqn_release(eqn);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_vlasov_position_map_release(pos_map);
  gkyl_array_release(qmem);
  gkyl_array_release(hamil);
  gkyl_array_release(gamma_inv);
  gkyl_array_release(poisson_tensor_conf);
  gkyl_array_release(pot_tot);
  gkyl_array_release(vel_flux_surf);
  gkyl_array_release(f_no_J);
  gkyl_array_release(rad);
}

extern bool gkyl_dg_vlasov_vel_flux_surf_is_fast_cu(const struct gkyl_dg_vlasov_vel_flux_surf *up);

static bool
vlasov_is_finite(double x)
{
  uint64_t b;
  memcpy(&b, &x, sizeof(b));
  return ((b >> 52) & 0x7ffULL) != 0x7ffULL;
}

static double
vlasov_u64_to_d(uint64_t u)
{
  double x;
  memcpy(&x, &u, sizeof(x));
  return x;
}

static uint64_t
vlasov_ftz_daz_disable(void)
{
  uint64_t saved = 0;
#if defined(__x86_64__) || defined(_M_X64)
  unsigned mx = _mm_getcsr();
  saved = (uint64_t)mx;
  _mm_setcsr(mx & ~0x8040u);
#endif
  return saved;
}

static void
vlasov_ftz_daz_restore(uint64_t saved)
{
#if defined(__x86_64__) || defined(_M_X64)
  _mm_setcsr((unsigned)saved);
#else
  (void)saved;
#endif
}

// Dynamic-scaled relative L2 norm over rng (returns DBL_MAX on any nonfinite entry).
static double
vlasov_scaled_rel_l2(
  const struct gkyl_array *ref, const struct gkyl_array *tst, const struct gkyl_range *rng,
  bool *all_finite
)
{
  double sd = 0.0, sumd = 1.0, sr = 0.0, sumr = 1.0;
  *all_finite = true;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, rng);
  while (gkyl_range_iter_next(&it)) {
    long loc = gkyl_range_idx(rng, it.idx);
    const double *pr = gkyl_array_cfetch(ref, loc), *pt = gkyl_array_cfetch(tst, loc);
    for (size_t k = 0; k < ref->ncomp; ++k) {
      if (!vlasov_is_finite(pr[k]) || !vlasov_is_finite(pt[k])) {
        *all_finite = false;
        return DBL_MAX;
      }
      double diff = fabs(pt[k] - pr[k]), rv = fabs(pr[k]);
      if (!vlasov_is_finite(diff)) {
        *all_finite = false;
        return DBL_MAX;
      }
      if (diff > sd) {
        sumd = 1.0 + sumd * (sd / diff) * (sd / diff);
        sd = diff;
      } else if (diff > 0.0) {
        sumd += (diff / sd) * (diff / sd);
      }
      if (rv > sr) {
        sumr = 1.0 + sumr * (sr / rv) * (sr / rv);
        sr = rv;
      } else if (rv > 0.0) {
        sumr += (rv / sr) * (rv / sr);
      }
    }
  }
  double nd = sd * sqrt(sumd), nr = sr * sqrt(sumr);
  return nr > 0.0 ? nd / nr : nd;
}

static bool
vlasov_all_finite(const struct gkyl_array *arr, const struct gkyl_range *rng)
{
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, rng);
  while (gkyl_range_iter_next(&it)) {
    const double *p = gkyl_array_cfetch(arr, gkyl_range_idx(rng, it.idx));
    for (size_t k = 0; k < arr->ncomp; ++k) {
      if (!vlasov_is_finite(p[k])) {
        return false;
      }
    }
  }
  return true;
}

struct vlasov_fast_ctx {
  int cdim, vdim, pdim, poly;
  struct gkyl_rect_grid cgrid, vgrid, pgrid;
  struct gkyl_range cr, cr_e, vr, vr_e, pr, pr_e;
  struct gkyl_basis cb, vb, pb;
  struct gkyl_vlasov_velocity_map *vm_h, *vm_d;
  struct gkyl_vlasov_position_map *pm_h, *pm_d;
  struct gkyl_array *pt_h, *pt_d, *ham_h, *ham_d, *ginv_h, *qmem_h, *qmem_d, *fin_h, *fin_d;
  int zf[2 * GKYL_MAX_DIM];
};

static void
vlasov_fast_ctx_init(
  struct vlasov_fast_ctx *c, int cdim, int vdim, int poly, const int *cells, const double *dx_opt
)
{
  memset(c, 0, sizeof(*c));
  c->cdim = cdim;
  c->vdim = vdim;
  c->pdim = cdim + vdim;
  c->poly = poly;
  double lo[6], hi[6];
  int pgh[6] = {0}, cgh[3] = {1, 1, 1}, vgh[3] = {0};
  for (int d = 0; d < c->pdim; ++d) {
    if (dx_opt) {
      lo[d] = d < cdim ? 0.0 : -0.5 * cells[d] * dx_opt[d];
      hi[d] = lo[d] + cells[d] * dx_opt[d];
    } else {
      lo[d] = d < cdim ? 0.0 : -2.0;
      hi[d] = d < cdim ? 1.5 : 2.0;
    }
    pgh[d] = d < cdim ? 1 : 0;
  }
  gkyl_rect_grid_init(&c->cgrid, cdim, lo, hi, cells);
  gkyl_rect_grid_init(&c->vgrid, vdim, lo + cdim, hi + cdim, cells + cdim);
  gkyl_rect_grid_init(&c->pgrid, c->pdim, lo, hi, cells);
  gkyl_create_grid_ranges(&c->cgrid, cgh, &c->cr_e, &c->cr);
  gkyl_create_grid_ranges(&c->vgrid, vgh, &c->vr_e, &c->vr);
  gkyl_create_grid_ranges(&c->pgrid, pgh, &c->pr_e, &c->pr);
  gkyl_cart_modal_serendip(&c->cb, cdim, poly);
  gkyl_cart_modal_serendip(&c->vb, vdim, poly);
  gkyl_cart_modal_serendip(&c->pb, c->pdim, poly);
  for (int d = cdim; d < c->pdim; ++d) {
    c->zf[d] = 1;
    c->zf[d + c->pdim] = 1;
  }

  struct gkyl_vlasov_velocity_map_inp vinp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map_inp pinp[GKYL_MAX_CDIM] = {0};
  c->vm_h = gkyl_vlasov_velocity_map_new(&c->vgrid, &c->vr, &c->vb, vinp, false, false);
  c->vm_d = gkyl_vlasov_velocity_map_new(&c->vgrid, &c->vr, &c->vb, vinp, false, true);
  c->pm_h = gkyl_vlasov_position_map_new(&c->cgrid, &c->cr, &c->cr_e, &c->cb, pinp, false);
  c->pm_d = gkyl_vlasov_position_map_new(&c->cgrid, &c->cr, &c->cr_e, &c->cb, pinp, true);

  static const int npt[3] = {1, 6, 18};
  c->pt_h = mkarr1(false, c->cb.num_basis * npt[vdim - 1], c->cr_e.volume);
  c->pt_d = mkarr1(true, c->cb.num_basis * npt[vdim - 1], c->cr_e.volume);
  gkyl_array_clear(c->pt_h, 0.0);
  gkyl_array_clear(c->pt_d, 0.0);
  c->ham_h = mkarr1(false, c->vb.num_basis, c->vr.volume);
  c->ginv_h = mkarr1(false, c->vb.num_basis, c->vr.volume);
  gkyl_dg_vlasov_calc_hamil(
    &c->vgrid, &c->vb, &c->vr, GKYL_MODEL_DEFAULT, c->vm_h, c->ham_h, c->ginv_h, false
  );
  c->ham_d = gkyl_array_copy(mkarr1(true, c->vb.num_basis, c->vr.volume), c->ham_h);
  c->qmem_h = mkarr1(false, 8 * c->cb.num_basis, c->cr_e.volume);
  c->qmem_d = mkarr1(true, 8 * c->cb.num_basis, c->cr_e.volume);
  c->fin_h = mkarr1(false, c->pb.num_basis, c->pr_e.volume);
  c->fin_d = mkarr1(true, c->pb.num_basis, c->pr_e.volume);
  for (size_t i = 0; i < c->qmem_h->size * c->qmem_h->ncomp; ++i) {
    ((double *)c->qmem_h->data)[i] =
      0.35 * sin(0.17 * (double)(i + 1)) + 0.15 * cos(0.09 * (double)i);
  }
  for (size_t i = 0; i < c->fin_h->size * c->fin_h->ncomp; ++i) {
    ((double *)c->fin_h->data)[i] = 0.5 + 0.25 * cos(0.13 * (double)(i + 1));
  }
  gkyl_array_copy(c->qmem_d, c->qmem_h);
  gkyl_array_copy(c->fin_d, c->fin_h);
}

static void
vlasov_fast_ctx_release(struct vlasov_fast_ctx *c)
{
  gkyl_array_release(c->fin_d);
  gkyl_array_release(c->fin_h);
  gkyl_array_release(c->qmem_d);
  gkyl_array_release(c->qmem_h);
  gkyl_array_release(c->ginv_h);
  gkyl_array_release(c->ham_d);
  gkyl_array_release(c->ham_h);
  gkyl_array_release(c->pt_d);
  gkyl_array_release(c->pt_h);
  gkyl_vlasov_position_map_release(c->pm_d);
  gkyl_vlasov_position_map_release(c->pm_h);
  gkyl_vlasov_velocity_map_release(c->vm_d);
  gkyl_vlasov_velocity_map_release(c->vm_h);
}

// Run CPU reference collisionless advance (vel_flux_surf + hyper_dg) with zero-initialized outputs.
static void
vlasov_run_cpu_ref(
  struct vlasov_fast_ctx *c, bool has_E, bool has_B, struct gkyl_array *rhs_h,
  struct gkyl_array *cfl_h, struct gkyl_array *m1i_h
)
{
  gkyl_array_clear(rhs_h, 0.0);
  gkyl_array_clear(cfl_h, 0.0);
  struct gkyl_dg_vlasov_vel_flux_surf_inp vinp = {
    .phase_grid = &c->pgrid,
    .conf_basis = &c->cb,
    .phase_basis = &c->pb,
    .hamil_range = &c->vr,
    .vel_map = c->vm_h,
    .pos_map = c->pm_h,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .has_E = has_E,
    .has_B = has_B,
    .use_gpu = false,
  };
  struct gkyl_dg_vlasov_vel_flux_surf *vfs = gkyl_dg_vlasov_vel_flux_surf_inew(&vinp);
  int nsurf = gkyl_dg_vlasov_vel_flux_surf_num_surf_basis(vfs);
  struct gkyl_array *flux = mkarr1(false, c->vdim * nsurf, c->pr_e.volume);
  gkyl_array_clear(flux, 0.0);
  gkyl_dg_vlasov_vel_flux_surf_advance(
    vfs, &c->cr, &c->pr, c->pt_h, c->ham_h, c->qmem_h, 0, 0, c->fin_h, cfl_h, flux
  );

  struct gkyl_dg_vlasov_inp einp = {
    .conf_basis = &c->cb,
    .phase_basis = &c->pb,
    .conf_range = &c->cr,
    .hamil_range = &c->vr,
    .phase_range = &c->pr,
    .vel_map = c->vm_h,
    .pos_map = c->pm_h,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .has_E = has_E,
    .has_B = has_B,
    .poisson_tensor_conf = c->pt_h,
    .hamil = c->ham_h,
    .qmem = c->qmem_h,
    .vel_flux_surf = flux,
    .f_no_J = 0,
    .use_gpu = false,
  };
  struct gkyl_dg_eqn *eqn = gkyl_dg_vlasov_inew(&einp);
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2, 3, 4, 5};
  gkyl_hyper_dg *hdg = gkyl_hyper_dg_new(&c->pgrid, &c->pb, eqn, c->pdim, up_dirs, c->zf, 1, false);
  gkyl_hyper_dg_advance(hdg, &c->pr, c->fin_h, cfl_h, rhs_h);

  if (m1i_h) {
    gkyl_array_clear(m1i_h, 0.0);
    struct gkyl_mom_vlasov_inp minp = {
      .conf_basis = &c->cb,
      .phase_basis = &c->pb,
      .vel_range = &c->vr,
      .vel_map = c->vm_h,
      .hamil_range = &c->vr,
      .hamil = c->ham_h,
      .model_id = GKYL_MODEL_DEFAULT,
      .hamil_id = GKYL_HAMIL_VEL_SPARSE,
      .mom_type = GKYL_F_MOMENT_M1_FROM_H,
      .use_gpu = false,
    };
    struct gkyl_mom_type *mt = gkyl_mom_vlasov_inew(&minp);
    gkyl_mom_calc *mc = gkyl_mom_calc_new(&c->pgrid, mt, false);
    gkyl_mom_calc_advance(mc, &c->pr, &c->cr, c->fin_h, m1i_h);
    gkyl_mom_calc_release(mc);
    gkyl_mom_type_release(mt);
  }
  gkyl_hyper_dg_release(hdg);
  gkyl_dg_eqn_release(eqn);
  gkyl_array_release(flux);
  gkyl_dg_vlasov_vel_flux_surf_release(vfs);
}

#define COLLESS_P2_INP(TYPE, VAR, CTX, HAS_B)      \
  TYPE VAR = {0};                                  \
  VAR.phase_grid = &(CTX).pgrid;                   \
  VAR.conf_range = &(CTX).cr;                      \
  VAR.vel_range = &(CTX).vr;                       \
  VAR.hamil_range = &(CTX).vr;                     \
  VAR.phase_range = &(CTX).pr;                     \
  VAR.hamil = (CTX).ham_d;                         \
  VAR.qmem = (CTX).qmem_d;                         \
  VAR.jacob_pos = (CTX).pm_d->jacob_pos;           \
  VAR.jacob_vel = (CTX).vm_d->jacob_vel;           \
  VAR.jacob_vel_surf = (CTX).vm_d->jacob_vel_surf; \
  VAR.has_E = true;                                \
  VAR.has_B = (HAS_B);                             \
  VAR.overwrite_rhs = true;                        \
  VAR.overwrite_cflrate = true;                    \
  memcpy(VAR.zero_flux_flags, (CTX).zf, sizeof((CTX).zf))

static void
check_colless_fused_case(int cdim, int vdim, int poly, const int *cells, bool has_B)
{
  struct vlasov_fast_ctx c;
  vlasov_fast_ctx_init(&c, cdim, vdim, poly, cells, 0);
  struct gkyl_array *rhs_h = mkarr1(false, c.pb.num_basis, c.pr_e.volume);
  struct gkyl_array *cfl_h = mkarr1(false, 1, c.pr_e.volume);
  struct gkyl_array *m1i_h = (poly == 2) ? mkarr1(false, vdim * c.cb.num_basis, c.cr_e.volume) : 0;
  vlasov_run_cpu_ref(&c, true, has_B, rhs_h, cfl_h, m1i_h);

  struct gkyl_array *rhs_d = mkarr1(true, c.pb.num_basis, c.pr_e.volume);
  struct gkyl_array *cfl_d = mkarr1(true, 1, c.pr_e.volume);
  struct gkyl_array *m1i_d = (poly == 2) ? mkarr1(true, vdim * c.cb.num_basis, c.cr_e.volume) : 0;
  gkyl_array_clear(rhs_d, 0.0);
  gkyl_array_clear(cfl_d, 0.0);

  if (cdim == 1 && vdim == 2 && poly == 2) {
    TEST_CHECK(gkyl_dg_vlasov_colless_1x2v_p2_supported(
      &c.cb, &c.pb, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, c.pm_d, c.vm_d, true,
      has_B, false, false, false, c.zf, true
    ));
    COLLESS_P2_INP(struct gkyl_dg_vlasov_colless_1x2v_p2_inp, inp, c, has_B);
    gkyl_dg_vlasov_colless_1x2v_p2_fused_advance_cu(&inp, c.fin_d, cfl_d, rhs_d, m1i_d);
  } else if (cdim == 2 && vdim == 2 && poly == 2) {
    TEST_CHECK(gkyl_dg_vlasov_colless_2x2v_p2_supported(
      &c.cb, &c.pb, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, c.pm_d, c.vm_d, true,
      has_B, false, false, false, c.zf, true
    ));
    COLLESS_P2_INP(struct gkyl_dg_vlasov_colless_2x2v_p2_inp, inp, c, has_B);
    gkyl_dg_vlasov_colless_2x2v_p2_fused_advance_cu(&inp, c.fin_d, cfl_d, rhs_d, m1i_d);
  } else if (cdim == 1 && vdim == 3 && poly == 2) {
    TEST_CHECK(gkyl_dg_vlasov_colless_1x3v_p2_supported(
      &c.cb, &c.pb, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, c.pm_d, c.vm_d, true,
      has_B, false, false, false, c.zf, true
    ));
    COLLESS_P2_INP(struct gkyl_dg_vlasov_colless_1x3v_p2_inp, inp, c, has_B);
    gkyl_dg_vlasov_colless_1x3v_p2_fused_advance_cu(&inp, c.fin_d, cfl_d, rhs_d, m1i_d);
  } else if (cdim == 2 && vdim == 3 && poly == 2) {
    TEST_CHECK(gkyl_dg_vlasov_colless_2x3v_p2_supported(
      &c.cb, &c.pb, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, c.pm_d, c.vm_d, true,
      has_B, false, false, false, c.zf, true
    ));
    COLLESS_P2_INP(struct gkyl_dg_vlasov_colless_2x3v_p2_inp, inp, c, has_B);
    gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(&inp, c.fin_d, cfl_d, rhs_d, m1i_d);
  } else {
    TEST_CHECK(gkyl_dg_vlasov_colless_3x3v_p1_supported(
      &c.cb, &c.pb, GKYL_MODEL_DEFAULT, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_E_B, c.pm_d, c.vm_d, true,
      has_B, false, false, false, c.zf, true
    ));
    struct gkyl_dg_vlasov_colless_3x3v_p1_inp inp = {0};
    inp.phase_grid = &c.pgrid;
    inp.conf_range = &c.cr;
    inp.hamil_range = &c.vr;
    inp.phase_range = &c.pr;
    inp.hamil = c.ham_d;
    inp.qmem = c.qmem_d;
    inp.has_E = true;
    inp.has_B = has_B;
    inp.overwrite_rhs = true;
    inp.overwrite_cflrate = true;
    memcpy(inp.zero_flux_flags, c.zf, sizeof(c.zf));
    gkyl_dg_vlasov_colless_3x3v_p1_advance_cu(&inp, c.fin_d, 0, cfl_d, rhs_d);
  }

  struct gkyl_array *rhs_g = gkyl_array_copy(mkarr1(false, c.pb.num_basis, c.pr_e.volume), rhs_d);
  struct gkyl_array *cfl_g = gkyl_array_copy(mkarr1(false, 1, c.pr_e.volume), cfl_d);
  bool fin_r = false, fin_c = false;
  double er = vlasov_scaled_rel_l2(rhs_h, rhs_g, &c.pr, &fin_r);
  double ec = vlasov_scaled_rel_l2(cfl_h, cfl_g, &c.pr, &fin_c);
  TEST_CHECK(fin_r && er < 1e-12);
  TEST_MSG("%dx%dv p%d has_B=%d rhs rel_l2=%.3e", cdim, vdim, poly, (int)has_B, er);
  TEST_CHECK(fin_c && ec < 1e-12);
  TEST_MSG("%dx%dv p%d has_B=%d cfl rel_l2=%.3e", cdim, vdim, poly, (int)has_B, ec);
  if (m1i_h) {
    struct gkyl_array *m1i_g =
      gkyl_array_copy(mkarr1(false, vdim * c.cb.num_basis, c.cr_e.volume), m1i_d);
    bool fin_m = false;
    TEST_CHECK(vlasov_scaled_rel_l2(m1i_h, m1i_g, &c.cr, &fin_m) < 1e-12 && fin_m);
    gkyl_array_release(m1i_g);
    gkyl_array_release(m1i_d);
    gkyl_array_release(m1i_h);
  }
  struct gkyl_array *rel[] = {cfl_g, rhs_g, cfl_d, rhs_d, cfl_h, rhs_h};
  for (size_t i = 0; i < sizeof(rel) / sizeof(rel[0]); ++i) {
    gkyl_array_release(rel[i]);
  }
  vlasov_fast_ctx_release(&c);
}

void
test_dg_vlasov_colless_fast_dev(void)
{
  const int c12[3] = {3, 4, 3}, c22[4] = {2, 2, 4, 4};
  const int c13[4] = {2, 3, 3, 3}, c23[5] = {2, 2, 3, 3, 3}, c33[6] = {2, 2, 2, 2, 2, 2};
  check_colless_fused_case(1, 2, 2, c12, true);
  check_colless_fused_case(1, 2, 2, c12, false);
  check_colless_fused_case(2, 2, 2, c22, true);
  check_colless_fused_case(2, 2, 2, c22, false);
  check_colless_fused_case(1, 3, 2, c13, true);
  check_colless_fused_case(2, 3, 2, c23, true);
  check_colless_fused_case(3, 3, 1, c33, true);

  // Exercise dg_vlasov_vel_flux_surf_fast + dg_vlasov_hyper_fast (1x3v ser p2 no-force).
  struct vlasov_fast_ctx nf;
  vlasov_fast_ctx_init(&nf, 1, 3, 2, c13, 0);
  struct gkyl_array *rh_h = mkarr1(false, nf.pb.num_basis, nf.pr_e.volume);
  struct gkyl_array *cf_h = mkarr1(false, 1, nf.pr_e.volume);
  vlasov_run_cpu_ref(&nf, false, false, rh_h, cf_h, 0);

  struct gkyl_dg_vlasov_vel_flux_surf_inp vinp = {
    .phase_grid = &nf.pgrid,
    .conf_basis = &nf.cb,
    .phase_basis = &nf.pb,
    .hamil_range = &nf.vr,
    .vel_map = nf.vm_d,
    .pos_map = nf.pm_d,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .has_E = false,
    .has_B = false,
    .use_gpu = true,
  };
  struct gkyl_dg_vlasov_vel_flux_surf *vfs_d = gkyl_dg_vlasov_vel_flux_surf_inew(&vinp);
  TEST_CHECK(gkyl_dg_vlasov_vel_flux_surf_is_fast_cu(vfs_d));
  int nsurf = gkyl_dg_vlasov_vel_flux_surf_num_surf_basis(vfs_d);
  struct gkyl_array *flx_d = mkarr1(true, nf.vdim * nsurf, nf.pr_e.volume);
  struct gkyl_array *rh_d = mkarr1(true, nf.pb.num_basis, nf.pr_e.volume);
  struct gkyl_array *cf_d = mkarr1(true, 1, nf.pr_e.volume);
  gkyl_array_clear(flx_d, 0.0);
  gkyl_array_clear(rh_d, 0.0);
  gkyl_array_clear(cf_d, 0.0);
  gkyl_dg_vlasov_vel_flux_surf_advance(
    vfs_d, &nf.cr, &nf.pr, nf.pt_d, nf.ham_d, 0, 0, 0, nf.fin_d, cf_d, flx_d
  );

  struct gkyl_dg_vlasov_inp einp = {
    .conf_basis = &nf.cb,
    .phase_basis = &nf.pb,
    .conf_range = &nf.cr,
    .hamil_range = &nf.vr,
    .phase_range = &nf.pr,
    .vel_map = nf.vm_d,
    .pos_map = nf.pm_d,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = GKYL_HAMIL_VEL_SPARSE,
    .poisson_tensor_conf = nf.pt_d,
    .hamil = nf.ham_d,
    .vel_flux_surf = flx_d,
    .use_gpu = true,
  };
  struct gkyl_dg_eqn *eqn_d = gkyl_dg_vlasov_inew(&einp);
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2, 3};
  gkyl_hyper_dg *hdg_d = gkyl_hyper_dg_new(&nf.pgrid, &nf.pb, eqn_d, 4, up_dirs, nf.zf, 1, true);
  TEST_CHECK(gkyl_hyper_dg_is_fast_cu(hdg_d));
  gkyl_hyper_dg_advance(hdg_d, &nf.pr, nf.fin_d, cf_d, rh_d);
  struct gkyl_array *rh_g = gkyl_array_copy(mkarr1(false, nf.pb.num_basis, nf.pr_e.volume), rh_d);
  struct gkyl_array *cf_g = gkyl_array_copy(mkarr1(false, 1, nf.pr_e.volume), cf_d);
  bool ok_r = false, ok_c = false;
  TEST_CHECK(vlasov_scaled_rel_l2(rh_h, rh_g, &nf.pr, &ok_r) < 1e-12 && ok_r);
  TEST_CHECK(vlasov_scaled_rel_l2(cf_h, cf_g, &nf.pr, &ok_c) < 1e-12 && ok_c);
  gkyl_hyper_dg_release(hdg_d);
  gkyl_dg_eqn_release(eqn_d);
  gkyl_dg_vlasov_vel_flux_surf_release(vfs_d);
  gkyl_array_release(cf_g);
  gkyl_array_release(rh_g);
  gkyl_array_release(cf_d);
  gkyl_array_release(rh_d);
  gkyl_array_release(flx_d);
  gkyl_array_release(cf_h);
  gkyl_array_release(rh_h);
  vlasov_fast_ctx_release(&nf);

  // Exercise hyper_dg_fast_cu on 1x ser p1 Maxwell.
  struct gkyl_basis mb;
  gkyl_cart_modal_serendip(&mb, 1, 1);
  struct gkyl_rect_grid mg;
  gkyl_rect_grid_init(&mg, 1, (double[]){0.0}, (double[]){1.0}, (int[]){8});
  struct gkyl_range mr, mr_e;
  gkyl_create_grid_ranges(&mg, (int[]){1}, &mr_e, &mr);
  struct gkyl_vlasov_position_map_inp pinp[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pmh =
    gkyl_vlasov_position_map_new(&mg, &mr, &mr_e, &mb, pinp, false);
  struct gkyl_vlasov_position_map *pmd =
    gkyl_vlasov_position_map_new(&mg, &mr, &mr_e, &mb, pinp, true);
  struct gkyl_dg_maxwell_inp minp = {
    .cbasis = &mb,
    .crange = &mr,
    .jacob_pos = pmh->jacob_pos,
    .lightSpeed = 1.5,
    .field_id = GKYL_FIELD_E_B,
    .elcErrorSpeedFactor = 0.5,
    .mgnErrorSpeedFactor = 0.25,
  };
  struct gkyl_dg_eqn *me_h = gkyl_dg_maxwell_inew(&minp);
  minp.jacob_pos = pmd->jacob_pos;
  minp.use_gpu = true;
  struct gkyl_dg_eqn *me_d = gkyl_dg_maxwell_inew(&minp);
  int md[GKYL_MAX_DIM] = {0}, mzf[2 * GKYL_MAX_DIM] = {0};
  gkyl_hyper_dg *ms_h = gkyl_hyper_dg_new(&mg, &mb, me_h, 1, md, mzf, 1, false);
  gkyl_hyper_dg *ms_d = gkyl_hyper_dg_new(&mg, &mb, me_d, 1, md, mzf, 1, true);
  TEST_CHECK(gkyl_hyper_dg_is_fast_cu(ms_d));
  struct gkyl_array *em_h = mkarr1(false, 8 * mb.num_basis, mr_e.volume);
  for (size_t i = 0; i < em_h->size * em_h->ncomp; ++i) {
    ((double *)em_h->data)[i] = 0.4 * sin(0.2 * (double)(i + 1));
  }
  struct gkyl_array *em_d = gkyl_array_copy(mkarr1(true, 8 * mb.num_basis, mr_e.volume), em_h);
  struct gkyl_array *mr_h = mkarr1(false, 8 * mb.num_basis, mr_e.volume),
                    *mc_h = mkarr1(false, 1, mr_e.volume);
  struct gkyl_array *mr_d = mkarr1(true, 8 * mb.num_basis, mr_e.volume),
                    *mc_d = mkarr1(true, 1, mr_e.volume);
  gkyl_array_clear(mr_h, 0.0);
  gkyl_array_clear(mc_h, 0.0);
  gkyl_array_clear(mr_d, 0.0);
  gkyl_array_clear(mc_d, 0.0);
  gkyl_hyper_dg_advance(ms_h, &mr, em_h, mc_h, mr_h);
  gkyl_hyper_dg_advance(ms_d, &mr, em_d, mc_d, mr_d);
  struct gkyl_array *mr_g = gkyl_array_copy(mkarr1(false, 8 * mb.num_basis, mr_e.volume), mr_d);
  struct gkyl_array *mc_g = gkyl_array_copy(mkarr1(false, 1, mr_e.volume), mc_d);
  TEST_CHECK(vlasov_scaled_rel_l2(mr_h, mr_g, &mr, &ok_r) < 1e-12 && ok_r);
  TEST_CHECK(vlasov_scaled_rel_l2(mc_h, mc_g, &mr, &ok_c) < 1e-12 && ok_c);
  gkyl_hyper_dg_release(ms_d);
  gkyl_hyper_dg_release(ms_h);
  gkyl_dg_eqn_release(me_d);
  gkyl_dg_eqn_release(me_h);
  gkyl_vlasov_position_map_release(pmd);
  gkyl_vlasov_position_map_release(pmh);
  struct gkyl_array *ma[] = {em_h, em_d, mr_h, mc_h, mr_d, mc_d, mr_g, mc_g};
  for (size_t i = 0; i < sizeof(ma) / sizeof(ma[0]); ++i) {
    gkyl_array_release(ma[i]);
  }
}

static void
run_colless_witness(
  const char *tag, int cdim, const int *cells, const double *dx, const double *q_cell,
  const double hl[3], const double hq[3], const double *f_cell, bool check_cpu_rhs,
  bool check_cpu_cfl, bool check_split_gpu
)
{
  struct vlasov_fast_ctx c;
  vlasov_fast_ctx_init(&c, cdim, 3, 2, cells, dx);
  for (int d = 0; d < c.pdim; ++d) {
    c.zf[d] = 1;
    c.zf[d + c.pdim] = 1;
  }
  gkyl_array_clear(c.ham_h, 0.0);
  for (long i = 0; i < c.vr.volume; ++i) {
    double *hp = gkyl_array_fetch(c.ham_h, i);
    for (int d = 0; d < 3; ++d) {
      hp[1 + d] = hl[d];
      hp[7 + d] = hq[d];
    }
  }
  gkyl_array_copy(c.ham_d, c.ham_h);
  gkyl_array_clear(c.qmem_h, 0.0);
  int qnc = 6 * c.cb.num_basis;
  for (long i = 0; i < c.cr_e.volume; ++i) {
    memcpy(gkyl_array_fetch(c.qmem_h, i), q_cell, (size_t)qnc * sizeof(double));
  }
  gkyl_array_copy(c.qmem_d, c.qmem_h);
  if (f_cell) {
    for (long i = 0; i < c.pr_e.volume; ++i) {
      memcpy(gkyl_array_fetch(c.fin_h, i), f_cell, (size_t)c.pb.num_basis * sizeof(double));
    }
  } else {
    for (size_t i = 0; i < c.fin_h->size * c.fin_h->ncomp; ++i) {
      ((double *)c.fin_h->data)[i] *= 1.0e-4;
    }
  }
  gkyl_array_copy(c.fin_d, c.fin_h);

  bool has_B = false;
  for (int i = 3 * c.cb.num_basis; i < qnc; ++i) {
    if (q_cell[i] != 0.0) {
      has_B = true;
    }
  }

  struct gkyl_array *rhs_f_d = mkarr1(true, c.pb.num_basis, c.pr_e.volume);
  struct gkyl_array *cfl_f_d = mkarr1(true, 1, c.pr_e.volume);
  gkyl_array_clear(rhs_f_d, 0.0);
  gkyl_array_clear(cfl_f_d, 0.0);

  if (cdim == 2) {
    COLLESS_P2_INP(struct gkyl_dg_vlasov_colless_2x3v_p2_inp, inp, c, has_B);
    gkyl_dg_vlasov_colless_2x3v_p2_fused_advance_cu(&inp, c.fin_d, cfl_f_d, rhs_f_d, 0);
  } else {
    COLLESS_P2_INP(struct gkyl_dg_vlasov_colless_1x3v_p2_inp, inp, c, has_B);
    gkyl_dg_vlasov_colless_1x3v_p2_fused_advance_cu(&inp, c.fin_d, cfl_f_d, rhs_f_d, 0);
  }
  struct gkyl_array *rhs_f = gkyl_array_copy(mkarr1(false, c.pb.num_basis, c.pr_e.volume), rhs_f_d);
  struct gkyl_array *cfl_f = gkyl_array_copy(mkarr1(false, 1, c.pr_e.volume), cfl_f_d);
  TEST_CHECK(vlasov_all_finite(rhs_f, &c.pr) && vlasov_all_finite(cfl_f, &c.pr));
  TEST_MSG("%s: nonfinite fused output", tag);

  if (check_cpu_rhs || check_cpu_cfl) {
    struct gkyl_array *rhs_h = mkarr1(false, c.pb.num_basis, c.pr_e.volume);
    struct gkyl_array *cfl_h = mkarr1(false, 1, c.pr_e.volume);
    vlasov_run_cpu_ref(&c, true, has_B, rhs_h, cfl_h, 0);
    bool ok = false;
    if (check_cpu_rhs) {
      double er = vlasov_scaled_rel_l2(rhs_h, rhs_f, &c.pr, &ok);
      TEST_CHECK(ok && er < 1e-12);
      TEST_MSG("%s: fused vs CPU rhs rel_l2=%.3e", tag, er);
    }
    if (check_cpu_cfl) {
      double ec = vlasov_scaled_rel_l2(cfl_h, cfl_f, &c.pr, &ok);
      TEST_CHECK(ok && ec < 1e-12);
      TEST_MSG("%s: fused vs CPU cfl rel_l2=%.3e", tag, ec);
    }
    gkyl_array_release(cfl_h);
    gkyl_array_release(rhs_h);
  }
  if (check_split_gpu) {
    struct gkyl_array *flx_d = mkarr1(true, 3 * (cdim == 2 ? 48 : 20), c.pr_e.volume);
    struct gkyl_array *rhs_s_d = mkarr1(true, c.pb.num_basis, c.pr_e.volume);
    struct gkyl_array *cfl_s_d = mkarr1(true, 1, c.pr_e.volume);
    gkyl_array_clear(flx_d, 0.0);
    gkyl_array_clear(rhs_s_d, 0.0);
    gkyl_array_clear(cfl_s_d, 0.0);
    if (cdim == 2) {
      COLLESS_P2_INP(struct gkyl_dg_vlasov_colless_2x3v_p2_inp, inp, c, has_B);
      gkyl_dg_vlasov_colless_2x3v_p2_vel_flux_surf_cu(&inp, c.fin_d, cfl_s_d, flx_d);
      gkyl_dg_vlasov_colless_2x3v_p2_hyper_dg_cu(&inp, c.fin_d, flx_d, cfl_s_d, rhs_s_d);
    } else {
      COLLESS_P2_INP(struct gkyl_dg_vlasov_colless_1x3v_p2_inp, inp, c, has_B);
      gkyl_dg_vlasov_colless_1x3v_p2_vel_flux_surf_cu(&inp, c.fin_d, cfl_s_d, flx_d);
      gkyl_dg_vlasov_colless_1x3v_p2_hyper_dg_cu(&inp, c.fin_d, flx_d, cfl_s_d, rhs_s_d);
    }
    struct gkyl_array *rhs_s =
      gkyl_array_copy(mkarr1(false, c.pb.num_basis, c.pr_e.volume), rhs_s_d);
    struct gkyl_array *cfl_s = gkyl_array_copy(mkarr1(false, 1, c.pr_e.volume), cfl_s_d);
    bool ok_r = false, ok_c = false;
    TEST_CHECK(vlasov_scaled_rel_l2(rhs_s, rhs_f, &c.pr, &ok_r) < 1e-12 && ok_r);
    TEST_CHECK(vlasov_scaled_rel_l2(cfl_s, cfl_f, &c.pr, &ok_c) < 1e-12 && ok_c);
    struct gkyl_array *sr[] = {cfl_s, rhs_s, cfl_s_d, rhs_s_d, flx_d};
    for (size_t i = 0; i < 5; ++i) {
      gkyl_array_release(sr[i]);
    }
  }
  struct gkyl_array *fr[] = {cfl_f, rhs_f, cfl_f_d, rhs_f_d};
  for (size_t i = 0; i < 4; ++i) {
    gkyl_array_release(fr[i]);
  }
  vlasov_fast_ctx_release(&c);
}

void
test_dg_vlasov_colless_witnesses_dev(void)
{
  const uint64_t fp_saved = vlasov_ftz_daz_disable();
  const int c2[5] = {2, 2, 2, 1, 1}, c2_1[5] = {2, 2, 1, 1, 1};
  const int c1[4] = {1, 2, 1, 1}, c1_1[4] = {1, 1, 1, 1};
  const double dx2[5] = {2.0, 2.0, 2.0, 2.0, 2.0}, z3[3] = {0.0, 0.0, 0.0};

  // 1. Const-sign cancellation (8-mode near-zero E + single higher normal mode f[0]=0).
  {
    double q[48] = {0}, f[112] = {0};
    q[0] = 0x1.ceb27047b8729p-4;
    q[1] = 0x1.642c8590b2164p-5;
    q[2] = 0x1.0842108421084p-5;
    q[4] = 1e-2;
    q[5] = -1e-2;
    q[6] = 5e-3;
    q[7] = -5e-3;
    f[3] = 1.0; // normal vx mode with f[0] == 0
    run_colless_witness("2x3v_const_sign_cancel", 2, c2, dx2, q, z3, z3, f, true, true, true);
  }
  // 2. Subnormal domain guard (exact subnormal E/Bp/Bn + huge B * subnormal v_lin).
  {
    double q[48] = {0};
    q[0] = vlasov_u64_to_d(22ULL);
    q[40] = vlasov_u64_to_d(14ULL);
    q[32] = vlasov_u64_to_d((1ULL << 63) | 166ULL);
    const double hl[3] = {0.0, -0x1.0547666079ba7p+0, -0x1.0547666079ba7p+1};
    const double hq[3] = {0.0, 0x1.79c969d54553cp-2, 0x1.afc19d8606169p-5};
    run_colless_witness("2x3v_subnormal_guard", 2, c2, dx2, q, hl, hq, 0, true, true, true);

    double q2[48] = {0};
    q2[0] = 1.8 * ldexp(1.0, -924);
    q2[40] = 2.0 * ldexp(1.0, 150);
    const double dx_s[5] = {2.0, 2.0, 4.0, 2.0, 2.0};
    const double hq_s[3] = {0.0, vlasov_u64_to_d(1ULL), 0.0};
    run_colless_witness("2x3v_huge_B_subnormal_v", 2, c2, dx_s, q2, z3, hq_s, 0, false, true, false);
  }
  // 3. E=200 safe-band boundaries & near-DBL_MAX overflow/underflow (2x3v and 1x3v).
  {
    double q_lo[48] = {0}, q_hi[48] = {0}, q_max[48] = {0};
    q_lo[0] = 0x1.fffffffffffffp-200;
    q_hi[0] = 0x1.0000000000000p+202;
    q_max[2] = 1.75e308;
    const double dx_o[5] = {2.0, 2.0, 8.0, 2.0, 2.0};
    run_colless_witness("2x3v_E_below_2m200", 2, c2, dx2, q_lo, z3, z3, 0, true, true, true);
    run_colless_witness("2x3v_E_at_2p201", 2, c2, dx2, q_hi, z3, z3, 0, true, true, true);
    run_colless_witness("2x3v_E_1p75e308", 2, c2, dx_o, q_max, z3, z3, 0, false, false, true);

    double q1[18] = {0};
    q1[0] = 1.75e308;
    q1[2] = -0.5e308;
    const double dx1_o[4] = {2.0, 8.0, 2.0, 2.0};
    run_colless_witness("1x3v_E_dblmax_cancel", 1, c1, dx1_o, q1, z3, z3, 0, false, false, true);
  }
  // 4. Wide-span f (2^1000 and 2^-1000) exercising band-peeling in 2x3v and 1x3v.
  {
    double q2[48] = {0}, f2[112] = {0}, q1[18] = {0}, f1[48] = {0};
    const double hl[3] = {0.0, 1.0, 0.0};
    q2[40] = 2.0;
    f2[0] = ldexp(1.0, 1000);
    f2[1] = ldexp(1.0, -1000);
    run_colless_witness("2x3v_wide_span_f", 2, c2_1, dx2, q2, hl, z3, f2, true, true, true);

    q1[15] = 2.0;
    f1[0] = ldexp(1.0, 1000);
    f1[1] = ldexp(1.0, -1000);
    run_colless_witness("1x3v_wide_span_f", 1, c1_1, dx2, q1, hl, z3, f1, true, true, true);
  }
  // 5. E+B volume cancellation & B_vol hoisting NaN guard (2x3v and 1x3v).
  {
    const double dx_b[5] = {2.0, 2.0, ldexp(1.0, -499), ldexp(1.0, -499), 2.0};
    double q2[48] = {0}, f2[112] = {0};
    q2[40] = ldexp(1.0, -100);
    f2[0] = 1.0;
    const double hl_b[3] = {0.0, ldexp(1.0, 100), 0.0};
    run_colless_witness("2x3v_bvol_hoist", 2, c2_1, dx_b, q2, hl_b, z3, f2, true, true, true);

    const double dx_c[5] = {2.0, 2.0, ldexp(1.0, 101), 2.0, 2.0};
    double qc[48] = {0};
    qc[0] = -1.6e308;
    qc[32] = -2.0;
    qc[40] = 2.0;
    const double hl_c[3] = {0.0, 0x1.fdcf158adbb99p+1023, 0x1.fdcf158adbb99p+1023};
    run_colless_witness("2x3v_EB_dual_cancel", 2, c2, dx_c, qc, hl_c, z3, 0, false, false, true);

    const double dx1_b[4] = {2.0, ldexp(1.0, -499), ldexp(1.0, -499), 2.0};
    double q1[18] = {0}, f1[48] = {0};
    q1[15] = ldexp(1.0, -100);
    f1[0] = 1.0;
    run_colless_witness("1x3v_bvol_hoist", 1, c1_1, dx1_b, q1, hl_b, z3, f1, true, true, true);
  }
  vlasov_ftz_daz_restore(fp_saved);
}

#endif

TEST_LIST = {
  {"dg_vlasov_ho", test_dg_vlasov_ho},
#ifdef GKYL_HAVE_CUDA
  {"dg_vlasov_dev", test_dg_vlasov_dev},
  {"dg_vlasov_colless_fast_dev", test_dg_vlasov_colless_fast_dev},
  {"dg_vlasov_colless_witnesses_dev", test_dg_vlasov_colless_witnesses_dev},
#endif
  {NULL, NULL}
};
