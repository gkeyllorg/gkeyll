#include <acutest.h>

#ifdef GKYL_HAVE_LUA

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_mom_type.h>
#include <gkyl_array_rio.h>
#include <gkyl_dynvec.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_zero_lw.h>

#include <lauxlib.h>
#include <lualib.h>

#include <float.h>
#include <stdint.h>
#include <sys/stat.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void
write_field(const char *name, double mean, double higher)
{
  double lower[] = {0}, upper[] = {1};
  int cells[] = {1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, lower, upper, cells);
  struct gkyl_range range;
  gkyl_range_init_from_shape(&range, 1, cells);
  struct gkyl_array *a = gkyl_array_new(GKYL_DOUBLE, 2, 1);
  double *v = gkyl_array_fetch(a, 0);
  v[0] = mean;
  v[1] = higher;
  TEST_CHECK(gkyl_grid_sub_array_write(&grid, &range, NULL, a, name) == 0);
  gkyl_array_release(a);
}

static void
write_integrated(const char *name, double m1)
{
  gkyl_dynvec v = gkyl_dynvec_new(GKYL_DOUBLE, 4);
  double values[] = {1e20, m1, 1e30, 1e30};
  gkyl_dynvec_append(v, 0, values);
  gkyl_dynvec_write(v, name);
  TEST_CHECK(access(name, F_OK) == 0);
  gkyl_dynvec_release(v);
}

static void
write_maxwellian(const char *name, double u0, double u1, double temperature)
{
  double lower[] = {0}, upper[] = {1};
  int cells[] = {1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, lower, upper, cells);
  struct gkyl_range range;
  gkyl_range_init_from_shape(&range, 1, cells);
  struct gkyl_array *a = gkyl_array_new(GKYL_DOUBLE, 6, 1);
  double *v = gkyl_array_fetch(a, 0);
  for (int k = 0; k < 6; ++k) {
    v[k] = 0;
  }
  v[2] = u0;
  v[3] = u1;
  v[4] = temperature;
  TEST_CHECK(gkyl_grid_sub_array_write(&grid, &range, NULL, a, name) == 0);
  gkyl_array_release(a);
}

static void
write_values(const char *name, int ncomp, const double *values)
{
  double lower[] = {0}, upper[] = {1};
  int cells[] = {1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, lower, upper, cells);
  struct gkyl_range range;
  gkyl_range_init_from_shape(&range, 1, cells);
  struct gkyl_array *a = gkyl_array_new(GKYL_DOUBLE, ncomp, 1);
  memcpy(gkyl_array_fetch(a, 0), values, ncomp * sizeof(double));
  TEST_CHECK(gkyl_grid_sub_array_write(&grid, &range, NULL, a, name) == 0);
  gkyl_array_release(a);
}

static void
write_vlasov_integrated(const char *name, int ncomp, double momentum, double energy)
{
  gkyl_dynvec v = gkyl_dynvec_new(GKYL_DOUBLE, ncomp);
  double values[5] = {1e20, 0, 0, 0, 0};
  for (int k = 1; k < ncomp - 1; ++k) {
    values[k] = momentum;
  }
  values[ncomp - 1] = energy;
  gkyl_dynvec_append(v, 0, values);
  gkyl_dynvec_write(v, name);
  gkyl_dynvec_release(v);
}

static void
write_pair_dynvec(const char *name, const double *values)
{
  gkyl_dynvec v = gkyl_dynvec_new(GKYL_DOUBLE, 2);
  gkyl_dynvec_append(v, 0, values);
  gkyl_dynvec_write(v, name);
  gkyl_dynvec_release(v);
}

static void
write_balance(const char *name, int ncomp, const double *values)
{
  gkyl_dynvec v = gkyl_dynvec_new(GKYL_DOUBLE, ncomp);
  double initial[8] = {0};
  gkyl_dynvec_append(v, 0, initial);
  gkyl_dynvec_append(v, 1, values);
  gkyl_dynvec_write(v, name);
  gkyl_dynvec_release(v);
}

static void
test_scale_aware_comparison(void)
{
  char dir[] = "/tmp/gkeyll-scale-diagnostic-XXXXXX";
  TEST_ASSERT(mkdtemp(dir) != NULL);
  char old[4096];
  TEST_ASSERT(getcwd(old, sizeof old) != NULL);
  TEST_ASSERT(chdir(dir) == 0);

  write_field("M0.gkyl", 1e20, 0);
  write_field("M2par.gkyl", 1e30, 0);
  write_field("baseline.gkyl", 0, 0);
  write_field("roundoff.gkyl", 0, 1e17);
  write_field("gradient.gkyl", 0, 1e20);
  write_field("mean.gkyl", 1e20, 0);
  write_field("M2perp.gkyl", 1e30, 0);
  write_field("M3-large.gkyl", 0, 1e29);
  write_maxwellian("maxwell-baseline.gkyl", 0, 0, 1e12);
  write_maxwellian("maxwell-small.gkyl", 0, 0.01, 1e12);
  write_maxwellian("maxwell-large.gkyl", 0, 1, 1e12);
  write_maxwellian("maxwell-temp.gkyl", 0, 0.01, 1e15);
  uint64_t nan_bits = UINT64_C(0x7ff8000000000000);
  double nan_value;
  memcpy(&nan_value, &nan_bits, sizeof nan_value);
  write_field("nonfinite.gkyl", nan_value, 0);
  write_integrated("integrated-baseline.gkyl", 0);
  write_integrated("integrated-small.gkyl", 1e17);
  write_integrated("integrated-large.gkyl", 1e20);
  write_integrated("integrated-nonfinite.gkyl", nan_value);
  write_values("vlasov-M0.gkyl", 2, (double[]){1e20, 0});
  write_values("vlasov-M2.gkyl", 2, (double[]){1e30, 0});
  write_values("vlasov-M1.gkyl", 4, (double[]){0, 0, 0, 0});
  write_values("vlasov-M1-small.gkyl", 4, (double[]){1e17, 1e17, 1e17, 1e17});
  write_values("vlasov-M1-large.gkyl", 4, (double[]){1e20, 0, 0, 0});
  write_values("vlasov-LTE.gkyl", 8, (double[]){1e20, 0, 0, 0, 0, 0, 1e12, 0});
  write_values("vlasov-LTE-small.gkyl", 8, (double[]){1e20, 0, 0.01, 0, 0.01, 0, 1e12, 0});
  write_values("vlasov-LTE-large.gkyl", 8, (double[]){1e20, 0, 1, 0, 0, 0, 1e12, 0});
  write_values("vlasov-LTE-temp.gkyl", 8, (double[]){1e20, 0, 0, 0, 0, 0, 2e12, 0});
  write_vlasov_integrated("vlasov-imom.gkyl", 4, 0, 1e30);
  write_vlasov_integrated("vlasov-imom-small.gkyl", 4, 1e17, 1e30);
  write_vlasov_integrated("vlasov-imom-large.gkyl", 4, 1e20, 1e30);
  write_vlasov_integrated("vlasov-imom-energy.gkyl", 4, 0, 2e30);
  write_vlasov_integrated("vlasov-imom-1v.gkyl", 3, 1e17, 1e30);
  write_vlasov_integrated("vlasov-imom-1v-base.gkyl", 3, 0, 1e30);
  write_vlasov_integrated("vlasov-imom-3v.gkyl", 5, 1e17, 1e30);
  write_vlasov_integrated("vlasov-imom-3v-base.gkyl", 5, 0, 1e30);
  write_vlasov_integrated("vlasov-imom-bad.gkyl", 4, nan_value, 1e30);
  // Signed corrections use distribution moments; rates additionally need the actual timestep.
  write_balance("gk-scale.gkyl", 4, (double[]){1e20, 0, 1e30, 1e30});
  write_balance("gk-correction.gkyl", 4, (double[]){-1e10, 0, -1e20, -1e20});
  write_balance("gk-pos-small.gkyl", 4, (double[]){-1e10, 1e17, -1e20, -1e20});
  write_balance("gk-rate-small.gkyl", 4, (double[]){-1e10, 1e19, -1e20, -1e20});
  write_balance("gk-rate-large.gkyl", 4, (double[]){-1e10, 1e21, -1e20, -1e20});
  write_balance("gk-rate-energy.gkyl", 4, (double[]){-1e10, 1e19, -2e20, -1e20});
  write_balance("gk-rate-roundoff.gkyl", 4, (double[]){-1e10 + 1e7, 0, -1e20 + 1e17, -1e20});
  write_balance("gk-rate-density-large.gkyl", 4, (double[]){-1e10 + 1e9, 0, -1e20, -1e20});
  write_balance("gk-rate-bad.gkyl", 4, (double[]){-1e10, nan_value, -1e20, -1e20});
  write_balance("gk-dt.gkyl", 1, (double[]){0.01});
  write_balance("gk-dt-zero.gkyl", 1, (double[]){0});
  write_balance("gk-ham.gkyl", 3, (double[]){-1e10, 0, -1e-7});
  write_balance("gk-ham-small.gkyl", 3, (double[]){-1e10, 1e-8, -1e-7});
  write_balance("gk-ham-large.gkyl", 3, (double[]){-1e10, 1e-5, -1e-7});
  write_balance("gk-m1.gkyl", 1, (double[]){0});
  write_balance("gk-m1-small.gkyl", 1, (double[]){1e19});
  gkyl_dynvec wrong_time = gkyl_dynvec_new(GKYL_DOUBLE, 1);
  gkyl_dynvec_append(wrong_time, 2, (double[]){0.01});
  gkyl_dynvec_write(wrong_time, "gk-dt-wrong-time.gkyl");
  gkyl_dynvec_release(wrong_time);
  double mixed_base[] = {2.080718738636528e19, -3.5479266818092526e-16};
  double mixed_close[] = {2.0807187386365293e19, 8.2912128896862711e-18};
  double mixed_far[] = {3.080718738636528e19, 8.2912128896862711e-18};
  write_values("mixed-base.gkyl", 2, mixed_base);
  write_values("mixed-close.gkyl", 2, mixed_close);
  write_values("mixed-far.gkyl", 2, mixed_far);
  write_pair_dynvec("mixed-base-dyn.gkyl", mixed_base);
  write_pair_dynvec("mixed-close-dyn.gkyl", mixed_close);
  write_pair_dynvec("mixed-far-dyn.gkyl", mixed_far);
  write_balance("balance-base.gkyl", 6, (double[]){1e9, 1e-16, -1e21, 0, 0, 1e21});
  write_balance("balance-roundoff.gkyl", 6, (double[]){2e9, 2e-16, -1e21, 0, 0, 1e21});
  write_balance("balance-raw-drift.gkyl", 6, (double[]){1e16, 1e-16, -1e21, 0, 0, 1e21});
  write_balance("balance-norm-drift.gkyl", 6, (double[]){1e9, 1e-8, -1e21, 0, 0, 1e21});
  write_balance("balance-rate-drift.gkyl", 6, (double[]){1e9, 1e-16, -1.001e21, 0, 0, 1e21});
  write_balance("balance-nonfinite.gkyl", 6, (double[]){1e9, nan_value, -1e21, 0, 0, 1e21});
  write_balance("balance-nearzero.gkyl", 6, (double[]){1e5, 1e-17, -1e5, 0, 0, 0});
  write_balance("balance-nearzero-roundoff.gkyl", 6, (double[]){2e5, 2e-17, -2e5, 0, 0, 0});
  write_balance("balance-nearzero-large.gkyl", 6, (double[]){1e9, 1e-17, -1e9, 0, 0, 0});
  write_balance("balance-nearzero-source.gkyl", 6, (double[]){2e5, 2e-17, -2e5, 1e5, 0, 0});
  write_balance("balance-nearzero-bflux.gkyl", 6, (double[]){2e5, 2e-17, -2e5, 0, 0, 1e5});
  write_balance("balance-energy.gkyl", 8, (double[]){1e9, 0.1, -1e21, 0, 0, 1e21, 0, 0});
  write_balance(
    "balance-energy-close.gkyl", 8, (double[]){2e9, 0.100000001, -1e21, 0, 0, 1e21, 0, 0}
  );
  write_balance("balance-energy-far.gkyl", 8, (double[]){1e9, 0.2, -1e21, 0, 0, 1e21, 0, 0});

  lua_State *L = luaL_newstate();
  luaL_openlibs(L);
  gkyl_zero_lw_openlibs(L);
  lua_pushstring(L, old);
  lua_setglobal(L, "repositoryRoot");
  int status = luaL_dostring(
    L,
    "local z=G0.Zero\n"
    "local g,b=z.arrayNewFromFile('baseline.gkyl')\n"
    "local _,r=z.arrayNewFromFile('roundoff.gkyl')\n"
    "local _,h=z.arrayNewFromFile('gradient.gkyl')\n"
    "local _,v=z.arrayNewFromFile('mean.gkyl')\n"
    "local _,bad=z.arrayNewFromFile('nonfinite.gkyl')\n"
    "local _,n=z.arrayNewFromFile('M0.gkyl')\n"
    "local _,p=z.arrayNewFromFile('M2par.gkyl')\n"
    "local _,q=z.arrayNewFromFile('M2perp.gkyl')\n"
    "local _,m3=z.arrayNewFromFile('M3-large.gkyl')\n"
    "local _,mb=z.arrayNewFromFile('maxwell-baseline.gkyl')\n"
    "local _,ms=z.arrayNewFromFile('maxwell-small.gkyl')\n"
    "local _,ml=z.arrayNewFromFile('maxwell-large.gkyl')\n"
    "local _,mt=z.arrayNewFromFile('maxwell-temp.gkyl')\n"
    "assert(z.scaledMomentDiff(b,r,'M1',1e-7,n,p,nil,g))\n"
    "assert(not z.scaledMomentDiff(b,h,'M1',1e-7,n,p,nil,g))\n"
    "assert(not z.scaledMomentDiff(b,v,'M1',1e-7,n,p,nil,g))\n"
    "assert(z.scaledMomentDiff(b,r,'M1',1e-7,nil,p,nil,g)==nil)\n"
    "assert(z.scaledMomentDiff(b,r,'M3par',1e-7,n,p,nil,g))\n"
    "assert(not z.scaledMomentDiff(b,m3,'M3par',1e-7,n,p,nil,g))\n"
    "assert(z.scaledMomentDiff(b,r,'M3perp',1e-7,n,p,q,g))\n"
    "assert(not z.scaledMomentDiff(b,m3,'M3perp',1e-7,n,p,q,g))\n"
    "assert(z.scaledMomentDiff(mb,ms,'Maxwellian',1e-7,nil,nil,nil,g))\n"
    "assert(not z.scaledMomentDiff(mb,ml,'Maxwellian',1e-7,nil,nil,nil,g))\n"
    "assert(not z.scaledMomentDiff(mb,mt,'Maxwellian',1e-7,nil,nil,nil,g))\n"
    "assert(not z.arrayFinite(bad))\n"
    "assert(not z.scaledMomentDiff(b,bad,'M1',1e-7,n,p,nil,g))\n"
    "assert(z.scaledGyrokineticIntegratedDiff('integrated-baseline.gkyl','integrated-small.gkyl',1e-7))\n"
    "assert(not z.scaledGyrokineticIntegratedDiff('integrated-baseline.gkyl','integrated-large.gkyl',1e-7))\n"
    "local ok,ratio=z.scaledGyrokineticIntegratedDiff('integrated-baseline.gkyl','integrated-nonfinite.gkyl',1e-7)\n"
    "assert(ok==false and ratio==math.huge)\n"
    "local function gk(c,dt) return z.scaledGyrokineticIntegratedDiff('gk-correction.gkyl',c,1e-7,'M0M1M2parM2perp','gk-scale.gkyl',dt,1,1e-12) end\n"
    "assert(gk('gk-pos-small.gkyl'))\n"
    "assert(not gk('gk-rate-small.gkyl'))\n"
    "assert(gk('gk-rate-small.gkyl','gk-dt.gkyl'))\n"
    "assert(not gk('gk-rate-large.gkyl','gk-dt.gkyl'))\n"
    "assert(not gk('gk-rate-energy.gkyl','gk-dt.gkyl'))\n"
    "assert(gk('gk-rate-roundoff.gkyl','gk-dt.gkyl'))\n"
    "assert(gk('gk-rate-roundoff.gkyl','gk-dt-zero.gkyl')==nil)\n"
    "assert(gk('gk-rate-roundoff.gkyl','gk-dt-wrong-time.gkyl')==nil)\n"
    "local pass,ratio=gk('gk-rate-density-large.gkyl','gk-dt.gkyl')\n"
    "assert(pass==false and ratio>32*2.220446049250313e-16)\n"
    "assert(not gk('gk-rate-bad.gkyl','gk-dt.gkyl'))\n"
    "assert(gk('gk-rate-small.gkyl','gk-dt-zero.gkyl')==nil)\n"
    "assert(gk('gk-rate-small.gkyl','gk-dt-wrong-time.gkyl')==nil)\n"
    "assert(gk('gk-rate-small.gkyl','missing.gkyl')==nil)\n"
    "assert(z.scaledGyrokineticIntegratedDiff('gk-ham.gkyl','gk-ham-small.gkyl',1e-7,'HamiltonianMoments','gk-scale.gkyl','gk-dt.gkyl',2e-27,1e-12))\n"
    "assert(not z.scaledGyrokineticIntegratedDiff('gk-ham.gkyl','gk-ham-large.gkyl',1e-7,'HamiltonianMoments','gk-scale.gkyl','gk-dt.gkyl',2e-27,1e-12))\n"
    "assert(z.scaledGyrokineticIntegratedDiff('gk-m1.gkyl','gk-m1-small.gkyl',1e-7,'M1','gk-scale.gkyl','gk-dt.gkyl',1,1e-12))\n"
    "local _,vn=z.arrayNewFromFile('vlasov-M0.gkyl')\n"
    "local _,ve=z.arrayNewFromFile('vlasov-M2.gkyl')\n"
    "local _,vb=z.arrayNewFromFile('vlasov-M1.gkyl')\n"
    "local _,vs=z.arrayNewFromFile('vlasov-M1-small.gkyl')\n"
    "local _,vl=z.arrayNewFromFile('vlasov-M1-large.gkyl')\n"
    "local _,vt=z.arrayNewFromFile('vlasov-LTE.gkyl')\n"
    "local _,vts=z.arrayNewFromFile('vlasov-LTE-small.gkyl')\n"
    "local _,vtl=z.arrayNewFromFile('vlasov-LTE-large.gkyl')\n"
    "local _,vtt=z.arrayNewFromFile('vlasov-LTE-temp.gkyl')\n"
    "assert(z.scaledVlasovMomentDiff(vb,vs,'M1',1e-7,1e-7,vn,ve,nil,g))\n"
    "assert(not z.scaledVlasovMomentDiff(vb,vl,'M1',1e-7,1e-7,vn,ve,nil,g))\n"
    "assert(z.scaledVlasovMomentDiff(vb,vs,'M1',1e-7,1e-7,vn,nil,vt,g))\n"
    "assert(z.scaledVlasovMomentDiff(vb,vs,'M1',1e-7,1e-7,vn,nil,nil,g)==nil)\n"
    "assert(z.scaledVlasovMomentDiff(vt,vts,'LTE',1e-7,1e-7,vn,nil,nil,g))\n"
    "assert(not z.scaledVlasovMomentDiff(vt,vtl,'LTE',1e-7,1e-7,vn,nil,nil,g))\n"
    "assert(not z.scaledVlasovMomentDiff(vt,vtt,'LTE',1e-7,1e-7,vn,nil,nil,g))\n"
    "assert(z.scaledVlasovIntegratedDiff('vlasov-imom.gkyl','vlasov-imom-small.gkyl',1e-7,1e-7))\n"
    "assert(not z.scaledVlasovIntegratedDiff('vlasov-imom.gkyl','vlasov-imom-large.gkyl',1e-7,1e-7))\n"
    "assert(not z.scaledVlasovIntegratedDiff('vlasov-imom.gkyl','vlasov-imom-energy.gkyl',1e-7,1e-7))\n"
    "assert(z.scaledVlasovIntegratedDiff('vlasov-imom-1v-base.gkyl','vlasov-imom-1v.gkyl',1e-7,1e-7))\n"
    "assert(z.scaledVlasovIntegratedDiff('vlasov-imom-3v-base.gkyl','vlasov-imom-3v.gkyl',1e-7,1e-7))\n"
    "local vok,vr=z.scaledVlasovIntegratedDiff('vlasov-imom.gkyl','vlasov-imom-bad.gkyl',1e-7,1e-7)\n"
    "assert(vok==false and vr==math.huge)\n"
    "local _,xb=z.arrayNewFromFile('mixed-base.gkyl')\n"
    "local _,xc=z.arrayNewFromFile('mixed-close.gkyl')\n"
    "local _,xf=z.arrayNewFromFile('mixed-far.gkyl')\n"
    "local xr=z.createGridRanges(g,{0,0,0,0,0,0,0})\n"
    "local xd=z.arrayDiff(xb,xc,xr,1e-7,1e-7)\n"
    "assert(math.abs(xd.min_abs_diff)>1e-7 and xd.max_rel_diff==1 and xd.within_combined_tol)\n"
    "assert(not z.arrayDiff(xb,xf,xr,1e-7,1e-7).within_combined_tol)\n"
    "local yd=z.dynvecDiff('mixed-base-dyn.gkyl','mixed-close-dyn.gkyl',1e-7,1e-7)\n"
    "assert(yd.is_finite)\n"
    "assert(not z.dynvecDiff('integrated-baseline.gkyl','integrated-nonfinite.gkyl',1e-7,1e-7).is_finite)\n"
    "assert(yd.is_compatible and math.abs(yd.min_abs_diff)>1e-7 and yd.max_rel_diff==1 and yd.within_combined_tol)\n"
    "assert(not z.dynvecDiff('mixed-base-dyn.gkyl','mixed-far-dyn.gkyl',1e-7,1e-7).within_combined_tol)\n"
    "assert(z.scaledGyrokineticBalanceDiff('balance-base.gkyl','balance-roundoff.gkyl',1e-7,1e-7))\n"
    "assert(z.scaledGyrokineticBalanceDiff('balance-nearzero.gkyl','balance-nearzero-roundoff.gkyl',1e-7,1e-7,'gk-scale.gkyl','gk-dt.gkyl'))\n"
    "assert(not z.scaledGyrokineticBalanceDiff('balance-nearzero.gkyl','balance-nearzero-large.gkyl',1e-7,1e-7,'gk-scale.gkyl','gk-dt.gkyl'))\n"
    "assert(not z.scaledGyrokineticBalanceDiff('balance-nearzero.gkyl','balance-nearzero-source.gkyl',1e-7,1e-7,'gk-scale.gkyl','gk-dt.gkyl'))\n"
    "assert(not z.scaledGyrokineticBalanceDiff('balance-nearzero.gkyl','balance-nearzero-bflux.gkyl',1e-7,1e-7,'gk-scale.gkyl','gk-dt.gkyl'))\n"
    "assert(z.scaledGyrokineticBalanceDiff('balance-nearzero.gkyl','balance-nearzero-roundoff.gkyl',1e-7,1e-7,'missing.gkyl','gk-dt.gkyl')==nil)\n"
    "assert(z.scaledGyrokineticBalanceDiff('balance-nearzero.gkyl','balance-nearzero-roundoff.gkyl',1e-7,1e-7,'gk-scale.gkyl','gk-dt-wrong-time.gkyl')==nil)\n"
    "assert(not z.scaledGyrokineticBalanceDiff('balance-base.gkyl','balance-raw-drift.gkyl',1e-7,1e-7))\n"
    "assert(z.dynvecDiff('balance-base.gkyl','balance-norm-drift.gkyl',1e-7,1e-7).within_combined_tol)\n"
    "assert(not z.scaledGyrokineticBalanceDiff('balance-base.gkyl','balance-norm-drift.gkyl',1e-7,1e-7))\n"
    "assert(not z.scaledGyrokineticBalanceDiff('balance-base.gkyl','balance-rate-drift.gkyl',1e-7,1e-7))\n"
    "assert(not z.scaledGyrokineticBalanceDiff('balance-base.gkyl','balance-nonfinite.gkyl',1e-7,1e-7))\n"
    "assert(z.scaledGyrokineticBalanceDiff('balance-energy.gkyl','balance-energy-close.gkyl',1e-7,1e-7))\n"
    "assert(not z.scaledGyrokineticBalanceDiff('balance-energy.gkyl','balance-energy-far.gkyl',1e-7,1e-7))\n"
    "assert(z.scaledGyrokineticBalanceDiff('balance-base.gkyl','balance-energy.gkyl',1e-7,1e-7)==nil)\n"
  );
  TEST_CHECK(status == 0);
  TEST_MSG("%s", status ? lua_tostring(L, -1) : "");
  // Exercise the actual Lua filename dispatch, which previously skipped renamed diagnostics.
  const char *dispatch =
    "local f=assert(io.open(repositoryRoot..'/gkeyll/lua/Tool/runregression.lua'))\n"
    "local src=f:read('*a'); f:close()\n"
    "local helper=assert(src:match('(local function readFileMetadata.-)local function compareFiles'))\n"
    "local retry=assert(loadstring('local lfs={attributes=function() return true end}\\n'..helper..'\\nreturn scaledGyrokineticIntegratedRetry'))()\n"
    "local saved=G0.Zero.scaledGyrokineticIntegratedDiff\n"
    "G0.Zero.scaledGyrokineticIntegratedDiff=function(...) return {...} end\n"
    "local root='/tmp/gyrokinetic/test-ion'\n"
    "local a=retry(root..'_integrated_M0M1M2parM2perp.gkyl','candidate',1e-12,1e-7)\n"
    "assert(a[4]=='M0M1M2parM2perp' and a[5]==a[1] and a[6]==nil)\n"
    "local b=retry(root..'_fdot_integrated_M1.gkyl','candidate',1e-12,1e-7)\n"
    "assert(b[4]=='M1' and b[5]==root..'_integrated_M0M1M2parM2perp.gkyl' and b[6]=='/tmp/gyrokinetic/test-dt.gkyl')\n"
    "local c=retry(root..'_positivity_integrated_M0M1M2parM2perp.gkyl','candidate',1e-12,1e-7)\n"
    "assert(c[5]==root..'_integrated_M0M1M2parM2perp.gkyl' and c[6]==nil)\n"
    "assert(retry(root..'_integrated_moms.gkyl','candidate',1e-12,1e-7)==nil)\n"
    "assert(retry(root..'_integrated_M2.gkyl','candidate',1e-12,1e-7)==nil)\n"
    "assert(retry('/tmp/vlasov/test-ion_integrated_M1.gkyl','candidate',1e-12,1e-7)==nil)\n"
    "G0.Zero.scaledGyrokineticIntegratedDiff=saved\n";
  status = luaL_dostring(L, dispatch);
  TEST_CHECK(status == 0);
  if (status != 0) {
    TEST_MSG("%s", lua_tostring(L, -1));
  }
  lua_close(L);

  remove("M0.gkyl");
  remove("M2par.gkyl");
  remove("baseline.gkyl");
  remove("roundoff.gkyl");
  remove("gradient.gkyl");
  remove("mean.gkyl");
  remove("M2perp.gkyl");
  remove("M3-large.gkyl");
  remove("maxwell-baseline.gkyl");
  remove("maxwell-small.gkyl");
  remove("maxwell-large.gkyl");
  remove("maxwell-temp.gkyl");
  remove("nonfinite.gkyl");
  remove("integrated-baseline.gkyl");
  remove("integrated-small.gkyl");
  remove("integrated-large.gkyl");
  remove("integrated-nonfinite.gkyl");
  remove("mixed-base.gkyl");
  remove("mixed-close.gkyl");
  remove("mixed-far.gkyl");
  remove("mixed-base-dyn.gkyl");
  remove("mixed-close-dyn.gkyl");
  remove("mixed-far-dyn.gkyl");
  const char *balance_files[] = {
    "balance-base.gkyl",
    "balance-roundoff.gkyl",
    "balance-raw-drift.gkyl",
    "balance-norm-drift.gkyl",
    "balance-rate-drift.gkyl",
    "balance-nonfinite.gkyl",
    "balance-energy.gkyl",
    "balance-energy-close.gkyl",
    "balance-energy-far.gkyl",
    "balance-nearzero.gkyl",
    "balance-nearzero-roundoff.gkyl",
    "balance-nearzero-large.gkyl",
    "balance-nearzero-source.gkyl",
    "balance-nearzero-bflux.gkyl"
  };
  for (size_t i = 0; i < sizeof(balance_files) / sizeof(balance_files[0]); ++i) {
    remove(balance_files[i]);
  }
  const char *vlasov_files[] = {"vlasov-M0.gkyl",           "vlasov-M2.gkyl",
                                "vlasov-M1.gkyl",           "vlasov-M1-small.gkyl",
                                "vlasov-M1-large.gkyl",     "vlasov-LTE.gkyl",
                                "vlasov-LTE-small.gkyl",    "vlasov-LTE-large.gkyl",
                                "vlasov-LTE-temp.gkyl",     "vlasov-imom.gkyl",
                                "vlasov-imom-small.gkyl",   "vlasov-imom-large.gkyl",
                                "vlasov-imom-energy.gkyl",  "vlasov-imom-1v.gkyl",
                                "vlasov-imom-1v-base.gkyl", "vlasov-imom-3v.gkyl",
                                "vlasov-imom-3v-base.gkyl", "vlasov-imom-bad.gkyl"};
  for (size_t i = 0; i < sizeof(vlasov_files) / sizeof(vlasov_files[0]); ++i) {
    remove(vlasov_files[i]);
  }
  const char *gk_files[] = {"gk-scale.gkyl",         "gk-correction.gkyl",
                            "gk-pos-small.gkyl",     "gk-rate-small.gkyl",
                            "gk-rate-large.gkyl",    "gk-rate-energy.gkyl",
                            "gk-rate-roundoff.gkyl", "gk-rate-density-large.gkyl",
                            "gk-rate-bad.gkyl",      "gk-dt.gkyl",
                            "gk-dt-zero.gkyl",       "gk-dt-wrong-time.gkyl",
                            "gk-ham.gkyl",           "gk-ham-small.gkyl",
                            "gk-ham-large.gkyl",     "gk-m1.gkyl",
                            "gk-m1-small.gkyl"};
  for (size_t i = 0; i < sizeof(gk_files) / sizeof(gk_files[0]); ++i) {
    remove(gk_files[i]);
  }
  TEST_CHECK(chdir(old) == 0);
  TEST_CHECK(rmdir(dir) == 0);
}

static struct gkyl_array *
mkarr(int ncomp, size_t size)
{
  return gkyl_array_new(GKYL_DOUBLE, ncomp, size);
}

// Write actual modal metadata so dispatch tests exercise the on-disk header too.
static void
write_modal_field(
  const char *path, const struct gkyl_rect_grid *grid, const struct gkyl_basis *basis,
  const struct gkyl_array *array, const char *description, const char *value_form
)
{
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range range, ext_range;
  gkyl_create_grid_ranges(grid, nghost, &ext_range, &range);
  struct gkyl_msgpack_map_elem entries[] = {
    {.key = "value_form", .elem_type = GKYL_MP_STRING, .cval = value_form},
    {.key = "basis_type", .elem_type = GKYL_MP_STRING, .cval = basis->id},
    {.key = "poly_order", .elem_type = GKYL_MP_INT, .ival = basis->poly_order},
    {.key = "Description", .elem_type = GKYL_MP_STRING, .cval = description},
  };
  struct gkyl_msgpack_data *meta = description ? gkyl_msgpack_create(4, entries) : NULL;
  TEST_CHECK(gkyl_grid_sub_array_write(grid, &range, meta, array, path) == 0);
  if (meta) {
    gkyl_msgpack_data_release(meta);
  }
}

static void
check_lua(lua_State *L, const char *script)
{
  int status = luaL_dostring(L, script);
  TEST_CHECK(status == 0);
  TEST_MSG("%s", status ? lua_tostring(L, -1) : "");
  if (status) {
    lua_pop(L, 1);
  }
}

static void
test_modal_field_comparison_ho(void)
{
  // Check cell/component isolation, baseline-only scales, and stable modal norms.
  char dir[] = "/tmp/gkeyll-modal-norm-XXXXXX";
  TEST_ASSERT(mkdtemp(dir) != NULL);
  char base_path[4096], cand_path[4096];
  snprintf(base_path, sizeof base_path, "%s/base.gkyl", dir);
  snprintf(cand_path, sizeof cand_path, "%s/cand.gkyl", dir);
  lua_State *L = luaL_newstate();
  luaL_openlibs(L);
  gkyl_zero_lw_openlibs(L);
  lua_pushstring(L, base_path);
  lua_setglobal(L, "basePath");
  lua_pushstring(L, cand_path);
  lua_setglobal(L, "candPath");
  check_lua(
    L,
    "function modal(absTol,relTol,basis,order)\n"
    " local g,b=G0.Zero.arrayNewFromFile(basePath)\n"
    " local _,c=G0.Zero.arrayNewFromFile(candPath)\n"
    " return G0.Zero.modalFieldDiff(b,c,g,basis or 'serendipity',order or 1,absTol or 1e-7,relTol or 1e-7)\n"
    "end\n"
  );

  // Exercise supported dimensions, polynomial orders, and packed scalar blocks.
  for (int tensor = 0; tensor < 2; ++tensor) {
    for (int ndim = 1; ndim <= 3; ++ndim) {
      for (int order = 0; order <= 3; ++order) {
        struct gkyl_basis basis;
        if (tensor) {
          gkyl_cart_modal_tensor(&basis, ndim, order);
        } else {
          gkyl_cart_modal_serendip(&basis, ndim, order);
        }
        double lower[] = {0, 0, 0}, upper[] = {1, 1, 1};
        int cells[] = {2, 1, 1};
        struct gkyl_rect_grid grid;
        gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
        // Ten scalars cover packed moments and vector/tensor components.
        struct gkyl_array *base = mkarr(10 * basis.num_basis, 2);
        struct gkyl_array *cand = mkarr(10 * basis.num_basis, 2);
        gkyl_array_clear(base, 0);
        for (int cell = 0; cell < 2; ++cell) {
          double *bv = gkyl_array_fetch(base, cell);
          for (int comp = 0; comp < 10; ++comp) {
            bv[comp * basis.num_basis] = 1e14;
          }
        }
        gkyl_array_copy(cand, base);
        double *cv = gkyl_array_fetch(cand, 1);
        cv[9 * basis.num_basis + basis.num_basis - 1] += 500;
        write_modal_field(base_path, &grid, &basis, base, "Number density.", "modal");
        write_modal_field(cand_path, &grid, &basis, cand, "Number density.", "modal");
        char script[512];
        snprintf(script, sizeof script, "assert(modal(1e-7,1e-7,'%s',%d))", basis.id, order);
        check_lua(L, script);
        // A large error must fail at the changed scalar and cell, including p0.
        cv[9 * basis.num_basis + basis.num_basis - 1] += 1e9;
        write_modal_field(cand_path, &grid, &basis, cand, "Number density.", "modal");
        snprintf(
          script, sizeof script,
          "local ok,r,cell,c=modal(1e-7,1e-7,'%s',%d); assert(ok==false and r>1e-7 and cell[1]==2 and c==10)",
          basis.id, order
        );
        check_lua(L, script);
        gkyl_array_release(base);
        gkyl_array_release(cand);
      }
    }
  }

  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 1, 1);
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, (double[]){0}, (double[]){1}, (int[]){2});
  struct gkyl_array *base = mkarr(3 * basis.num_basis, 2);
  struct gkyl_array *cand = mkarr(3 * basis.num_basis, 2);
  uint64_t nan_bits = UINT64_C(0x7ff8000000000000), inf_bits = UINT64_C(0x7ff0000000000000);
  double nan_value, inf_value;
  memcpy(&nan_value, &nan_bits, sizeof nan_value);
  memcpy(&inf_value, &inf_bits, sizeof inf_value);
  for (int scenario = 0; scenario < 13; ++scenario) {
    gkyl_array_clear(base, 0);
    gkyl_array_clear(cand, 0);
    double *bv = gkyl_array_fetch(base, 0), *cv = gkyl_array_fetch(cand, 0);
    double abs_tol = 1e-7, rel_tol = 1e-7;
    bool expected = false;
    switch (scenario) {
      case 0: // A large neighboring component cannot mask a small component's error.
        bv[0] = cv[0] = 1e20;
        bv[basis.num_basis] = 1;
        cv[basis.num_basis] = 2;
        break;
      case 1: // A large neighboring cell cannot supply the denominator.
        bv[0] = cv[0] = 1e20;
        ((double *)gkyl_array_fetch(base, 1))[0] = 1;
        ((double *)gkyl_array_fetch(cand, 1))[0] = 2;
        break;
      case 2:
        cv[0] = 2e-7;
        break; // Zero baseline has no norm allowance.
      case 3:
        cv[0] = 1e-8;
        expected = true;
        break; // Preserve ordinary absolute acceptance.
      case 4:
        bv[0] = cv[0] = 1;
        cv[1] = 1;
        rel_tol = 0.8;
        break; // Candidate inflation cannot set the scale.
      case 5:
        bv[0] = cv[0] = DBL_MAX;
        bv[1] = 1;
        cv[1] = 1e298;
        expected = true;
        break;
      case 6:
        bv[0] = DBL_MAX;
        cv[0] = -DBL_MAX;
        break; // Subtraction overflow must not pass.
      case 7:
        bv[0] = cv[0] = 1e-300;
        bv[1] = 1e-310;
        cv[1] = 2e-310;
        abs_tol = 0;
        expected = true;
        break;
      case 8:
        bv[0] = cv[0] = 1e14;
        cv[1] = nan_value;
        break;
      case 9:
        bv[0] = cv[0] = inf_value;
        break;
      case 10:
        bv[0] = cv[0] = 1e14;
        cv[0] += 1e9;
        break; // The mean is included.
      case 11:
        expected = true;
        break; // Identical zero blocks pass.
      case 12:
        bv[0] = cv[0] = DBL_MAX;
        bv[1] = 1e-100;
        cv[1] = 2e-100;
        abs_tol = rel_tol = 0;
        break; // Underflowed relative errors must not pass an exact comparison.
    }
    write_modal_field(base_path, &grid, &basis, base, "Number density.", "modal");
    write_modal_field(cand_path, &grid, &basis, cand, "Number density.", "modal");
    char script[256];
    snprintf(
      script, sizeof script, "assert(modal(%.17g,%.17g)==%s, 'scenario %d')", abs_tol, rel_tol,
      expected ? "true" : "false", scenario
    );
    check_lua(L, script);
  }
  check_lua(
    L,
    "assert(modal(0,0,'hybrid')==nil)\n"
    "assert(modal(0,0,'serendipity',4)==nil)\n"
    "assert(modal(0,0,'serendipity',0.5)==nil)\n"
    "assert(modal(0,0,'serendipity',0/0)==nil)\n"
    "assert(modal(0,0,'serendipity',3)==nil)\n"
  ); // Six coefficients cannot form p3 blocks.
  gkyl_array_release(base);
  gkyl_array_release(cand);
  lua_close(L);
  remove(base_path);
  remove(cand_path);
  rmdir(dir);
}

static void
test_modal_dispatch_ho(void)
{
  // Exercise the real comparison chain and fail-safe eligibility using file metadata.
  char dir[] = "/tmp/gkeyll-modal-dispatch-XXXXXX";
  TEST_ASSERT(mkdtemp(dir) != NULL);
  char root[4096], base_path[4096], cand_path[4096], old[4096];
  TEST_ASSERT(getcwd(old, sizeof old) != NULL);
  snprintf(root, sizeof root, "%s/gyrokinetic", dir);
  TEST_ASSERT(mkdir(root, 0700) == 0);
  lua_State *L = luaL_newstate();
  luaL_openlibs(L);
  gkyl_zero_lw_openlibs(L);
  lua_pushstring(L, old);
  lua_setglobal(L, "repositoryRoot");
  check_lua(
    L,
    "package.path=repositoryRoot..'/gkeyll/lua/?.lua;'..package.path\n"
    "local f=assert(io.open(repositoryRoot..'/gkeyll/lua/Tool/runregression.lua'))\n"
    "local src=f:read('*a'); f:close()\n"
    "local section=assert(src:match('(local function diffMagnitudes.-)%-%- %-%-%-%- Post%-run'))\n"
    "local prelude=[[local function noop() end\n"
    "local log,verboseLog=noop,noop\n"
    "local function shortPath(p) return p end\n"
    "local basename=shortPath\n"
    "local lfs={attributes=function(p) local f=io.open(p); if f then f:close(); return true end end}\n]]\n"
    "compare,eligible,retry=assert(loadstring(prelude..section..'\\nreturn compareFiles,gyrokineticModalEligible,modalGyrokineticRetry'))()\n"
    "function check(expected) local ok,why=compare(basePath,candPath,1e-7,1e-7); assert(ok==expected,why) end\n"
  );
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 1, 1);
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, (double[]){0}, (double[]){1}, (int[]){1});
  struct gkyl_array *base = mkarr(3 * basis.num_basis, 1), *cand = mkarr(3 * basis.num_basis, 1);
  gkyl_array_clear(base, 0);
  for (int c = 0; c < 3; ++c) {
    ((double *)gkyl_array_fetch(base, 0))[c * basis.num_basis] = 1e14;
  }
  gkyl_array_copy(cand, base);
  ((double *)gkyl_array_fetch(cand, 0))[1] = 500;
  // All canonical names, including names containing underscores and neutral moments.
  for (int m = 0; m < GKYL_F_MOMENT_COUNT; ++m) {
    snprintf(
      base_path, sizeof base_path, "%s/base-neut_source_%s_1.gkyl", root,
      gkyl_distribution_moments_strs[m]
    );
    snprintf(
      cand_path, sizeof cand_path, "%s/cand-neut_source_%s_1.gkyl", root,
      gkyl_distribution_moments_strs[m]
    );
    lua_pushstring(L, base_path);
    lua_setglobal(L, "basePath");
    lua_pushstring(L, cand_path);
    lua_setglobal(L, "candPath");
    write_modal_field(
      base_path, &grid, &basis, base, gkyl_distribution_moments_descriptions[m], "modal"
    );
    write_modal_field(
      cand_path, &grid, &basis, cand, gkyl_distribution_moments_descriptions[m], "modal"
    );
    check_lua(L, "check(true)");
    remove(base_path);
    remove(cand_path);
  }
  const char *descriptions[] = {
    "Number density.",
    "Distribution function times Jacobians.",
    "Geometry.",
    "Velocity-space moment of the boundary flux.",
    "Velocity-space moment of the neutral species source.",
    "Square of the velocity cutoff used in the gyrokinetic sheath BC.",
    "M0M1M2PARM2PERP moments of the change in the distribution by the positivity shift."
  };
  const char *names[] = {"M0",
                         "M0",
                         "M0",
                         "bflux_zlower_M0",
                         "source_M0",
                         "bc_zlower_vcutsq",
                         "positivity_M0M1M2parM2perp"};
  for (int d = 0; d < 7; ++d) {
    snprintf(base_path, sizeof base_path, "%s/base-ion_%s_1.gkyl", root, names[d]);
    snprintf(cand_path, sizeof cand_path, "%s/cand-ion_%s_1.gkyl", root, names[d]);
    lua_pushstring(L, base_path);
    lua_setglobal(L, "basePath");
    lua_pushstring(L, cand_path);
    lua_setglobal(L, "candPath");
    write_modal_field(base_path, &grid, &basis, base, descriptions[d], "modal");
    write_modal_field(cand_path, &grid, &basis, cand, descriptions[d], "modal");
    check_lua(L, d == 1 || d == 2 ? "check(false)" : "check(true)");
    // Missing metadata, nodal representation, and different polynomial orders cannot rescue.
    write_modal_field(cand_path, &grid, &basis, cand, NULL, "modal");
    check_lua(L, "check(false)");
    write_modal_field(cand_path, &grid, &basis, cand, descriptions[d], "nodal");
    check_lua(L, "check(false)");
    struct gkyl_basis other_basis;
    gkyl_cart_modal_serendip(&other_basis, 1, 2);
    write_modal_field(cand_path, &grid, &other_basis, cand, descriptions[d], "modal");
    check_lua(L, "check(false)");
    // Metadata restrictions do not change an ordinary success.
    write_modal_field(cand_path, &grid, &basis, base, NULL, "modal");
    check_lua(L, "check(true)");
    remove(base_path);
    remove(cand_path);
  }
  check_lua(
    L, "local meta={Description='Number density.'}\n"
       "assert(not eligible('/tmp/vlasov/species_M0_1.gkyl',meta))\n"
       "assert(not eligible('/tmp/gyrokinetic/species_integrated_M0.gkyl',meta))\n"
       "assert(not eligible('/tmp/gyrokinetic/species_1.gkyl',meta))\n"
       "assert(not eligible('/tmp/gyrokinetic/species_mapc2p_1.gkyl',meta))\n"
  );
  // Keep thermal and modal acceptance as independent whole-file checks.
  snprintf(base_path, sizeof base_path, "%s/base-ion_MaxwellianMoments_1.gkyl", root);
  snprintf(cand_path, sizeof cand_path, "%s/cand-ion_MaxwellianMoments_1.gkyl", root);
  lua_pushstring(L, base_path);
  lua_setglobal(L, "basePath");
  lua_pushstring(L, cand_path);
  lua_setglobal(L, "candPath");
  const char *description = gkyl_distribution_moments_descriptions[GKYL_F_MOMENT_MAXWELLIAN];
  double *bv = gkyl_array_fetch(base, 0), *cv = gkyl_array_fetch(cand, 0);
  bv[basis.num_basis] = 0;
  gkyl_array_copy(cand, base);
  cv[basis.num_basis + 1] = 0.01;
  write_modal_field(base_path, &grid, &basis, base, description, "modal");
  write_modal_field(cand_path, &grid, &basis, cand, description, "modal");
  check_lua(
    L,
    "check(true)\n"
    "local g,b=G0.Zero.arrayNewFromFile(basePath); local _,c=G0.Zero.arrayNewFromFile(candPath)\n"
    "assert(G0.Zero.modalFieldDiff(b,c,g,'serendipity',1,1e-7,1e-7)==false)\n"
  );
  cv[1] = 500;
  write_modal_field(cand_path, &grid, &basis, cand, description, "modal");
  check_lua(L, "check(false)"); // Neither retry may borrow acceptance from the other.
  cv[basis.num_basis + 1] = 0;
  write_modal_field(cand_path, &grid, &basis, cand, description, "modal");
  check_lua(
    L,
    "local g,b=G0.Zero.arrayNewFromFile(basePath); local _,c=G0.Zero.arrayNewFromFile(candPath)\n"
    "assert(G0.Zero.scaledMomentDiff(b,c,'Maxwellian',1e-7,nil,nil,nil,g)==false)\n"
    "check(true)\n"
  ); // A failed thermal retry must still reach the modal retry.
  remove(base_path);
  remove(cand_path);
  gkyl_array_release(base);
  gkyl_array_release(cand);
  lua_close(L);
  rmdir(root);
  rmdir(dir);
}

static void
test_spatial_rms_dispatch_ho(void)
{
  char dir[] = "/tmp/gkeyll-spatial-rms-XXXXXX";
  TEST_ASSERT(mkdtemp(dir) != NULL);
  char root[4096], base_path[4096], cand_path[4096], old[4096];
  TEST_ASSERT(getcwd(old, sizeof old) != NULL);
  snprintf(root, sizeof root, "%s/gyrokinetic", dir);
  TEST_ASSERT(mkdir(root, 0700) == 0);
  snprintf(base_path, sizeof base_path, "%s/base-ion_lbo_nu_prim_moms_1.gkyl", root);
  snprintf(cand_path, sizeof cand_path, "%s/cand-ion_lbo_nu_prim_moms_1.gkyl", root);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 1, 1);
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, (double[]){0}, (double[]){1}, (int[]){2});
  struct gkyl_array *base = mkarr(2 * basis.num_basis, 2);
  struct gkyl_array *cand = mkarr(2 * basis.num_basis, 2);
  gkyl_array_clear(base, 0);
  ((double *)gkyl_array_fetch(base, 1))[0] = 1000;
  gkyl_array_copy(cand, base);
  double *changed = gkyl_array_fetch(cand, 0);
  changed[0] = 5e-5;
  const char *description = "Drift velocity and thermal speed squared, times collision frequency, "
                            "summed over colliding species.";
  write_modal_field(base_path, &grid, &basis, base, description, "modal");
  write_modal_field(cand_path, &grid, &basis, cand, description, "modal");
  lua_State *L = luaL_newstate();
  luaL_openlibs(L);
  gkyl_zero_lw_openlibs(L);
  lua_pushstring(L, old);
  lua_setglobal(L, "repositoryRoot");
  lua_pushstring(L, base_path);
  lua_setglobal(L, "basePath");
  lua_pushstring(L, cand_path);
  lua_setglobal(L, "candPath");
  check_lua(
    L,
    "package.path=repositoryRoot..'/gkeyll/lua/?.lua;'..package.path\n"
    "local f=assert(io.open(repositoryRoot..'/gkeyll/lua/Tool/runregression.lua'))\n"
    "local src=f:read('*a'); f:close()\n"
    "local section=assert(src:match('(local function diffMagnitudes.-)%-%- %-%-%-%- Post%-run'))\n"
    "local prelude=[[local function noop() end\n"
    "local log,verboseLog=noop,noop\n"
    "local function shortPath(p) return p end\n"
    "local basename=shortPath\n"
    "local lfs={attributes=function(p) local f=io.open(p); if f then f:close(); return true end end}\n]]\n"
    "compare=assert(loadstring(prelude..section..'\\nreturn compareFiles'))()\n"
    "function check(expected) local ok,why=compare(basePath,candPath,1e-7,1e-7); assert(ok==expected,why) end\n"
    "function rms() local g,b=G0.Zero.arrayNewFromFile(basePath); local _,c=G0.Zero.arrayNewFromFile(candPath)\n"
    " local r=G0.Zero.createGridRanges(g,{0,0,0}); return G0.Zero.spatialRmsDiff(b,c,r,1e-7,1e-7) end\n"
    "assert(rms()) check(true)\n"
  );
  changed[1] = 5e-5; // Its baseline coefficient is zero everywhere.
  write_modal_field(cand_path, &grid, &basis, cand, description, "modal");
  check_lua(L, "assert(not rms()) check(false)");
  changed[1] = 0;
  changed[0] = 1e-3;
  write_modal_field(cand_path, &grid, &basis, cand, description, "modal");
  check_lua(L, "assert(not rms()) check(false)");
  changed[0] = 5e-5;
  write_modal_field(cand_path, &grid, &basis, cand, "Unrelated diagnostic.", "modal");
  check_lua(L, "assert(rms()) check(false)");
  write_modal_field(cand_path, &grid, &basis, cand, description, "nodal");
  check_lua(L, "check(false)");
  uint64_t nan_bits = UINT64_C(0x7ff8000000000000);
  memcpy(changed, &nan_bits, sizeof nan_bits);
  write_modal_field(cand_path, &grid, &basis, cand, description, "modal");
  check_lua(L, "assert(rms()==nil) check(false)");
  changed[0] = 5e-5;
  struct gkyl_array *wrong = mkarr(3 * basis.num_basis, 2);
  gkyl_array_clear(wrong, 0);
  write_modal_field(cand_path, &grid, &basis, wrong, description, "modal");
  check_lua(L, "assert(rms()==nil) check(false)");
  gkyl_array_release(wrong);
  remove(base_path);
  remove(cand_path);
  gkyl_array_release(base);
  gkyl_array_release(cand);
  lua_close(L);
  rmdir(root);
  rmdir(dir);
}

TEST_LIST = {
  {"scale_aware_comparison", test_scale_aware_comparison},
  {"modal_field_comparison_ho", test_modal_field_comparison_ho},
  {"modal_dispatch_ho", test_modal_dispatch_ho},
  {"spatial_rms_dispatch_ho", test_spatial_rms_dispatch_ho},
  {NULL, NULL}
};

#else

TEST_LIST = {{NULL, NULL}};

#endif
