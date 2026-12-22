-- Tests skipped by the C regression suite.
-- Remove an entry manually to re-enable the test.
-- gpu: C tests whose GPU variant timed out (CPU variant still runs).
return {
   ignore = {
      tests = {
         "rt_euler_rgfm_shock_bubble",
         "rt_gr_multifluid_coord_ks_bhl_static",
         "rt_10m_ot_grad_closure",
         "rt_gr_multifluid_coord_ks_bhl_spinning",
         "rt_euler_mixture_shock_bubble",
         "rt_gr_multifluid_coord_ks_bhl_spinning_tetrad",
         "rt_gr_multifluid_coord_ks_bhl_static_tetrad",
         "rt_euler_multiblock",
         "rt_10m_riem_nn_closure_p1",
         "rt_10m_ot_nn_closure",
         "rt_10m_riem_nn_closure_p2",
         "rt_10m_burch_grad_closure",
         "rt_10m_ot",
         "rt_gr_kh_2d",
         "rt_gr_mild_shock",
         "rt_gr_multifluid_riem_tetrad",
         "rt_gr_ultra_rel_shock",
         "rt_gr_multifluid_riem",
         "rt_gr_perturbed_density",
         "rt_gr_quadrants_2d",
         "rt_gr_strong_blast",
         "rt_euler_rgfm_fedkiw_shock",
         "rt_gr_mild_shock_tetrad",
         "rt_gr_ultra_rel_shock_tetrad",
         "rt_5m_friction",
         "rt_coldfluid_em_coupling",
         "rt_5m_elc_heat_flux",
         "rt_coldfluid_beach",
         "rt_5m_ion_heat_flux",
         "rt_5m_hartmann",
         "rt_iso_euler_hartmann",
      },
      gpu = {
      },
   },
   moat = {
      "rt_euler_sodshock", "rt_mhd_brio_wu", "rt_10m_riem", "rt_5m_gem",
      "rt_maxwell_plane_wave_1d", "rt_gr_einstein_plane_shock",
   },
   parallel = {
      { name = "rt_5m_mom_beach", cuts = { 4 } },
      { name = "rt_10m_gem", cuts = { 2, 2 } },
   },
}
