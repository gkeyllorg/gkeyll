-- Tests skipped by the C regression suite.
-- Remove an entry manually to re-enable the test.
-- gpu: C tests whose GPU variant does not run (CPU variant still runs). The general
-- diffusion tests are listed because the general-stencil hyper DG advance is not
-- implemented on the device (the updater asserts there), not because of a timeout. The SR Euler
-- fluid has no device version (the app rejects it on the GPU), nor have the GR Euler fluids.
return {
   ignore = {
      tests = {
      },
      gpu = {
         "rt_dg_diffusion_gen_3x",
         "rt_dg_diffusion_gen_2x",
         "rt_dg_sr_euler_blast_2_1x",
         "rt_dg_sr_euler_blast_interaction_1x",
         "rt_dg_sr_euler_kh_2x",
         "rt_dg_sr_euler_mb_p1_1x",
         "rt_dg_sr_euler_mb_p2_1x",
         "rt_dg_sr_euler_riem_2x",
         "rt_dg_sr_euler_riem_hll_2x",
         "rt_dg_sr_euler_riem_lax_2x",
         "rt_dg_sr_euler_shock_heating_1x",
         "rt_dg_sr_euler_shock_reflection_1x",
         "rt_dg_sr_euler_sodshock_1x",
         "rt_dg_sr_euler_sodshock_rc_1x",
         "rt_dg_sr_euler_sodshock_synge_1v_1x",
         "rt_dg_sr_euler_sodshock_synge_2v_1x",
         "rt_dg_sr_euler_sodshock_synge_3v_1x",
         "rt_dg_sr_euler_sodshock_synge_3v_posmap_1x",
         "rt_dg_sr_euler_wutang_extreme_1x",
         "rt_dg_gr_euler_ks_atmosphere_1x",
         "rt_dg_gr_euler_ks_atmosphere_tetrad_1x",
         "rt_dg_gr_euler_ks_inflow_1x",
         "rt_dg_gr_euler_ks_inflow_tetrad_1x",
         "rt_dg_gr_euler_sound_wave_1x",
         "rt_dg_gr_euler_sound_wave_tetrad_1x",
         "rt_dg_gr_ultra_rel_euler_ks_atmosphere_1x",
         "rt_dg_gr_ultra_rel_euler_ks_atmosphere_tetrad_1x",
         "rt_dg_gr_ultra_rel_euler_ks_inflow_1x",
         "rt_dg_gr_ultra_rel_euler_ks_inflow_tetrad_1x",
         "rt_dg_gr_ultra_rel_euler_sound_wave_1x",
         "rt_dg_gr_ultra_rel_euler_sound_wave_tetrad_1x",
      },
   },
   moat = {
      "rt_vlasov_landau_damping_1x1v", "rt_vlasov_twostream_1x1v",
      "rt_vlasov_es_shock_1x1v", "rt_vlasov_bgk_relax_1x1v",
      "rt_pkpm_landau_damping_lbo_1x", "rt_pkpm_em_advect_1x",
      "rt_pkpm_neut_lbo_sodshock_1x", "rt_pkpm_travel_pulse_lbo_1x",
   },
   parallel = {
      { name = "rt_vlasov_twostream_1x1v", cuts = { 4 } },
      { name = "rt_vlasov_weibel_2x2v", cuts = { 2, 2 } },
      { name = "rt_pkpm_travel_pulse_lbo_2x", cuts = { 2, 2 } },
   },
}
