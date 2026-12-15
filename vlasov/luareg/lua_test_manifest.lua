-- Tests skipped by the Lua regression suite.
-- Remove an entry manually to re-enable the test.
-- gpu: Lua tests whose GPU variant does not run (CPU variant still runs). The general
-- diffusion tests are listed because the general-stencil hyper DG advance is not
-- implemented on the device (the updater asserts there), not because of a timeout. The GR Euler
-- and the isothermal Euler fluids have no device version (the app rejects them on the GPU).
return {
   ignore = {
      tests = {
      },
      gpu = {
         "rt_dg_diffusion_gen_2x_ser_p1",
         "rt_dg_diffusion_gen_2x_ser_p2",
         "rt_dg_diffusion_gen_2x_ser_p3",
         "rt_dg_diffusion_gen_2x_tensor_p2",
         "rt_dg_diffusion_gen_2x_tensor_p3",
         "rt_dg_diffusion_gen_3x_ser_p1",
         "rt_dg_diffusion_gen_3x_ser_p2",
         "rt_dg_gr_euler_kerr_accretion_2x_ser_p1",
         "rt_dg_gr_euler_kerr_accretion_tetrad_2x_ser_p1",
         "rt_dg_gr_euler_ks_atmosphere_1x_ser_p1",
         "rt_dg_gr_euler_ks_atmosphere_tetrad_1x_ser_p1",
         "rt_dg_gr_euler_ks_inflow_1x_ser_p1",
         "rt_dg_gr_euler_ks_inflow_limited_1x_ser_p1",
         "rt_dg_gr_euler_ks_inflow_limited_tetrad_1x_ser_p1",
         "rt_dg_gr_euler_ks_inflow_tetrad_1x_ser_p1",
         "rt_dg_gr_euler_sound_wave_1x_ser_p1",
         "rt_dg_gr_euler_sound_wave_tetrad_1x_ser_p1",
         "rt_dg_gr_euler_sph_michel_1x_ser_p1",
         "rt_dg_gr_euler_sph_michel_2x_ser_p1",
         "rt_dg_gr_euler_sph_michel_tetrad_1x_ser_p1",
         "rt_dg_gr_euler_sph_michel_tetrad_2x_ser_p1",
         "rt_dg_gr_ultra_rel_euler_kerr_accretion_2x_ser_p1",
         "rt_dg_gr_ultra_rel_euler_kerr_accretion_tetrad_2x_ser_p1",
         "rt_dg_gr_ultra_rel_euler_ks_atmosphere_1x_ser_p1",
         "rt_dg_gr_ultra_rel_euler_ks_atmosphere_tetrad_1x_ser_p1",
         "rt_dg_gr_ultra_rel_euler_ks_inflow_1x_ser_p1",
         "rt_dg_gr_ultra_rel_euler_ks_inflow_tetrad_1x_ser_p1",
         "rt_dg_gr_ultra_rel_euler_sound_wave_1x_ser_p1",
         "rt_dg_gr_ultra_rel_euler_sound_wave_tetrad_1x_ser_p1",
         "rt_dg_gr_ultra_rel_euler_sph_michel_1x_ser_p1",
         "rt_dg_gr_ultra_rel_euler_sph_michel_2x_ser_p1",
         "rt_dg_gr_ultra_rel_euler_sph_michel_tetrad_1x_ser_p1",
         "rt_dg_gr_ultra_rel_euler_sph_michel_tetrad_2x_ser_p1",
         "rt_dg_iso_euler_sodshock_1x_ser_p1",
         "rt_dg_iso_euler_sodshock_lax_1x_ser_p1",
         "rt_dg_iso_euler_wavy_free_stream_2x_ser_p1",
         "rt_dg_iso_gem_2x_ser_p1",
         "rt_vlasov_hybrid_es_shock_iso_1x1v_tensor_p1",
         "rt_vlasov_hybrid_ion_acoustic_iso_1x1v_tensor_p1",
         "rt_vlasov_hybrid_poisson_sheath_iso_1x1v_tensor_p1",
      },
   },
   moat = {
      "rt_vlasov_landau_damping_1x1v_ser_p2", "rt_vlasov_twostream_1x1v_ser_p2",
      "rt_vlasov_es_shock_1x1v_ser_p2", "rt_vlasov_bgk_relax_1x1v_ser_p2",
      "rt_pkpm_landau_damping_lbo_1x", "rt_pkpm_em_advect_1x",
      "rt_pkpm_neut_lbo_sodshock_1x", "rt_pkpm_travel_pulse_lbo_1x",
   },
   parallel = {},
}
