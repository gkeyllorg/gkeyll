#pragma once

// Kinds and parameters of the closed-form triad geometries of the reference headers
// ctest_triad_preset_ref.h and ctest_gr_maxwell_preset_ref.h.

// Black hole of the Kerr-Schild geometries.
struct triad_preset_ctx {
  double mass_bh; // Mass of the black hole (M).
  double spin_bh; // Spin of the black hole (a = J/M).
};

enum triad_preset_type {
  TRIAD_PRESET_NONE = 0,
  TRIAD_PRESET_FLAT,
  TRIAD_PRESET_ANNULUS,
  TRIAD_PRESET_CYLINDRICAL_RZ,
  TRIAD_PRESET_SPHERICAL_RTHETA,
  TRIAD_PRESET_GR_KERR_SCHILD_RPHI,
  TRIAD_PRESET_GR_KERR_SCHILD_R,
  TRIAD_PRESET_GR_KERR_SCHILD_RTHETA,
  TRIAD_PRESET_GR_KERR_SCHILD_3V,
  TRIAD_PRESET_CART_GR_KERR_SCHILD_3V
};
