#pragma once

// Stored rate coefficients of collisions of charged species with neutrals, in SI units.
//
// The rate coefficient k [m^3/s] of a pair of a charged species s and a neutral species r is that
// of the momentum-transfer collision frequency nu_sr = n_r m_r / (m_s + m_r) k of the species s
// (m_s n_s nu_sr = m_r n_r nu_rs), as a function of the reduced temperature
// T_sr = (m_r T_s + m_s T_r) / (m_s + m_r).
//
// Schunk and Nagy, Ionospheres (2nd edition, 2009):
// - Electrons with N2, O2 and O: the fits of the collision frequency in the electron temperature
//   T_e [K] (for electrons the reduced temperature is T_e to order m_e / m_r), per neutral
//   [cm^3/s],
//     N2: 2.33e-11 (1 - 1.21e-4 T_e) T_e,
//     O2: 1.82e-10 (1 + 3.6e-2 sqrt(T_e)) sqrt(T_e),
//     O:  8.9e-11 (1 + 5.7e-4 T_e) sqrt(T_e).
// - Ions with N2, O2 and O without resonance: the polarization interaction (Maxwell molecules;
//   its equation 4.88), k = 2.21 pi sqrt(alpha q^2 / (4 pi epsilon_0 mu_sr)), which does not depend
//   on the temperature, with the neutral polarizabilities of its Table 4.1, alpha = 1.76, 1.59 and
//   0.77 (1e-30 m^3); mu_sr is the reduced mass and q the charge of the ion.
// - O+ with O and O2+ with O2: resonant charge exchange (its Table 4.5), with
//   T_r = (T_i + T_n) / 2 [K], per neutral [cm^3/s],
//     O+, O:   3.67e-11 sqrt(T_r) (1 - 0.064 log10(T_r))^2,
//     O2+, O2: 2.59e-11 sqrt(T_r) (1 - 0.073 log10(T_r))^2,
//   and the polarization interaction where it is the larger (below about 235 K and 800 K).
// The coefficients of the electron fits are as quoted from it in the literature, and those of the
// ions as quoted by Ieda, J. Geophys. Res. Space Phys. 125 (2020), doi 10.1029/2019JA027128 (its
// Tables B1 and C1, with the O2 polarizability 1.59 it identifies as the one used).

// Identifiers of the stored rate coefficients.
enum gkyl_coll_rate_data_id {
  GKYL_COLL_RATE_DATA_NONE = 0,
  GKYL_COLL_RATE_SN_ELC_N2, // Electrons with N2.
  GKYL_COLL_RATE_SN_ELC_O2, // Electrons with O2.
  GKYL_COLL_RATE_SN_ELC_O, // Electrons with O.
  GKYL_COLL_RATE_SN_ION_N2, // An ion with N2 (polarization).
  GKYL_COLL_RATE_SN_ION_O2, // An ion with O2 (polarization).
  GKYL_COLL_RATE_SN_ION_O, // An ion with O (polarization).
  GKYL_COLL_RATE_SN_OP_O, // O+ with O (resonant charge exchange, or polarization).
  GKYL_COLL_RATE_SN_O2P_O2 // O2+ with O2 (resonant charge exchange, or polarization).
};

/**
 * Evaluate a stored rate coefficient.
 *
 * @param id Which rate coefficient.
 * @param temp Reduced temperature of the pair [J].
 * @param mass_chg Mass of the charged species [kg].
 * @param charge Charge of the charged species [C].
 * @param mass_neut Mass of the neutral species [kg].
 * @return Rate coefficient k [m^3/s].
 */
double gkyl_coll_rate_data_eval(
  enum gkyl_coll_rate_data_id id, double temp, double mass_chg, double charge, double mass_neut
);

/**
 * The temperatures between which a stored rate coefficient is sampled by default: 100 K and
 * 5000 K for all of them (the electron fit of N2 decreases above 4100 K).
 *
 * @param id Which rate coefficient.
 * @param temp_lower Output: lowest temperature [J].
 * @param temp_upper Output: highest temperature [J].
 */
void gkyl_coll_rate_data_temp_range(
  enum gkyl_coll_rate_data_id id, double *temp_lower, double *temp_upper
);
