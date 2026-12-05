#include <assert.h>
#include <math.h>

#include <gkyl_coll_rate_data.h>
#include <gkyl_const.h>
#include <gkyl_util.h>

// Polarizabilities of N2, O2 and O [m^3].
static const double coll_rate_polarizability[3] = {1.76e-30, 1.59e-30, 0.77e-30};

// Rate coefficient of the polarization interaction [m^3/s].
static double
coll_rate_polarization(double alpha, double mass_chg, double charge, double mass_neut)
{
  double mu = mass_chg * mass_neut / (mass_chg + mass_neut);
  return 2.21 * M_PI * sqrt(alpha * charge * charge / (4.0 * M_PI * GKYL_EPSILON0 * mu));
}

// Rate coefficient [m^3/s] of the fit fac sqrt(T_r) (1 - log_fac log10(T_r))^2 [cm^3/s] of the
// collision frequency of an ion per neutral in resonant charge exchange.
static double
coll_rate_resonant(double fac, double log_fac, double temp_K, double mass_chg, double mass_neut)
{
  double bracket = 1.0 - log_fac * log10(temp_K);
  return 1.0e-6 * (mass_chg + mass_neut) / mass_neut * fac * sqrt(temp_K) * bracket * bracket;
}

double
gkyl_coll_rate_data_eval(
  enum gkyl_coll_rate_data_id id, double temp, double mass_chg, double charge, double mass_neut
)
{
  double temp_K = temp / GKYL_BOLTZMANN_CONSTANT;
  // nu_sr / n_r [cm^3/s] of the electron fits, to k [m^3/s]
  double elc_fac = 1.0e-6 * (mass_chg + mass_neut) / mass_neut;
  switch (id) {
    case GKYL_COLL_RATE_SN_ELC_N2:
      return elc_fac * 2.33e-11 * (1.0 - 1.21e-4 * temp_K) * temp_K;
    case GKYL_COLL_RATE_SN_ELC_O2:
      return elc_fac * 1.82e-10 * (1.0 + 3.6e-2 * sqrt(temp_K)) * sqrt(temp_K);
    case GKYL_COLL_RATE_SN_ELC_O:
      return elc_fac * 8.9e-11 * (1.0 + 5.7e-4 * temp_K) * sqrt(temp_K);
    case GKYL_COLL_RATE_SN_ION_N2:
      return coll_rate_polarization(coll_rate_polarizability[0], mass_chg, charge, mass_neut);
    case GKYL_COLL_RATE_SN_ION_O2:
      return coll_rate_polarization(coll_rate_polarizability[1], mass_chg, charge, mass_neut);
    case GKYL_COLL_RATE_SN_ION_O:
      return coll_rate_polarization(coll_rate_polarizability[2], mass_chg, charge, mass_neut);
    case GKYL_COLL_RATE_SN_OP_O:
      return fmax(
        coll_rate_polarization(coll_rate_polarizability[2], mass_chg, charge, mass_neut),
        coll_rate_resonant(3.67e-11, 0.064, temp_K, mass_chg, mass_neut)
      );
    case GKYL_COLL_RATE_SN_O2P_O2:
      return fmax(
        coll_rate_polarization(coll_rate_polarizability[1], mass_chg, charge, mass_neut),
        coll_rate_resonant(2.59e-11, 0.073, temp_K, mass_chg, mass_neut)
      );
    default:
      assert(false);
      return 0.0;
  }
}

void
gkyl_coll_rate_data_temp_range(
  enum gkyl_coll_rate_data_id id, double *temp_lower, double *temp_upper
)
{
  *temp_lower = 100.0 * GKYL_BOLTZMANN_CONSTANT;
  *temp_upper = 5000.0 * GKYL_BOLTZMANN_CONSTANT;
}
