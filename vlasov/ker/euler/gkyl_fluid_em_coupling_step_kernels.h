#pragma once 
#include <math.h> 
#include <stdbool.h> 
#include <gkyl_fluid_em_coupling_coll_node.h> 
#include <gkyl_fluid_em_coupling_kernels.h> 
#include <gkyl_fluid_em_coupling_sr_node.h> 
#include <gkyl_util.h> 
EXTERN_C_BEG 

GKYL_CU_DH void fluid_em_coupling_step_1x_ser_p1(int num_species, const double *mass,
  const double *cv, const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt_old,
  double dt_new, bool is_sync, const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em,
  const double *app_current, const double *curl_current, const double *sigma, const double *jacob,
  const double *jacob_em, int num_pairs, const int (*pair)[2], const double *const *coef,
  const double *const *fric, const double *const *force, const double *const *share_old,
  double *const *avg, double *const *proj, double *rep, double *wshare,
  double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double* GKYL_RESTRICT em); 

GKYL_CU_DH void fluid_em_coupling_blend_1x_ser_p1(int num_species, const int ncomp[GKYL_MAX_SPECIES],
  const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], const double *jacob, double w,
  const double *const *fluid_old, double *const *fluid, const double *em_old, double *em); 

GKYL_CU_DH void fluid_em_coupling_step_2x_ser_p1(int num_species, const double *mass,
  const double *cv, const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt_old,
  double dt_new, bool is_sync, const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em,
  const double *app_current, const double *curl_current, const double *sigma, const double *jacob,
  const double *jacob_em, int num_pairs, const int (*pair)[2], const double *const *coef,
  const double *const *fric, const double *const *force, const double *const *share_old,
  double *const *avg, double *const *proj, double *rep, double *wshare,
  double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double* GKYL_RESTRICT em); 

GKYL_CU_DH void fluid_em_coupling_blend_2x_ser_p1(int num_species, const int ncomp[GKYL_MAX_SPECIES],
  const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], const double *jacob, double w,
  const double *const *fluid_old, double *const *fluid, const double *em_old, double *em); 

GKYL_CU_DH void fluid_em_coupling_step_3x_ser_p1(int num_species, const double *mass,
  const double *cv, const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt_old,
  double dt_new, bool is_sync, const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em,
  const double *app_current, const double *curl_current, const double *sigma, const double *jacob,
  const double *jacob_em, int num_pairs, const int (*pair)[2], const double *const *coef,
  const double *const *fric, const double *const *force, const double *const *share_old,
  double *const *avg, double *const *proj, double *rep, double *wshare,
  double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double* GKYL_RESTRICT em); 

GKYL_CU_DH void fluid_em_coupling_blend_3x_ser_p1(int num_species, const int ncomp[GKYL_MAX_SPECIES],
  const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], const double *jacob, double w,
  const double *const *fluid_old, double *const *fluid, const double *em_old, double *em); 

EXTERN_C_END 
