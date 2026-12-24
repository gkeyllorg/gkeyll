#pragma once 
#include <math.h> 
#include <stdbool.h> 
#include <gkyl_fluid_em_coupling_kernels.h> 
#include <gkyl_fluid_em_coupling_sr_node.h> 
#include <gkyl_util.h> 
EXTERN_C_BEG 

GKYL_CU_DH int fluid_em_coupling_sr_coll_1x_ser_p1(int num_species, const double mass[GKYL_MAX_SPECIES],
  const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt,
  double dt_share, const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em, const double *app_current,
  const double *curl_current, const double *sigma, const double *jacob, const double *jacob_em,
  int num_pairs, const int (*pair)[2], const double *const *coef, const double *const *force,
  double *const *share, double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double* GKYL_RESTRICT em); 

GKYL_CU_DH int fluid_em_coupling_sr_coll_step_1x_ser_p1(int num_species, const double mass[GKYL_MAX_SPECIES],
  const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt_old,
  double dt_new, bool is_sync, const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em,
  const double *app_current, const double *curl_current, const double *sigma, const double *jacob,
  const double *jacob_em, int num_pairs, const int (*pair)[2], const double *const *coef,
  const double *const *force, const double *const *share_old, double *const *proj, double *rep,
  double *wshare, double *em_mean, double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES],
  double* GKYL_RESTRICT em); 

GKYL_CU_DH int fluid_em_coupling_sr_coll_2x_ser_p1(int num_species, const double mass[GKYL_MAX_SPECIES],
  const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt,
  double dt_share, const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em, const double *app_current,
  const double *curl_current, const double *sigma, const double *jacob, const double *jacob_em,
  int num_pairs, const int (*pair)[2], const double *const *coef, const double *const *force,
  double *const *share, double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double* GKYL_RESTRICT em); 

GKYL_CU_DH int fluid_em_coupling_sr_coll_step_2x_ser_p1(int num_species, const double mass[GKYL_MAX_SPECIES],
  const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt_old,
  double dt_new, bool is_sync, const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em,
  const double *app_current, const double *curl_current, const double *sigma, const double *jacob,
  const double *jacob_em, int num_pairs, const int (*pair)[2], const double *const *coef,
  const double *const *force, const double *const *share_old, double *const *proj, double *rep,
  double *wshare, double *em_mean, double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES],
  double* GKYL_RESTRICT em); 

GKYL_CU_DH int fluid_em_coupling_sr_coll_3x_ser_p1(int num_species, const double mass[GKYL_MAX_SPECIES],
  const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt,
  double dt_share, const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em, const double *app_current,
  const double *curl_current, const double *sigma, const double *jacob, const double *jacob_em,
  int num_pairs, const int (*pair)[2], const double *const *coef, const double *const *force,
  double *const *share, double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double* GKYL_RESTRICT em); 

GKYL_CU_DH int fluid_em_coupling_sr_coll_step_3x_ser_p1(int num_species, const double mass[GKYL_MAX_SPECIES],
  const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt_old,
  double dt_new, bool is_sync, const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em,
  const double *app_current, const double *curl_current, const double *sigma, const double *jacob,
  const double *jacob_em, int num_pairs, const int (*pair)[2], const double *const *coef,
  const double *const *force, const double *const *share_old, double *const *proj, double *rep,
  double *wshare, double *em_mean, double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES],
  double* GKYL_RESTRICT em); 

EXTERN_C_END 
