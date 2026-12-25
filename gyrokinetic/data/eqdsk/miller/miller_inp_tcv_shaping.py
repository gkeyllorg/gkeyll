"""TCV surfaces with kappa and delta varying linearly with minor radius; they match
miller_inp_tcv.py at the LCFS. rt_gk_tcv_iwl_adapt_source_num_shaping_3x2v_p1.c uses
Grad-Shafranov profiles instead."""
import math

Rmajor_axis, Rmajor_LCFS, a_shift = 0.8867856264, 1.0870056099999, 0.5
offset = Rmajor_LCFS-Rmajor_axis
a = 2*offset/(1+math.sqrt(1-2*a_shift*offset/Rmajor_axis))


def kappa(r):
  # Elongation: 1.2 at the magnetic axis and 1.4 at the LCFS (r=a).
  return 1.4+0.2/a*(r-a)


def delta(r):
  # Triangularity: 0 at the magnetic axis and -0.38 at the LCFS (r=a).
  return -0.38-0.38/a*(r-a)


geometry = dict(Rmajor_axis=Rmajor_axis, Zvert_axis=0.1414361745, bmag_axis=-1.4,
                Rmajor_LCFS=Rmajor_LCFS, kappa=kappa, delta=delta, a_shift=a_shift)


def R_omp(r):
  # Map minor radius r [m] to outboard midplane major radius [m],
  # including the quadratic Shafranov shift of the flux-surface center.
  return Rmajor_axis-a_shift*r*r/(2*Rmajor_axis)+r


Rmajor_omp_bounds = (R_omp(a-0.04), R_omp(a+0.08))


def q(R_omp):
  # Safety factor as a function of outboard major radius [m].
  # Negative COCOS 3 q preserves the original CW toroidal / CCW poloidal fields.
  return -(((497.3420166252413*R_omp-1408.736172826569)*R_omp
          + 1331.4134861681464)*R_omp-419.00692601227627)
