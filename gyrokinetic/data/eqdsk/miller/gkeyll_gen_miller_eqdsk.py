#!/usr/bin/env python3
"""Generate a synthetic Miller GEQDSK from a Python equilibrium input file.

See README.md and doc/notes/miller_eq/gkeyll_gen_miller_eqdsk.tex. All lengths are
meters, bmag_axis is the signed toroidal field in tesla, and psi is poloidal flux / (2*pi).
"""

import argparse
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys
import tempfile
from typing import Callable, Union

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.spatial import cKDTree

# Finite-difference offset for radial derivatives of the shaping profiles, relative to r.
DIFF_FRAC = 1e-5
# Constant value, or NumPy-vectorized profile of the Miller minor radius r [m].
Profile = Union[float, Callable]


@dataclass(frozen=True)
class MillerShape:
  """Shaping parameters at given radii; rd* are r-weighted radial derivatives r*d/dr."""

  kappa: np.ndarray
  eta: np.ndarray  # arcsin(delta).
  a_shift: np.ndarray
  rdkappa: np.ndarray
  rdeta: np.ndarray
  rda_shift: np.ndarray


@dataclass(frozen=True)
class MillerGeometry:
  """Describe a family of axisymmetric Miller flux surfaces and its toroidal field.

  Rmajor_axis and Zvert_axis locate the magnetic axis [m]; bmag_axis is the toroidal field
  there [T], signed in the cylindrical toroidal direction. Rmajor_LCFS specifies the LCFS by its outboard midplane major radius [m].
  The dimensionless elongation kappa, triangularity delta, and a_shift are each
  a constant or a smooth, NumPy-vectorized function of minor radius r. a_shift sets
  the radial displacement of each surface center:
  R_center(r) = Rmajor_axis - a_shift(r)*r**2/(2*Rmajor_axis).

  Surfaces are labeled by minor radius r [m] and poloidal angle theta
  [rad], with theta=0 at the outboard midplane. Methods evaluate R(r,theta),
  Z(r,theta), their derivatives, the Jacobian factor, and conversions between
  r and outboard major radius. The toroidal field is B_phi=Rmajor_axis*bmag_axis/R.
  MillerEquilibrium combines this immutable geometry with a q profile to
  construct the poloidal flux and magnetic field.
  """

  Rmajor_axis: float
  bmag_axis: float
  Rmajor_LCFS: float
  Zvert_axis: float = 0.0
  kappa: Profile = 1.0
  delta: Profile = 0.0
  a_shift: Profile = 0.0

  def __post_init__(self):
    """Validate geometry parameters and the increasing outboard LCFS branch."""
    if not all(np.isfinite(v) for v in asdict(self).values() if not callable(v)):
      raise ValueError("all geometry parameters must be finite")
    if self.Rmajor_axis <= 0 or self.bmag_axis == 0:
      raise ValueError("Rmajor_axis must be positive; bmag_axis must be nonzero")
    if self.Rmajor_LCFS <= self.Rmajor_axis:
      raise ValueError("require Rmajor_LCFS > Rmajor_axis")
    # Profiles are checked through the guard surface by MillerEquilibrium.
    self._shape_values(np.array([0.0, float(self.r_at_R_omp(self.Rmajor_LCFS))]))

  @staticmethod
  def _profile(value, r):
    """Evaluate a constant or callable shaping parameter on an array of radii."""
    return np.broadcast_to(np.asarray(value(r) if callable(value) else value, dtype=float), r.shape)

  def _shape_values(self, r):
    """Return kappa, arcsin(delta), and a_shift at radii r, rejecting invalid values."""
    kappa, delta, a_shift = (self._profile(v, r) for v in (self.kappa, self.delta, self.a_shift))
    if not (np.all(np.isfinite(kappa)) and np.all(np.isfinite(delta)) and np.all(np.isfinite(a_shift))
            and np.all(kappa > 0) and np.all(np.abs(delta) < 1)):
      raise ValueError("shaping must be finite, with kappa > 0 and abs(delta) < 1")
    return kappa, np.arcsin(delta), a_shift

  def shape_at_r(self, r, r_max=math.inf):
    """Evaluate the shaping parameters and their radial derivatives.

    Derivatives use second-order differences, central in the interior and
    one-sided at the outer radius r_max of the radial coverage. Beyond r_max the
    shape is frozen, so profiles are never extrapolated.
    """
    r = np.asarray(r, dtype=float)
    frozen = r > r_max*(1 + 4*np.finfo(float).eps)
    r = np.minimum(r, r_max)
    one_sided = r*(1 + DIFF_FRAC) > r_max
    values = self._shape_values(r)
    if not any(callable(v) for v in (self.kappa, self.delta, self.a_shift)):
      return MillerShape(*values, *(np.zeros(r.shape),)*3)
    near = self._shape_values(r*(1 - DIFF_FRAC))
    far = self._shape_values(r*np.where(one_sided, 1 - 2*DIFF_FRAC, 1 + DIFF_FRAC))
    derivatives = (np.where(frozen, 0, np.where(one_sided, 4*(f0-f1)-(f0-f2), f2-f1)/(2*DIFF_FRAC))
                   for f0, f1, f2 in zip(values, near, far))
    return MillerShape(*values, *derivatives)

  @property
  def F(self):
    """Return the constant toroidal field function F = R*B_phi [T m]."""
    return self.Rmajor_axis * self.bmag_axis

  def R_omp_at_r(self, r):
    """Map minor radius r to outboard midplane major radius [m]."""
    r = np.asarray(r, dtype=float)
    return self.Rmajor_axis - self._profile(self.a_shift, r)*r*r / (2*self.Rmajor_axis) + r

  def _omp_slope(self, r):
    """Return dR_omp/dr, evaluating only the shift profile at radii up to r."""
    a0, a1, a2 = (float(self._profile(self.a_shift, np.asarray(r*factor)))
                  for factor in (1, 1-DIFF_FRAC, 1-2*DIFF_FRAC))
    return 1 - (a0 + (4*(a0-a1)-(a0-a2))/(4*DIFF_FRAC))*r/self.Rmajor_axis

  def _r_at_R_omp_profile(self, R_omp):
    """Invert the increasing outboard branch for one radius and a callable a_shift."""
    offset = float(R_omp) - self.Rmajor_axis
    if not math.isfinite(offset) or offset < 0:
      raise ValueError("R_omp must lie on the increasing branch above Rmajor_axis")
    if offset == 0:
      return 0.0
    # March outwards and stop at the first crossing, approaching a fold by halving the step.
    lower, step = 0.0, offset/32
    for _ in range(2048):
      upper = lower + step
      if upper <= lower:
        break
      slope, R_upper = self._omp_slope(upper), float(self.R_omp_at_r(upper))
      if not (math.isfinite(slope) and math.isfinite(R_upper) and slope > 0):
        step *= 0.5
      elif R_upper >= R_omp:
        return brentq(lambda r: float(self.R_omp_at_r(r))-R_omp, lower, upper,
                      xtol=1e-15*offset, rtol=1e-15)
      else:
        lower = upper
    raise ValueError("R_omp must lie on the increasing branch above Rmajor_axis")

  def r_at_R_omp(self, R_omp):
    """Invert the increasing outboard branch, stably also at zero shift."""
    if callable(self.a_shift):
      return np.vectorize(self._r_at_R_omp_profile, otypes=[float])(R_omp)[()]
    offset = np.asarray(R_omp) - self.Rmajor_axis
    disc = 1 - 2*self.a_shift*offset/self.Rmajor_axis
    if np.any(~np.isfinite(offset)) or np.any(offset < 0) or np.any(disc <= 0):
      raise ValueError("R_omp must lie on the increasing branch above Rmajor_axis")
    return 2*offset / (1 + np.sqrt(disc))

  def RZ_at_rtheta(self, r, theta, r_max=math.inf):
    """Return cylindrical R,Z [m] at minor radius r and poloidal angle theta."""
    r, theta = np.asarray(r, dtype=float), np.asarray(theta)
    kappa, eta, a_shift = self._shape_values(np.minimum(r, r_max))
    return (self.Rmajor_axis - a_shift*r*r/(2*self.Rmajor_axis) + r*np.cos(theta + eta*np.sin(theta)),
            self.Zvert_axis + kappa*r*np.sin(theta))

  def RZ_derivatives_at_rtheta(self, r, theta, r_max=math.inf):
    """Return R_r, R_theta, Z_r, Z_theta; arrays broadcast normally."""
    r, theta = np.asarray(r, dtype=float), np.asarray(theta)
    shape = self.shape_at_r(r, r_max)
    angle = theta + shape.eta*np.sin(theta)
    return (np.cos(angle) - (shape.a_shift + 0.5*shape.rda_shift)*r/self.Rmajor_axis
            - shape.rdeta*np.sin(theta)*np.sin(angle),
            -r*(1 + shape.eta*np.cos(theta))*np.sin(angle),
            (shape.kappa + shape.rdkappa)*np.sin(theta), shape.kappa*r*np.cos(theta))

  def RZdet_over_r(self, r, theta, r_max=math.inf, shape=None):
    """(R_r Z_theta - R_theta Z_r)/r, including its regular axis limit."""
    if shape is None:
      shape = self.shape_at_r(r, r_max)
    sint, cost = np.sin(theta), np.cos(theta)
    angle = theta + shape.eta*sint
    sina = np.sin(angle)
    R_r = (np.cos(angle) - (shape.a_shift + 0.5*shape.rda_shift)*r/self.Rmajor_axis
           - shape.rdeta*sint*sina)
    return shape.kappa*R_r*cost + (shape.kappa + shape.rdkappa)*(1 + shape.eta*cost)*sina*sint


def load_input(filename):
  """Execute a Python input and return geometry, scalar q, bounds, provenance."""
  path = Path(filename).resolve()
  try:
    namespace = runpy.run_path(str(path))
    geometry = MillerGeometry(**namespace["geometry"])
    q = namespace["q"]
    if not callable(q):
      raise ValueError("q must be callable as q(R_omp)")
    bounds = namespace.get("Rmajor_omp_bounds")
    if bounds is not None:
      bounds = tuple(float(v) for v in bounds)
    source = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return geometry, q, bounds, source
  except Exception as exc:
    raise ValueError(f"{path}: {exc}") from exc


class MillerEquilibrium:
  """Physical flux table plus explicit exterior continuation.

  q is a scalar callback q(R_omp). Rmajor_omp_bounds labels optional simulation
  surfaces; the physical construction always includes the axis and LCFS.
  """

  def __init__(self, geometry, q, Rmajor_omp_bounds=None, *, rtol=1e-10, guard_fraction=0.05):
    """Validate inputs, choose the physical guard, and construct the radial flux table."""
    self.geometry, self.q = geometry, q
    if not callable(q):
      raise ValueError("q must be callable")
    if not np.isfinite(rtol) or not 1e-13 <= rtol <= 1e-3:
      raise ValueError("rtol must be between 1e-13 and 1e-3")
    if not np.isfinite(guard_fraction) or guard_fraction <= 0:
      raise ValueError("guard_fraction must be finite and positive")
    self.rtol, self.guard_fraction = rtol, guard_fraction
    self.a = float(geometry.r_at_R_omp(geometry.Rmajor_LCFS))
    self.bounds = None
    self.rminor_required = self.a
    if Rmajor_omp_bounds is not None:
      bounds = np.asarray(Rmajor_omp_bounds, dtype=float)
      if bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or bounds[0] >= bounds[1]:
        raise ValueError("Rmajor_omp_bounds must contain two finite increasing radii")
      r_bounds = geometry.r_at_R_omp(bounds)
      self.bounds = tuple(bounds)
      self.rminor_required = max(self.a, float(r_bounds[1]))
    self.rminor_guard = self.rminor_required*(1 + guard_fraction)
    self.s_guard = self.rminor_guard**2
    self._validate_surfaces()
    self._build_flux_table()
    self.psi_boundary = float(self.psi_at_r(self.a))

  def q_at_r(self, r):
    """Evaluate q at minor radius r and require a finite positive value."""
    R_omp = float(self.geometry.R_omp_at_r(r))
    try:
      value = float(self.q(R_omp))
    except Exception as exc:
      raise ValueError(f"q failed at R_omp={R_omp:.16g}: {exc}") from exc
    if not math.isfinite(value) or value <= 0:
      raise ValueError(f"q must be finite and positive at R_omp={R_omp:.16g}; got {value}")
    return value

  def _validate_surfaces(self):
    """Check sampled surfaces for folds, positive R, and valid q through the guard."""
    g = self.geometry
    theta = np.linspace(0, 2*np.pi, 1025)
    for radius in np.linspace(0, self.rminor_guard, 257):
      R, _ = g.RZ_at_rtheta(radius, theta)
      det = g.RZdet_over_r(radius, theta, self.rminor_guard)
      if np.min(R) <= 0 or np.min(det) <= 0:
        raise ValueError(f"surfaces cross R=0 or fold at minor radius r={radius:.16g}")
      self.q_at_r(radius)

  def _flux_derivative(self, s):
    """Direct quadrature for dpsi/ds; independent of the radial interpolant."""
    g, radius = self.geometry, math.sqrt(s)
    shape = g.shape_at_r(radius, self.rminor_guard)
    kappa, eta, a_shift, rdkappa, rdeta, rda_shift = (float(value) for value in vars(shape).values())
    center = g.Rmajor_axis - a_shift*s/(2*g.Rmajor_axis)
    shift_rate = (a_shift + 0.5*rda_shift)*radius/g.Rmajor_axis

    def integrand(theta):
      """Return the dimensionless poloidal integrand for the flux derivative."""
      sint, cost = math.sin(theta), math.cos(theta)
      angle = theta + eta*sint
      cosa, sina = math.cos(angle), math.sin(angle)
      R = center + radius*cosa
      det = (kappa*(cosa - shift_rate - rdeta*sint*sina)*cost
             + (kappa + rdkappa)*(1 + eta*cost)*sina*sint)
      return det*g.Rmajor_axis/R  # Dimensionless; finite at the axis.

    integral, error = quad(integrand, 0, 2*math.pi, epsabs=self.rtol*0.05,
                           epsrel=self.rtol*0.05, limit=200)
    if error > self.rtol*max(1, abs(integral)):
      raise ValueError(f"poloidal quadrature did not converge at r={radius:.16g}")
    value = abs(g.F)*integral/(4*math.pi*g.Rmajor_axis*self.q_at_r(radius))
    if not math.isfinite(value) or value <= 0:
      raise ValueError("flux derivative must be finite and positive")
    return value

  def _build_flux_table(self):
    """Adaptively tabulate dpsi/ds for s=r^2 and integrate its PCHIP interpolant."""
    # Triangular surfaces can produce sqrt(s) terms at the axis. Cluster
    # initial samples there and cache unchanged midpoint quadratures.
    evaluate = lru_cache(maxsize=None)(self._flux_derivative)
    nodes = self.s_guard*np.linspace(0, 1, 65)**4
    values = np.array([evaluate(s) for s in nodes])
    for _ in range(120):
      derivative = PchipInterpolator(nodes, values, extrapolate=False)
      mids = (nodes[:-1]+nodes[1:])/2
      exact = np.array([evaluate(s) for s in mids])
      scale = np.maximum(np.abs(exact), np.max(values)*1e-8)
      errors = np.abs(derivative(mids)-exact)/scale
      bad = errors > self.rtol
      if not np.any(bad):
        self.s_nodes, self.g_nodes = nodes, values
        self._derivative = derivative
        self._integral = derivative.antiderivative()
        self.radial_error = float(np.max(errors))
        self.psi_guard = float(self._integral(self.s_guard))
        return
      if len(nodes)+np.count_nonzero(bad) > 262145:
        break
      order = np.argsort(np.concatenate((nodes, mids[bad])))
      nodes = np.concatenate((nodes, mids[bad]))[order]
      values = np.concatenate((values, exact[bad]))[order]
    raise ValueError(f"radial flux interpolation did not converge ({len(nodes)} nodes, "
                     f"relative error {np.max(errors):.3g}); check q smoothness or rtol")

  def psi_at_r(self, r):
    """Flux at minor radius, including the documented linear-in-r² exterior."""
    radius = np.asarray(r)
    if np.any(~np.isfinite(radius)) or np.any(radius < 0):
      raise ValueError("Minor radius must be finite and nonnegative")
    s = radius**2
    return self._integral(np.minimum(s, self.s_guard)) + self.g_nodes[-1]*np.maximum(s-self.s_guard, 0)

  def dpsidr_at_r(self, r):
    """Return the radial flux derivative, including the exterior continuation."""
    radius = np.asarray(r)
    return 2*radius*self._derivative(np.minimum(radius**2, self.s_guard))

  def r_at_psi(self, psi):
    """Invert physical flux; do not silently return a background surface."""
    value = float(psi)
    if not math.isfinite(value) or not 0 <= value <= self.psi_guard:
      raise ValueError("psi is outside the physical axis-to-guard interval")
    s = brentq(lambda s: float(self._integral(s))-value, 0, self.s_guard,
               xtol=self.s_guard*1e-14, rtol=1e-14)
    return math.sqrt(s)

  def fs_coords_at_R_omp(self, R_omp):
    """Return r, psi, normalized flux radius, and q for a physical R_omp surface."""
    radius = float(self.geometry.r_at_R_omp(R_omp))
    if radius > self.rminor_guard:
      raise ValueError("R_omp exceeds the physical guard surface")
    flux = float(self.psi_at_r(radius))
    kappa, eta, a_shift = self.geometry._shape_values(np.asarray(radius))
    return {"R_omp": float(R_omp), "r": radius, "psi": flux,
            "rho_psi": math.sqrt(flux/self.psi_boundary), "q": self.q_at_r(radius),
            "kappa": float(kappa), "delta": math.sin(eta), "a_shift": float(a_shift)}

  def _uv_at_RZ(self, r, R, Z):
    """Return u=r*cos(theta), v=r*sin(theta) of points for the surfaces r.

    A point lies on surface r if hypot(u,v)=r and inside it if hypot(u,v)<r.
    Points above or below the surface (|v|>r) return u=0.
    """
    g = self.geometry
    kappa, eta, a_shift = g._shape_values(np.minimum(r, self.rminor_guard))
    v = (Z - g.Zvert_axis)/kappa
    ratio = np.divide(v, r, out=np.zeros_like(v), where=r > 0)
    reached = np.abs(ratio) <= 1
    beta = np.where(reached, eta*ratio, 0)
    center = g.Rmajor_axis - a_shift*r*r/(2*g.Rmajor_axis)
    return np.where(reached, (R - center + v*np.sin(beta))/np.cos(beta), 0), v

  def rtheta_at_RZ(self, R, Z):
    """Return r, theta by vectorized bracketed bisection in the surface label r."""
    R, Z = np.broadcast_arrays(np.asarray(R, dtype=float), np.asarray(Z, dtype=float))
    if np.any(~np.isfinite(R)) or np.any(~np.isfinite(Z)) or np.any(R <= 0):
      raise ValueError("R,Z must be finite and R positive")
    g = self.geometry

    def outside(r):
      """Whether each point lies outside its surface r."""
      return np.hypot(*self._uv_at_RZ(r, R, Z)) > r

    # Certified surfaces are nested, so the guard separates the two bracket searches.
    # Beyond it, the shape is frozen at its guard value and surfaces are marched outwards.
    guard = np.full(R.shape, self.rminor_guard)
    beyond = outside(guard)
    lo, hi = np.where(beyond, guard, 0), guard.copy()
    edge = g.shape_at_r(self.rminor_guard)
    for _ in range(128):
      needs = beyond & outside(hi)
      if not np.any(needs):
        break
      lo, hi = np.where(needs, hi, lo), np.where(needs, 1.05*hi, hi)
      if np.any(np.abs(edge.a_shift)*hi[needs]/g.Rmajor_axis >= 1):
        raise ValueError("R–Z rectangle reaches a folded inverse branch; reduce its bounds")
    else:
      raise ValueError("cannot bracket R–Z inverse; reduce the rectangular bounds")
    for _ in range(54):
      mid = (lo+hi)/2
      left = outside(mid)
      lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    radius = hi
    u, v = self._uv_at_RZ(radius, R, Z)
    theta = np.arctan2(v, u)
    forward_R, forward_Z = g.RZ_at_rtheta(radius, theta, self.rminor_guard)
    residual = np.hypot(forward_R-R, forward_Z-Z)
    if np.any(residual > g.Rmajor_axis*1e-11):
      index = np.unravel_index(np.argmax(residual), R.shape)
      raise ValueError(f"R–Z inverse failed at ({R[index]}, {Z[index]})")
    return radius, theta

  def Bfield_at_rtheta(self, r, theta):
    """Return cylindrical (B_R, B_Z, B_phi), with B_p tangent to +theta."""
    R, _ = self.geometry.RZ_at_rtheta(r, theta)
    _, Rt, _, Zt = self.geometry.RZ_derivatives_at_rtheta(r, theta, self.rminor_guard)
    det = np.asarray(r)*self.geometry.RZdet_over_r(r, theta, self.rminor_guard)
    factor = np.divide(self.dpsidr_at_r(r), R*det, out=np.zeros_like(R), where=det != 0)
    return factor*Rt, factor*Zt, self.geometry.F/R


def sample_eqdsk(equilibrium, nr=257, nz=257, RmajorZvert_bounds=None):
  """Sample psi on a rectangular mesh and validate the certified surfaces."""
  if any(not isinstance(n, (int, np.integer)) or n < 5 or n % 2 == 0 or n > 999 for n in (nr, nz)):
    raise ValueError("nr and nz must be odd integers between 5 and 999")
  eq, g = equilibrium, equilibrium.geometry
  theta = np.linspace(-np.pi, np.pi, 4097)
  Rg, Zg = g.RZ_at_rtheta(eq.rminor_guard, theta)
  if RmajorZvert_bounds is None:
    rpad, zpad = 0.02*np.ptp(Rg), 0.02*np.ptp(Zg)
    RmajorZvert_bounds = (float(Rg.min()-rpad), float(Rg.max()+rpad),
                 float(Zg.min()-zpad), float(Zg.max()+zpad))
  bounds = np.asarray(RmajorZvert_bounds, dtype=float)
  if bounds.shape != (4,) or not np.all(np.isfinite(bounds)):
    raise ValueError("RmajorZvert_bounds must contain four finite values: RMIN RMAX ZMIN ZMAX")
  rmin, rmax, zmin, zmax = bounds
  if not (0 < rmin < g.Rmajor_axis < rmax and zmin < g.Zvert_axis < zmax):
    raise ValueError("R–Z bounds must have RMIN>0 and contain the magnetic axis")
  Rgrid, Zgrid = np.linspace(rmin, rmax, nr), np.linspace(zmin, zmax, nz)
  spacing = np.array([(rmax-rmin)/(nr-1), (zmax-zmin)/(nz-1)])
  guard_tree = cKDTree(np.column_stack((Rg, Zg))/spacing)
  clearance = math.inf
  for radius in (eq.a, eq.rminor_required):
    Rc, Zc = g.RZ_at_rtheta(radius, theta)
    distances, _ = guard_tree.query(np.column_stack((Rc, Zc))/spacing)
    edge = np.minimum.reduce(((Rc-rmin)/spacing[0], (rmax-Rc)/spacing[0],
                              (Zc-zmin)/spacing[1], (zmax-Zc)/spacing[1]))
    clearance = min(clearance, float(distances.min()), float(edge.min()))
  if clearance < 3:
    raise ValueError(f"only {clearance:.3g} cells of contour clearance; need 3: "
                     "increase nr/nz or guard_fraction, or enlarge R–Z bounds")
  RR, ZZ = np.meshgrid(Rgrid, Zgrid)
  radius, _ = eq.rtheta_at_RZ(RR, ZZ)
  psi = eq.psi_at_r(radius)
  if not np.all(np.isfinite(psi)):
    raise ValueError("nonfinite flux on the R–Z mesh")
  flux_nodes = np.linspace(0, eq.psi_boundary, nr)
  qpsi = np.sign(g.F)*np.array([eq.q_at_r(eq.r_at_psi(value)) for value in flux_nodes])
  boundary = np.column_stack(g.RZ_at_rtheta(eq.a, np.linspace(0, 2*np.pi, 257)))
  return {"R": Rgrid, "Z": Zgrid, "psi": psi, "qpsi": qpsi,
          "boundary": boundary, "exterior": radius > eq.rminor_guard,
          "clearance_cells": clearance}


def _write_values(stream, values):
  """Write flattened values as GEQDSK records of up to five E16.9 fields."""
  array = np.asarray(values).ravel()
  for first in range(0, len(array), 5):
    fields = [f"{float(value):16.9E}" for value in array[first:first+5]]
    if any(len(field) != 16 for field in fields):
      raise ValueError("value exceeds GEQDSK E16.9 width")
    stream.write("".join(fields)+"\n")


def _atomic_text(path, writer):
  """Write in the destination directory and replace only after successful close."""
  path = Path(path)
  temporary = None
  try:
    with tempfile.NamedTemporaryFile(mode="w", encoding="ascii", newline="\n",
                                     dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
      temporary = Path(stream.name)
      writer(stream)
    temporary.replace(path)
  finally:
    if temporary is not None:
      temporary.unlink(missing_ok=True)


def write_eqdsk(filename, equilibrium, sampled):
  """Write a deterministic GEQDSK with explicit zero pressure/current placeholders."""
  eq, g = equilibrium, equilibrium.geometry
  R, Z = sampled["R"], sampled["Z"]
  nr, nz = len(R), len(Z)

  def write(stream):
    """Serialize the GEQDSK header, profiles, flux mesh, and LCFS into the stream."""
    stream.write(f"{'GKEYLL SYNTHETIC MILLER COCOS 3':48s}{0:4d}{nr:4d}{nz:4d}\n")
    _write_values(stream, [R[-1]-R[0], Z[-1]-Z[0], g.Rmajor_axis, R[0], (Z[0]+Z[-1])/2])
    _write_values(stream, [g.Rmajor_axis, g.Zvert_axis, 0, eq.psi_boundary, g.bmag_axis])
    _write_values(stream, [0, 0, 0, g.Rmajor_axis, 0])
    _write_values(stream, [g.Zvert_axis, 0, eq.psi_boundary, 0, 0])
    for profile in (np.full(nr, g.F), np.zeros(nr), np.zeros(nr), np.zeros(nr)):
      _write_values(stream, profile)
    _write_values(stream, sampled["psi"])
    _write_values(stream, sampled["qpsi"])
    stream.write(f"{len(sampled['boundary']):5d}{0:5d}\n")
    _write_values(stream, sampled["boundary"])

  _atomic_text(filename, write)


def summary(equilibrium, sampled, source=None):
  """Build JSON metadata describing inputs, coverage, numerics, and radial conversions."""
  eq = equilibrium
  table = [eq.fs_coords_at_R_omp(eq.geometry.R_omp_at_r(radius)) for radius in np.linspace(0, eq.rminor_guard, 129)]
  geometry = {key: "profile of r; see radial_table" if callable(value) else value
              for key, value in asdict(eq.geometry).items()}
  return {"generator": "gkeyll_gen_miller_eqdsk", "geometry": geometry,
          "source": source, "psi_axis": 0.0, "psi_boundary": eq.psi_boundary,
          "guard": {"r": eq.rminor_guard, "R_omp": float(eq.geometry.R_omp_at_r(eq.rminor_guard)),
                    "psi": eq.psi_guard},
          "certified_outer_surface": eq.fs_coords_at_R_omp(eq.geometry.R_omp_at_r(eq.rminor_required)),
          "requested_bounds": None if eq.bounds is None else [eq.fs_coords_at_R_omp(R) for R in eq.bounds],
          "numerics": {"nr": len(sampled["R"]), "nz": len(sampled["Z"]), "rtol": eq.rtol,
                       "guard_fraction": eq.guard_fraction, "num_nodes_radial": len(eq.s_nodes),
                       "radial_relative_error": eq.radial_error,
                       "clearance_cells": sampled["clearance_cells"]},
          "RmajorZvert_bounds": [float(sampled[k][i]) for k, i in (("R", 0), ("R", -1), ("Z", 0), ("Z", -1))],
          "exterior_nodes": int(np.count_nonzero(sampled["exterior"])),
          "conventions": {"equilibrium_cocos": 3, "psi": "poloidal flux / (2*pi), increasing outwards; axis=0",
                          "q_argument": "outboard midplane major radius [m]",
                          "q": "positive input magnitude; signed GEQDSK q follows bmag_axis",
                          "bmag_axis": "signed toroidal field at the magnetic axis [T]",
                          "exterior": "linear in r^2 beyond guard; not physical coverage",
                          "pressure_and_current": "zero placeholders; not a Grad-Shafranov solution",
                          "limiter": "not specified"},
          "radial_table": table}


def plot_eqdsk(filename, equilibrium, sampled):
  """Save diagnostic panels showing flux contours, q(R_omp), and psi(r)."""
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  eq = equilibrium
  fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
  contour = axes[0].contour(sampled["R"], sampled["Z"], sampled["psi"], levels=20)
  axes[0].contourf(sampled["R"], sampled["Z"], sampled["exterior"].astype(float),
                   levels=[0.5, 1.5], colors=["lightgray"], alpha=0.5)
  theta = np.linspace(0, 2*np.pi, 1025)
  for radius, label, style in ((eq.a, "LCFS", "-"), (eq.rminor_guard, "guard", "--")):
    axes[0].plot(*eq.geometry.RZ_at_rtheta(radius, theta), style, label=label)
  if eq.bounds:
    for index, R in enumerate(eq.bounds):
      axes[0].plot(*eq.geometry.RZ_at_rtheta(eq.geometry.r_at_R_omp(R), theta), ":",
                   label=f"requested {'lower' if index == 0 else 'upper'}")
  axes[0].set(xlabel="R [m]", ylabel="Z [m]", aspect="equal")
  axes[0].legend(fontsize="small")
  fig.colorbar(contour, ax=axes[0], label=r"$\psi$ [Wb/rad]")
  radius = np.linspace(0, eq.rminor_guard, 513)
  axes[1].plot(eq.geometry.R_omp_at_r(radius), [eq.q_at_r(r) for r in radius])
  axes[1].set(xlabel="R_omp [m]", ylabel="q")
  axes[2].plot(radius, eq.psi_at_r(radius))
  axes[2].set(xlabel="Minor radius, r [m]", ylabel=r"$\psi$ [Wb/rad]")
  fig.savefig(filename, dpi=160)
  plt.close(fig)


def main(argv=None):
  """Parse CLI options, generate output files, and return an exit status."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("input", type=Path, help="Python file defining geometry and q(R_omp)")
  parser.add_argument("--output", type=Path,
    help="GEQDSK output path (default: <cwd>/<input-stem>.geqdsk)")
  parser.add_argument("--nr", type=int, default=257,
    help="R grid nodes; odd, 5..999 (default: %(default)s)")
  parser.add_argument("--nz", type=int, default=257,
    help="Z grid nodes; odd, 5..999 (default: %(default)s)")
  parser.add_argument("--rtol", type=float, default=1e-10,
    help="Relative tolerance for flux quadrature/interpolation (default: %(default)s)")
  parser.add_argument("--rz-bounds", dest="RmajorZvert_bounds", type=float, nargs=4, metavar=("RMIN", "RMAX", "ZMIN", "ZMAX"),
    help="Rectangular R-Z bounds in meters (default: padded guard contour)")
  parser.add_argument("--guard-fraction", type=float, default=0.05,
    help="Fractional minor-radius margin beyond required surfaces (default: %(default)s)")
  parser.add_argument("--plot", type=Path,
    help="Save diagnostic plot to this path (default: no plot)")
  args = parser.parse_args(argv)
  output = args.output or Path(args.input.stem+".geqdsk")
  try:
    geometry, q, bounds, source = load_input(args.input)
    eq = MillerEquilibrium(geometry, q, bounds, rtol=args.rtol, guard_fraction=args.guard_fraction)
    sampled = sample_eqdsk(eq, args.nr, args.nz, args.RmajorZvert_bounds)
    metadata = summary(eq, sampled, source)
    write_eqdsk(output, eq, sampled)
    _atomic_text(str(output)+".json", lambda stream: json.dump(metadata, stream, indent=2, allow_nan=False))
    if args.plot:
      plot_eqdsk(args.plot, eq, sampled)
    print(f"Wrote {output}; psi_axis=0, psi_boundary={eq.psi_boundary:.16g}")
    if eq.bounds:
      print("Requested psi bounds:", *(f"{eq.fs_coords_at_R_omp(R)['psi']:.16g}" for R in eq.bounds))
    print(f"Physical guard: R_omp={geometry.R_omp_at_r(eq.rminor_guard):.16g}; "
          f"radial interpolation error={eq.radial_error:.3g}")
    return 0
  except (ValueError, OSError, TypeError, ImportError) as exc:
    print(f"{parser.prog}: {exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
  sys.exit(main())
