-- Magneto-Rayleigh-Taylor instability with the DG five-moment two-fluid equations (2x, polynomial
-- order 1, the HLLC flux, the characteristic slope limiter and the Maxwell field with the implicit
-- fluid-field source step): the setup of B. Srinivasan and A. Hakim, "Role of electron inertia and
-- electron/ion finite Larmor radius effects in low-beta, magneto-Rayleigh-Taylor instability"
-- (arXiv:1809.04634) on a coarser grid, to t = 10 / Omega_ci. The DG twin of
-- moments/creg/rt_5m_rt.c, whose header gives the parameters.
--
-- Figures of merit (serendipity p1, 24 x 30 cells, 26667 steps): between t = 5 and 10 / Omega_ci
-- the modes 3 and 4 of the interface (the n_i = n_avg contour of the cell averages) grow at 0.19
-- and 0.16 Omega_ci, against 0.20 and 0.18 in the twin on 48 x 60 cells (as many values), 0.23 and
-- 0.23 in the twin on 192 x 240 cells, and the sharp-interface rates 0.28 and 0.32. The number of
-- electrons is conserved to 1.5e-12. The L1 difference of the ion density from the twin on 192 x
-- 240 cells, averaged to this grid over the middle half of the box in x, is 8.2e-3 (4.4e-3 for the
-- twin on 48 x 60 cells). These are the figures of the C input (vlasov/creg/rt_dg_5m_rt_2x.c),
-- whose phases of the perturbed modes come from the gkyl_pcg64 generator; this Lua input draws them
-- from math.random (the C and Lua inputs therefore differ in their seed spectrum): in 26667 steps
-- its modes 3 and 4 grow at 0.19 and 0.15 Omega_ci and the number of electrons is conserved to
-- 1.5e-12.

local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

pi = math.pi -- Pi.

gas_gamma = 5.0 / 3.0 -- Adiabatic index.
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_ion = 25.0 -- Ion mass.
charge_ion = 1.0 -- Ion charge.
mass_elc = 1.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.
atwood = 0.17 -- Atwood number.
g_hat = 0.09 -- Acceleration (in units of v_A Omega_ci).
B0 = 0.1 -- Magnetic field at x = 0.
beta = 0.071 -- Ion plasma beta at x = 0.
Te_over_Ti = 0.1 -- Electron temperature / ion temperature.

omega_ci = charge_ion * B0 / mass_ion -- Ion cyclotron frequency at x = 0.
nl = 1.0 -- Number density of the heavy side.
nr = nl * (1.0 - atwood) / (1.0 + atwood) -- Number density of the light side.
n_avg = 0.5 * (nl + nr) -- Mean density.
Ti = (beta / nl) * B0 * B0 / (2.0 * mu0) -- Ion temperature.
Te = Te_over_Ti * Ti -- Electron temperature.
vAi = B0 / math.sqrt(mu0 * nl * mass_ion) -- Ion Alfven speed at x = 0.
di = vAi / omega_ci -- Ion inertial length at x = 0.
grav = g_hat * omega_ci * vAi -- Acceleration.

width = 0.1 * di -- Half width of the tanh profile.
pert_rms = 0.01 * di -- Root-mean-square displacement of the interface.
mode_min = 3 -- Lowest perturbed mode.
mode_max = 32 -- Highest perturbed mode.

Nx = 24 -- Cell count (x-direction).
Ny = 30 -- Cell count (y-direction).
Lx = 3.0 * di -- Domain size (x-direction).
Ly = 3.75 * di -- Domain size (y-direction).
xc = 0.5 * Lx -- Interface position.
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 10.0 / omega_ci -- Final simulation time.
num_frames = 20 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Equal amplitudes and pseudo-random phases (fixed seed) of the perturbed modes.
num_modes = mode_max - mode_min + 1
pert_amp = {} -- Displacement amplitude of each mode.
pert_phase = {} -- Phase of each mode.
math.randomseed(0)
for m = 1, num_modes do
  pert_amp[m] = pert_rms * math.sqrt(2.0 / num_modes)
  pert_phase[m] = 2.0 * pi * math.random()
end

-- Interface displacement at y.
local function displacement(y)
  local d = 0.0
  for m = mode_min, mode_max do
    local i = m - mode_min + 1
    d = d + pert_amp[i] * math.cos(2.0 * pi * m * y / Ly + pert_phase[i])
  end
  return d
end

-- Number density of the unperturbed profile and its x derivative.
local function density(x)
  local s = math.tanh((x - xc) / width)
  return n_avg * (1.0 - atwood * s), -n_avg * atwood * (1.0 - s * s) / width
end

-- Magnetic field B_z of the equilibrium: d(B_z^2 / (2 mu0) + n (T_i + T_e)) / dx = n (m_i + m_e) g.
local function mag_field(x)
  local w = width
  -- Integral of n from 0 to x.
  local col = n_avg * (x - atwood * w * (math.log(math.cosh((x - xc) / w)) - math.log(math.cosh(-xc / w))))
  local n0 = density(0.0)
  local n = density(x)
  local T = Ti + Te
  return math.sqrt(B0 * B0 + 2.0 * mu0 * ((mass_ion + mass_elc) * grav * col - (n - n0) * T))
end

-- Fluid state of a species: perturbed density, the equilibrium drift along y (E_x = 0:
-- q n u_y B_z = T dn/dx - n m g), pressure n T.
local function species_init(mass, charge, temp, x, y)
  local n0, dn0 = density(x)
  local uy = (temp * dn0 - n0 * mass * grav) / (charge * n0 * mag_field(x))
  local n = density(x - displacement(y))

  local rho = n * mass
  return rho, 0.0, rho * uy, 0.0, n * temp / (gas_gamma - 1.0) + 0.5 * rho * uy * uy
end

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0, 0.0 },
  upper = { Lx, Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction (x- and y-directions).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
    },
  },

  -- Electrons.
  elc = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass_elc,
    limitFluid = true, -- Characteristic slope limiter (before the positivity limiter).
    equation = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC },

    -- Initial conditions function.
    init = function (t, xn)
      return species_init(mass_elc, charge_elc, Te, xn[1], xn[2])
    end,

    -- Applied acceleration function.
    appliedAccel = function (t, xn)
      return grav, 0.0, 0.0
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } }, -- Boundary conditions (x-direction).
  },

  -- Ions.
  ion = Vlasov.FluidSpecies.new {
    charge = charge_ion, mass = mass_ion,
    limitFluid = true, -- Characteristic slope limiter (before the positivity limiter).
    equation = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC },

    -- Initial conditions function.
    init = function (t, xn)
      return species_init(mass_ion, charge_ion, Ti, xn[1], xn[2])
    end,

    -- Applied acceleration function.
    appliedAccel = function (t, xn)
      return grav, 0.0, 0.0
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } }, -- Boundary conditions (x-direction).
  },

  -- Field.
  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    mgnErrorSpeedFactor = 1.0,

    -- Initial conditions function.
    init = function (t, xn)
      return 0.0, 0.0, 0.0, 0.0, 0.0, mag_field(xn[1]), 0.0, 0.0
    end,

    bcx = { lower = { type = G0.FieldBc.bcPECWall }, upper = { type = G0.FieldBc.bcPECWall } }, -- Boundary conditions (x-direction).
  },
}

-- Run application.
vlasovApp:run()
