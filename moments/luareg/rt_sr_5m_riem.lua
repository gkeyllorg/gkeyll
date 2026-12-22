-- Two-fluid shock tube of electrons and protons with special relativistic Euler fluids and
-- Maxwell's equations (c = 1): the relativistic counterpart of the two-fluid shock of entry JE4 of
-- Ammar's Simulation Journal (https://ammar-hakim.org/sj/je/je4/je4-twofluid-shock.html;
-- rt_5m_riem.c). The species and units are those of JE4 (m_i / m_e = 1836.2, q = 1, epsilon_0 =
-- mu_0 = 1, equal number densities, proton mass density 1 and 0.125 on the left and the right); the
-- amplitudes are those of the relativistic Brio-Wu shock tube (Balsara 2001, test 1;
-- rt_sr_mhd_brio_wu.c): ideal gas with adiabatic index 2, pressure 1 and 0.1 for each species, B =
-- (0.5, 1, 0) and (0.5, -1, 0), both species at rest. It is the separate-species counterpart, in
-- flat space, of the two-fluid problem of rt_gr_multifluid_riem.c, whose units of the charge and
-- the field are Gaussian (4 pi J in Ampere's law). The step is the symmetric sequence of the
-- finite-volume solver with one implicit fluid-Maxwell source step in the middle of the transport
-- (sourceSplit = G0.SourceSplit.Middle).
--
-- Figures of merit at t = 0.4 (1024 cells, 216 steps): against 4096 cells the L1 differences
-- relative to the L1 norm are 5.6e-3 (electron density), 6.0e-3 (proton density), 2.0e-3 (E) and
-- 2.0e-3 (B); 2.3e-3, 2.4e-3, 7.0e-4 and 7.2e-4 with 2048 cells. rt_gr_5m_riem.c, the same
-- problem with the general relativistic solvers, differs by 9.1e-4 (electron density) and 1.1e-5
-- (B) with these cells, and by less with more. This Lua run matches the C twin
-- (moments/creg/rt_sr_5m_riem.c) bit for bit.

local Moments = G0.Moments
local SrEuler = G0.Moments.Eq.SrEuler

-- Physical constants (using normalized code units).
gas_gamma = 2.0 -- Adiabatic index.
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_ion = 1.0 -- Proton mass.
charge_ion = 1.0 -- Proton charge.
mass_elc = 1.0 / 1836.2 -- Electron mass.
charge_elc = -1.0 -- Electron charge.

rhol_ion = 1.0 -- Left ion mass density.
rhor_ion = 0.125 -- Right ion mass density.
pl = 1.0 -- Left electron/ion pressure.
pr = 0.1 -- Right electron/ion pressure.

Bx = 0.5 -- Total magnetic field (x-direction).
Byl = 1.0 -- Left total magnetic field (y-direction).
Byr = -1.0 -- Right total magnetic field (y-direction).

-- Derived physical quantities (using normalized code units).
rhol_elc = rhol_ion * mass_elc / mass_ion -- Left electron mass density.
rhor_elc = rhor_ion * mass_elc / mass_ion -- Right electron mass density.

-- Simulation parameters.
Nx = 1024 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
cfl_frac = 0.95 -- CFL coefficient.

t_end = 0.4 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electron/ion equations.
sr_euler = SrEuler.new { eos = G0.SrEulerEOS.Ideal, gasGamma = gas_gamma, rpType = G0.SrEulerRP.Lax }

-- State of a species at rest with the mass density rhol and the pressure pl left of the middle of
-- the domain, and rhor and pr right of it.
local function species_init(rhol, rhor, x)
  local rho, p = rhor, pr
  if x < 0.5 * Lx then
    rho, p = rhol, pl
  end
  return SrEuler.consVars(sr_euler, rho, p / rho, 0.0, 0.0, 0.0)
end

momentApp = Moments.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0 },
  upper = { Lx },
  cells = { Nx },
  cflFrac = cfl_frac,
  sourceSplit = G0.SourceSplit.Middle, -- One source step in the middle of the transport.

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Electrons.
  elc = Moments.Species.new {
    charge = charge_elc, mass = mass_elc,
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      return species_init(rhol_elc, rhor_elc, xn[1])
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Copy boundary conditions (x-direction).
  },

  -- Ions.
  ion = Moments.Species.new {
    charge = charge_ion, mass = mass_ion,
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      return species_init(rhol_ion, rhor_ion, xn[1])
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Copy boundary conditions (x-direction).
  },

  -- Field.
  field = Moments.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    -- Initial conditions function.
    init = function (t, xn)
      -- Magnetic field.
      local By = Byr
      if xn[1] < 0.5 * Lx then
        By = Byl
      end

      -- Electric field, magnetic field and correction potentials.
      return 0.0, 0.0, 0.0, Bx, By, 0.0, 0.0, 0.0
    end,

    bcx = { lower = { type = G0.FieldBc.bcCopy }, upper = { type = G0.FieldBc.bcCopy } }, -- Copy boundary conditions (x-direction).
  },
}

-- Run application.
momentApp:run()
