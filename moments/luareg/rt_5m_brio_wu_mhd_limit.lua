-- MHD limit of the Brio-Wu shock tube (M. Brio and C. C. Wu (1988), J. Comput. Phys. 75, 400) with
-- the 5-moment equations of ions and electrons and Maxwell's equations, with the finite-volume
-- solver: the states of moments/creg/rt_mhd_brio_wu.c, gas_gamma = 2, total mass density 1 (left)
-- and 0.125 (right), total pressure 1 and 0.1, B = (0.75, 1, 0) and (0.75, -1, 0), at rest, the
-- jump at x = 0.5, with the mass density and the pressure divided between ions and electrons of the
-- same number density and pressure (m_i / m_e = 1836.2). mu_0 = 1 and epsilon_0 = 1e-4: the speed
-- of light is 100, 80 times the Alfven speed of the left state, and q_i / m_i = 1000 puts the ion
-- skin depth of the left state at 1e-3 of the interval [0, 1]. As q_i / m_i grows the solution
-- tends to that of ideal MHD, rt_mhd_brio_wu.c. (The two-fluid shock tube with the ion skin depth
-- as wide as the interval, which resolves the dispersive waves of the two fluids, is
-- moments/creg/rt_5m_riem.c.) HLLC fluxes, [0, 1] with 4000 cells and copy edges, to t = 0.1,
-- cfl_frac 0.95.
--
-- Figures of merit (42106 steps): L1 differences of the cell averages from those of
-- moments/creg/rt_mhd_brio_wu.c at 10000 cells (-x 10000) averaged onto these cells, over the L1
-- norms of the latter: total mass density 1.6e-2, total pressure 3.3e-2, B_y 3.5e-2, mass-weighted
-- u_x 1.6e-1 and u_y 2.2e-1. The electron and ion number densities differ by at most 0.18 of the
-- ion density, and by 1.6e-3 on average. DG counterpart:
-- vlasov/creg/rt_dg_5m_brio_wu_mhd_limit_1x.c. This Lua run matches the C twin
-- (moments/creg/rt_5m_brio_wu_mhd_limit.c) bit for bit.

local Moments = G0.Moments
local Euler = G0.Moments.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 2.0 -- Adiabatic index.
epsilon0 = 1.0e-4 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_ion = 1.0 -- Proton mass.
charge_ion = 1000.0 -- Proton charge.
mass_elc = 1.0 / 1836.2 -- Electron mass.
charge_elc = -charge_ion -- Electron charge.

rhol = 1.0 -- Left total mass density.
rhor = 0.125 -- Right total mass density.
pl = 0.5 -- Left electron/ion pressure.
pr = 0.05 -- Right electron/ion pressure.

Bx = 0.75 -- Total magnetic field (x-direction).
Byl = 1.0 -- Left total magnetic field (y-direction).
Byr = -1.0 -- Right total magnetic field (y-direction).

has_collision = false -- Whether to include collisions.
nu_base_ei = 0.5 -- Base electron-ion collision frequency.

-- Derived physical quantities (using normalized code units).
rhol_ion = rhol * mass_ion / (mass_ion + mass_elc) -- Left ion mass density.
rhor_ion = rhor * mass_ion / (mass_ion + mass_elc) -- Right ion mass density.
rhol_elc = rhol * mass_elc / (mass_ion + mass_elc) -- Left electron mass density.
rhor_elc = rhor * mass_elc / (mass_ion + mass_elc) -- Right electron mass density.

-- Simulation parameters.
Nx = 4000 -- Cell count (x-direction).
cfl_frac = 0.95 -- CFL coefficient.

t_end = 0.1 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

momentApp = Moments.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0 },
  upper = { 1.0 },
  cells = { Nx },
  cflFrac = cfl_frac,

  hasCollision = has_collision,
  nuBase = {
    { 0.0, nu_base_ei },
    { nu_base_ei, 0.0 }
  },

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
    equation = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC },

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      local rho = 0.0
      local p = 0.0
    
      if x < 0.5 then
        rho = rhol_elc -- Electron mass density (left).
        p = pl -- Electron pressure (left).
      else
        rho = rhor_elc -- Electron mass density (right).
        p = pr -- Electron pressure (right).
      end
    
      local rhoe = rho -- Electron mass density.
      local mome_x = 0.0 -- Electron momentum density (x-direction).
      local mome_y = 0.0 -- Electron momentum density (y-direction).
      local mome_z = 0.0 -- Electron momentum density (z-direction).
      local Ee_tot = p / (gas_gamma - 1.0) -- Electron total energy density.
    
      return rhoe, mome_x, mome_y, mome_z, Ee_tot
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (x-direction).
  },

  -- Ions.
  ion = Moments.Species.new {
    charge = charge_ion, mass = mass_ion,
    equation = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC },

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      local rho = 0.0
      local p = 0.0
    
      if x < 0.5 then
        rho = rhol_ion -- Ion mass density (left).
        p = pl -- Ion pressure (left).
      else
        rho = rhor_ion -- Ion mass density (right).
        p = pr -- Ion pressure (right).
      end
    
      local rhoi = rho -- Ion mass density.
      local momi_x = 0.0 -- Ion momentum density (x-direction).
      local momi_y = 0.0 -- Ion momentum density (y-direction).
      local momi_z = 0.0 -- Ion momentum density (z-direction).
      local Ei_tot = p / (gas_gamma - 1.0) -- Ion total energy density.
    
      return rhoi, momi_x, momi_y, momi_z, Ei_tot
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (x-direction).
  },

  -- Field.
  field = Moments.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      local Ex = 0.0 -- Total electric field (x-direction).
      local Ey = 0.0 -- Total electric field (y-direction).
      local Ez = 0.0 -- Total electric field (z-direction).
    
      local By = 0.0
      local Bz = 0.0 -- Total magnetic field (z-direction).
    
      if x < 0.5 then
        By = Byl -- Total magnetic field (y-direction, left).
      else
        By = Byr -- Total magnetic field (y-direction, right).
      end

      return Ex, Ey, Ez, Bx, By, Bz, 0.0, 0.0
    end,

    evolve = true, -- Evolve field?
    bcx = { lower = { type = G0.FieldBc.bcCopy }, upper = { type = G0.FieldBc.bcCopy } } -- Copy boundary conditions (x-direction).
  }
}

-- Run application.
momentApp:run()
