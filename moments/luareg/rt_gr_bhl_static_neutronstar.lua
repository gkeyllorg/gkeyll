-- 2D Bondi-Hoyle-Lyttleton accretion problem onto a static neutron star, for the general relativistic Euler equations.
-- Input parameters describe wind accretion of a cold relativistic gas onto a non-rotating neutron star.
-- Based on the analytical solution for stiff relativistic fluids presented in the article:
-- L. I. Petrich, S. L. Shapiro and S. A. Teukolsky (1988), "Accretion onto a moving black hole: An exact solution",
-- Physical Review Letters, Volume 60 (18): 1781-1784.
-- https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.60.1781
-- The wind fills the domain at the start.
-- Uses the Lax flux with the largest speed in the curved coordinates.

local Moments = G0.Moments
local GREuler = G0.Moments.Eq.GREuler
local NeutronStar = G0.Moments.Spacetime.NeutronStar

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.

rho_wind = 3.0 -- Fluid mass density of the wind.
u_wind = 0.3 -- Fluid velocity of the wind.
p_wind = 0.05 -- Fluid pressure of the wind.

-- Spacetime parameters (using geometric units).
mass = 0.3 -- Mass of the neutron star.
spin = 0.0 -- Spin of the neutron star.

pos_x = 2.5 -- Position of the neutron star (x-direction).
pos_y = 2.5 -- Position of the neutron star (y-direction).
pos_z = 0.0 -- Position of the neutron star (z-direction).

-- Derived spacetime parameters.
ang_mom = spin * mass -- Angular momentum of the neutron star.
spin_dimensionless = ang_mom / (mass * mass) -- Dimensionless spin of the neutron star.

alpha = 5.0 -- Neutron star alpha parameter (mass quadrupole moment coefficient).
beta = math.pow(-0.36 + (1.48 * math.pow(math.sqrt(alpha), 0.65)), 3.0) -- Neutron star beta parameter (spin octupole moment coefficient).
gamma = math.pow(-4.749 + (0.27613 * math.pow(math.sqrt(alpha), 1.5146)) + (5.5168 * math.pow(math.sqrt(alpha), 0.22229)), 4.0) -- Neutron star gamma parameter (mass hexadecapole moment coefficient).

mass_quadrupole = -alpha * (spin_dimensionless * spin_dimensionless) * (mass * mass * mass) -- Neutron star mass quadrupole.
spin_octupole = -beta * (spin_dimensionless * spin_dimensionless * spin_dimensionless) * (mass * mass * mass * mass) -- Neutron star spin octupole.
mass_hexadecapole = gamma * (spin_dimensionless * spin_dimensionless * spin_dimensionless * spin_dimensionless) * (mass * mass * mass * mass * mass) -- Neutron star mass hexadecapole.

-- Simulation parameters.
Nx = 256 -- Cell count (x-direction).
Ny = 256 -- Cell count (y-direction).
Lx = 5.0 -- Domain size (x-direction).
Ly = 5.0 -- Domain size (y-direction).
cfl_frac = 0.95 -- CFL coefficient.

t_end = 15.0 -- Final simulation time.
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
  lower = { 0.0, 0.0 },
  upper = { Lx, Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction (x- and y-directions).
  
  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Spacetime.
  spacetime = Moments.Spacetime.new {
    metric = Moments.Spacetime.NeutronStar.new {
      mass = mass,
      spin = spin,
      massQuadrupole = mass_quadrupole,
      spinOctupole = spin_octupole,
      massHexadecapole = mass_hexadecapole,
      posX = pos_x,
      posY = pos_y,
      posZ = pos_z
    },
    excision = true, -- Excise the cells in the excision region of the spacetime.
  },

  -- Fluid.
  fluid = Moments.Species.new {
    equation = GREuler.new {
      gasGamma = gas_gamma,
      rpType = "lax"
    },

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]
      
      local rho = 0.0
      local u = 0.0
      local p = 0.0
    
      rho = rho_wind -- Fluid mass density.
      u = u_wind -- Fluid velocity.
      p = p_wind -- Fluid pressure.

      local spatial_metric = NeutronStar.spatialMetricTensor(mass, spin, mass_quadrupole, spin_octupole, mass_hexadecapole, pos_x, pos_y, pos_z, 0.0, x, y, 0.0)
      local spatial_det = NeutronStar.spatialMetricDeterminant(mass, spin, mass_quadrupole, spin_octupole, mass_hexadecapole, pos_x, pos_y, pos_z, 0.0, x, y, 0.0)
      local in_excision_region = NeutronStar.excisionRegion(mass, spin, mass_quadrupole, spin_octupole, mass_hexadecapole, pos_x, pos_y, pos_z, 0.0, x, y, 0.0)

      -- The state is sqrt(gamma) (D, S_i, tau); cells in the excision region start empty.
      if in_excision_region then
        return 0.0, 0.0, 0.0, 0.0, 0.0
      end

      local vel = { u, 0.0, 0.0 } -- Fluid velocity seen by the Eulerian observer (index up).
      local cov_vel = { 0.0, 0.0, 0.0 } -- Fluid velocity (index down).
      local v_sq = 0.0

      for i = 1, 3 do
        for j = 1, 3 do
          cov_vel[i] = cov_vel[i] + spatial_metric[i][j] * vel[j]
        end
        v_sq = v_sq + cov_vel[i] * vel[i]
      end

      local W = 1.0 / math.sqrt(1.0 - v_sq) -- Lorentz factor.
      local hm1 = (gas_gamma / (gas_gamma - 1.0)) * (p / rho) -- Specific enthalpy less one.

      local sqrt_det = math.sqrt(spatial_det)
      local rho_rel = sqrt_det * rho * W -- Fluid relativistic mass density.
      local mom_x = sqrt_det * rho * (1.0 + hm1) * (W * W) * cov_vel[1] -- Fluid momentum density (x-direction, index down).
      local mom_y = sqrt_det * rho * (1.0 + hm1) * (W * W) * cov_vel[2] -- Fluid momentum density (y-direction, index down).
      local mom_z = sqrt_det * rho * (1.0 + hm1) * (W * W) * cov_vel[3] -- Fluid momentum density (z-direction, index down).
      -- Fluid energy density less the relativistic mass density, rho h W^2 - p - rho W, with the
      -- rest mass removed term by term: rho W (W - 1) = rho W^3 v^2 / (W + 1).
      local Etot = sqrt_det * ((rho * W * (W * W) * v_sq / (W + 1.0)) + (rho * hm1 * (W * W)) - p)

      return rho_rel, mom_x, mom_y, mom_z, Etot
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcCopy } }, -- The wind is held at the lower edge; copy at the upper edge (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (y-direction).
  }
}

-- Run application.
momentApp:run()
