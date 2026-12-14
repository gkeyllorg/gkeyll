-- 2D Wald magnetosphere problem for a static neutron star, for the general relativistic Maxwell equations.
-- Input parameters describe a uniform magnetic field surrounding a non-rotating neutron star.
-- Based on the analytical solution for force-free electrodynamics presented in the article:
-- R. M. Wald (1974), "Black hole in a uniform magnetic field",
-- Physical Review D, Volume 10 (6): 1680.
-- https:--journals.aps.org/prd/abstract/10.1103/PhysRevD.10.1680
-- The state is sqrt(gamma) (D, B, phi, psi). Upwind flux of the Riemann problem in the frame of
-- each face.
-- Initial data: uniform in-plane field sqrt(gamma) B^x = B0 and D = 0, which is divergence free.
-- A 2x slice of this metric is not a symmetry reduction of it: the data are not Wald's stationary
-- solution, and the field evolves.

local Moments = G0.Moments
local GRMaxwell = G0.Moments.Eq.GRMaxwell
local NeutronStar = G0.Moments.Spacetime.NeutronStar

-- Physical constants (using normalized code units).
e_fact = 1.0 -- Factor of speed of light for electric field correction.
b_fact = 1.0 -- Factor of speed of light for magnetic field correction.

B0 = 1.0 -- Reference magnetic field strength.

-- Spacetime parameters (using geometric units).
mass = 0.5 -- Mass of the neutron star.
spin = 0.0 -- Spin of the neutron star.

pos_x = 0.0 -- Position of the neutron star (x-direction).
pos_y = 0.0 -- Position of the neutron star (y-direction).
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
Lx = 10.0 -- Domain size (x-direction).
Ly = 10.0 -- Domain size (y-direction).
cfl_frac = 0.8 -- CFL coefficient.


t_end = 50.0 -- Final simulation time.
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
  lower = { -0.5 * Lx, -0.5 * Ly },
  upper = { 0.5 * Lx, 0.5 * Ly },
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

  -- Field.
  field = Moments.Species.new {
    equation = GRMaxwell.new {
      elcErrorSpeedFactor = e_fact,
      mgnErrorSpeedFactor = b_fact,
      rpType = "roe"
    },
  
    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local Dx = 0.0 -- Total electric field (x-direction).
      local Dy = 0.0 -- Total electric field (y-direction).
      local Dz = 0.0 -- Total electric field (z-direction).

      local Bx = B0 -- Densitised magnetic field (x-direction): sqrt(gamma) B^x = B0.
      local By = 0.0 -- Densitised magnetic field (y-direction).
      local Bz = 0.0 -- Densitised magnetic field (z-direction).

      local spatial_det = NeutronStar.spatialMetricDeterminant(mass, spin, mass_quadrupole, spin_octupole, mass_hexadecapole, pos_x, pos_y, pos_z, 0.0, x, y, 0.0)
      local in_excision_region = NeutronStar.excisionRegion(mass, spin, mass_quadrupole, spin_octupole, mass_hexadecapole, pos_x, pos_y, pos_z, 0.0, x, y, 0.0)

      -- The state is sqrt(gamma) (D, B, phi, psi); cells in the excision region start empty.
      if in_excision_region then
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
      end

      local sqrt_det = math.sqrt(spatial_det)
      return sqrt_det * Dx, sqrt_det * Dy, sqrt_det * Dz, Bx, By, Bz, 0.0, 0.0
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Copy boundary conditions (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (y-direction).
  }
}

-- Run application.
momentApp:run()
