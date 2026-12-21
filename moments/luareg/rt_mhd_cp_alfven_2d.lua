-- Circularly polarized Alfven wave with its wave vector at the angle alpha = atan(2) from x (the
-- guide field B_0 = 0.05 along it, the wave field across it), wavelength 1, for ideal MHD with the
-- finite-volume solver: an exact nonlinear solution in which the wave field delta B = 0.1 B_0
-- rotates about the guide field, the velocity u = -delta B / sqrt(mu_0 rho) is along the wave
-- field, and the density and the pressure are uniform; omega = k v_A. The density and the pressure
-- are the sums of those of the two species of moments/creg/rt_5m_cp_alfven_2d.c, whose wave this
-- one is the limit of as q_i / m_i grows (v_A = 0.05, beta = 0.04). Periodic box sqrt(5) x
-- sqrt(5)/2 (one wavelength along x and along y), 128 x 64 cells, one period, Roe fluxes, GLM
-- cleaning (c_h set each step, no damping), cfl_frac 0.7.
--
-- Figures of merit (46 steps): after one period the exact solution is the initial condition. The
-- wave field of the cell averages (its component along (-sin(alpha), cos(alpha), 0) plus i B_z) has
-- the amplitude 0.99970 of the initial one and the phase error 2.1e-3 rad (lagging); the L2
-- difference of the wave field from the initial one is 4.6e-3 of its norm, and the density stays
-- uniform to 7.2e-4. This Lua run matches the C twin (moments/creg/rt_mhd_cp_alfven_2d.c) to
-- round-off.

local Moments = G0.Moments
local MHD = G0.Moments.Eq.MHD

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mu0 = 1.0 -- Permeability of free space.

rho0 = 1.0 + 1.0 / 1836.2 -- Mass density (ions and electrons of the 5-moment counterpart).
p0 = 2.0 * 2.5e-5 -- Pressure (ions and electrons of the 5-moment counterpart).
B0 = 0.05 -- Guide magnetic field (along the wave vector).
pert = 0.1 -- Amplitude of the wave field over the guide field.
wavelength = 1.0 -- Wavelength.
cos_alpha = 1.0 / math.sqrt(5.0) -- Cosine of the angle of the wave vector from the x-direction.
sin_alpha = 2.0 / math.sqrt(5.0) -- Sine of the angle of the wave vector from the x-direction.

-- Derived physical quantities (using normalized code units).
k = 2.0 * pi / wavelength -- Wave number.
omega = k * B0 / math.sqrt(mu0 * rho0) -- Frequency (k times the Alfven speed).
u0 = -(omega / k) * pert -- Amplitude of the velocity.

-- Simulation parameters.
Nx = 128 -- Cell count (x-direction).
Ny = 64 -- Cell count (y-direction).
Lx = wavelength / cos_alpha -- Domain size (x-direction).
Ly = wavelength / sin_alpha -- Domain size (y-direction).
cfl_frac = 0.7 -- CFL coefficient.

t_end = 2.0 * pi / omega -- Final simulation time (one period).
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
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Moments.Species.new {
    equation = MHD.new {
      gasGamma = gas_gamma,
      mu0 = mu0,
      rpType = G0.MHDRP.Roe,
      divergenceConstraint = G0.DivB.GLM,
      glmAlpha = 0.0
    },

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]
      -- Phase of the wave; the wave field rotates in the plane of z and of the direction
      -- (-sin(alpha), cos(alpha), 0) across the wave vector.
      local phase = k * (x * cos_alpha + y * sin_alpha)
      local cos_ph, sin_ph = math.cos(phase), math.sin(phase)

      -- The velocity is along the wave field.
      local rho = rho0 -- Fluid mass density.
      local ux = -u0 * cos_ph * sin_alpha -- Fluid velocity (x-direction).
      local uy = u0 * cos_ph * cos_alpha -- Fluid velocity (y-direction).
      local uz = u0 * sin_ph -- Fluid velocity (z-direction).
      local Bx = B0 * cos_alpha - pert * B0 * cos_ph * sin_alpha -- Magnetic field (x-direction).
      local By = B0 * sin_alpha + pert * B0 * cos_ph * cos_alpha -- Magnetic field (y-direction).
      local Bz = pert * B0 * sin_ph -- Magnetic field (z-direction).
      local Etot = p0 / (gas_gamma - 1.0) + 0.5 * rho * (ux * ux + uy * uy + uz * uz) + 0.5 * (Bx * Bx + By * By + Bz * Bz) / mu0 -- Fluid total energy density.

      return rho, rho * ux, rho * uy, rho * uz, Etot, Bx, By, Bz, 0.0
    end,
  },
}

-- Run application.
momentApp:run()
