-- Circularly polarized Alfven wave of finite amplitude with its wave vector at the angle alpha =
-- atan(2) from x (the guide field B_0 = 1 along it, the wave field across it), wavelength 1, for
-- special relativistic ideal MHD (ideal gas with gas_gamma = 4/3; c = 1) with the DG solver of the
-- Vlasov app (serendipity p1), the counterpart of rt_dg_mhd_cp_alfven_2x.c: an exact nonlinear
-- solution in which the wave field delta B = B_0 rotates about the guide field, the velocity v =
-- -v_A delta B / B_0 is along the wave field, and the density and the pressure are uniform; omega =
-- k v_A with v_A^2 = [B_0^2 / (rho h + B^2)] / {[1 + sqrt(1 - (2 B_0 delta B / (rho h + B^2))^2)] /
-- 2}, B^2 = B_0^2 + delta B^2 (L. Del Zanna, O. Zanotti, N. Bucciantini and P. Londrillo (2007),
-- "ECHO: a Eulerian conservative high-order scheme for general relativistic magnetohydrodynamics
-- and magnetodynamics", Astron. Astrophys. 473, 11). The rest-frame density rho = 1 + m_e / m_i and
-- the pressure p = 1 are the totals of the two species of vlasov/creg/rt_dg_sr_5m_cp_alfven_2x.c in
-- the limit of large q_i / m_i, in which its wave tends to this one: rho h = 5.0005, v_A = 0.38195,
-- Lorentz factor 1.0820. Periodic box sqrt(5) x sqrt(5)/2 (one wavelength along x and along y), 64
-- x 32 cells, one period, HLLD fluxes, GLM cleaning (c_h set each step, no damping), cfl_frac 0.9.
--
-- Figures of merit (422 steps): after one period the exact solution is the initial condition. The
-- wave field of the cell averages (its component along (-sin(alpha), cos(alpha), 0) plus i B_z) has
-- the amplitude 0.99931 of the initial one and the phase error 4.2e-4 rad (leading); the L2
-- difference of the wave field from the initial one is 8.4e-4 of its norm, and the lab-frame
-- density stays uniform to 1.8e-4. Finite-volume counterpart moments/creg/rt_sr_mhd_cp_alfven_2d.c:
-- phase error 5.9e-3 rad (lagging), L2 difference 2.2e-2. This Lua run matches the C twin
-- (vlasov/creg/rt_dg_sr_mhd_cp_alfven_2x.c) to round-off.

local Vlasov = G0.Vlasov
local SrMHD = G0.Vlasov.Eq.SrMHD

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 4.0 / 3.0 -- Adiabatic index.

rho0 = 1.0 + 1.0 / 1836.2 -- Rest-frame mass density (ions and electrons of the two-fluid counterpart).
p0 = 2.0 * 0.5 -- Pressure (ions and electrons of the two-fluid counterpart).
B0 = 1.0 -- Guide magnetic field (along the wave vector).
pert = 1.0 -- Amplitude of the wave field over the guide field.
wavelength = 1.0 -- Wavelength.
cos_alpha = 1.0 / math.sqrt(5.0) -- Cosine of the angle of the wave vector from the x-direction.
sin_alpha = 2.0 / math.sqrt(5.0) -- Sine of the angle of the wave vector from the x-direction.

-- Derived physical quantities (using normalized code units, c = 1).
k = 2.0 * pi / wavelength -- Wave number.
enth_fac = gas_gamma / (gas_gamma - 1.0) -- Enthalpy density of the gas: rho + enth_fac p.
-- Alfven speed of the wave of finite amplitude (L. Del Zanna et al. 2007), the smaller root of
-- pert^2 B0^2 v^4 - [rho h + B0^2 (1 + pert^2)] v^2 + B0^2 = 0.
enth_tot = rho0 + enth_fac * p0 + B0 * B0 * (1.0 + pert * pert) -- rho h plus the square of the field.
amp_fac = 2.0 * pert * B0 * B0 / enth_tot
v_alf = math.sqrt((B0 * B0 / enth_tot) / (0.5 * (1.0 + math.sqrt(1.0 - amp_fac * amp_fac)))) -- Alfven speed.
omega = k * v_alf -- Frequency.
v0 = -v_alf * pert -- Amplitude of the velocity.
W0 = 1.0 / math.sqrt(1.0 - v0 * v0) -- Lorentz factor.

-- Simulation parameters.
Nx = 64 -- Cell count (configuration space: x-direction).
Ny = 32 -- Cell count (configuration space: y-direction).
Lx = wavelength / cos_alpha -- Domain size (configuration space: x-direction).
Ly = wavelength / sin_alpha -- Domain size (configuration space: y-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 2.0 * pi / omega -- Final simulation time (one period).
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations: ideal gas, HLLD fluxes, GLM cleaning with c_h set each step (glmCh = 0), no
-- damping.
sr_mhd = SrMHD.new {
  eos = G0.SrEulerEOS.Ideal,
  gasGamma = gas_gamma,
  rpType = G0.SrMHDRP.HLLD,
  divergenceConstraint = G0.DivB.GLM,
  glmAlpha = 0.0
}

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
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
    },
  },

  -- Fluid.
  mhd = Vlasov.FluidSpecies.new {
    equation = sr_mhd,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]
      -- Phase of the wave; the wave field rotates in the plane of z and of the direction
      -- (-sin(alpha), cos(alpha), 0) across the wave vector.
      local phase = k * (x * cos_alpha + y * sin_alpha)
      local cos_ph, sin_ph = math.cos(phase), math.sin(phase)

      -- The velocity is along the wave field.
      local u_amp = W0 * v0 -- Amplitude of the four-velocity.
      local ux = -u_amp * cos_ph * sin_alpha -- Four-velocity (x-direction).
      local uy = u_amp * cos_ph * cos_alpha -- Four-velocity (y-direction).
      local uz = u_amp * sin_ph -- Four-velocity (z-direction).
      -- Magnetic field (lab frame): the guide field and the wave field.
      local Bx = B0 * cos_alpha - pert * B0 * cos_ph * sin_alpha
      local By = B0 * sin_alpha + pert * B0 * cos_ph * cos_alpha
      local Bz = pert * B0 * sin_ph

      -- D, S, tau, B and the correction potential.
      return SrMHD.consVars(sr_mhd, rho0, p0 / rho0, ux, uy, uz, Bx, By, Bz, 0.0)
    end,
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
