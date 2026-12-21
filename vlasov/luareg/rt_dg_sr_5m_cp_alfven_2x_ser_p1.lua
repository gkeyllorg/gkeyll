-- Circularly polarized Alfven wave of finite amplitude with its wave vector at the angle alpha =
-- atan(2) from x (the guide field B_0 = 1 along it, the wave field across it), wavelength 1, for
-- the special relativistic two-fluid equations (two SR Euler fluids, ideal gases with gas_gamma =
-- 4/3, and Maxwell's equations; c = 1) with the DG solver of the Vlasov app (serendipity p1), the
-- counterpart of rt_dg_5m_cp_alfven_2x.c: an exact nonlinear solution in which the wave field delta
-- B = B_0 rotates about the guide field, each species moves along the wave field with the velocity
-- v_s = -(omega / k) (delta B / B_0) / (1 - omega / Omega_s), Omega_s = q_s B_0 / (m_s h_s W_s)
-- with h_s the specific enthalpy and W_s the Lorentz factor of the species, the electric field E =
-- -(omega / k) delta B is a quarter of a turn ahead of the wave field, and the densities and
-- pressures are uniform. The frequency is the root of omega^2 [mu_0 sum_s N m_s h_s W_s / (B_0^2 (1
-- - omega / Omega_s)) + epsilon_0 mu_0] = k^2 with N the lab-frame number density of both species.
-- m_i / m_e = 1836.2, rest-frame ion number density 1, pressure 0.5 of each species and q_i / m_i =
-- 100: omega = (1 - 1.6e-2) k v_A, v_e = -0.3580 and v_i = -0.4073, where v_A = 0.38195 is the
-- speed of the SR MHD wave of vlasov/creg/rt_dg_sr_mhd_cp_alfven_2x.c, to which this wave tends as
-- q_i / m_i grows. Periodic box sqrt(5) x sqrt(5)/2 (one wavelength along x and along y), 64 x 32
-- cells, one period, HLLC fluxes, for the field the central flux plus a quarter of the upwind
-- penalty of its Riemann solver (upwind_tau = 0.25), the implicit fluid-Maxwell source step,
-- cfl_frac 0.9, cleaning of the divergence of B (mgnErrorSpeedFactor = 1).
--
-- Figures of merit (508 steps): after one period the exact solution is the initial condition. The
-- wave field of the cell averages (its component along (-sin(alpha), cos(alpha), 0) plus i B_z) has
-- the amplitude 0.99840 of the initial one and the phase error 1.7e-4 rad (lagging); the L2
-- difference of the wave field from the initial one is 2.1e-3 of its norm, and the lab-frame
-- densities of the species stay uniform to 6.9e-4. SR MHD wave of rt_dg_sr_mhd_cp_alfven_2x.c on
-- the same mesh: phase error 4.2e-4 rad (leading), L2 difference 8.4e-4. This Lua run matches the C
-- twin (vlasov/creg/rt_dg_sr_5m_cp_alfven_2x.c) to round-off.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 4.0 / 3.0 -- Adiabatic index.
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_ion = 1.0 -- Ion mass.
charge_ion = 100.0 -- Ion charge.
mass_elc = 1.0 / 1836.2 -- Electron mass.
charge_elc = -charge_ion -- Electron charge.

n0 = 1.0 -- Rest-frame number density of the ions.
p0 = 0.5 -- Electron/ion pressure.
B0 = 1.0 -- Guide magnetic field (along the wave vector).
pert = 1.0 -- Amplitude of the wave field over the guide field.
wavelength = 1.0 -- Wavelength.
cos_alpha = 1.0 / math.sqrt(5.0) -- Cosine of the angle of the wave vector from the x-direction.
sin_alpha = 2.0 / math.sqrt(5.0) -- Sine of the angle of the wave vector from the x-direction.

-- Derived physical quantities (using normalized code units, c = 1).
k = 2.0 * pi / wavelength -- Wave number.
enth_fac = gas_gamma / (gas_gamma - 1.0) -- Enthalpy density of the gas: rho + enth_fac p.
-- Frequency and velocity amplitude of the MHD wave of the total rest-frame mass density and
-- pressure (L. Del Zanna et al. 2007), from which the iteration below starts.
enth_tot = (mass_elc + mass_ion) * n0 + enth_fac * 2.0 * p0 + B0 * B0 * (1.0 + pert * pert) / mu0
amp_fac = 2.0 * pert * B0 * B0 / (mu0 * enth_tot)
omega = k * math.sqrt((B0 * B0 / (mu0 * enth_tot)) / (0.5 * (1.0 + math.sqrt(1.0 - amp_fac * amp_fac))))
v_elc = -(omega / k) * pert -- Amplitude of the electron velocity.
v_ion = -(omega / k) * pert -- Amplitude of the ion velocity.
W_elc = 1.0 -- Electron Lorentz factor.
W_ion = 1.0 -- Ion Lorentz factor.
rho_elc = mass_elc * n0 -- Rest-frame electron mass density.
rho_ion = mass_ion * n0 -- Rest-frame ion mass density.
-- Frequency of the wave on the ion-cyclotron branch and velocities of the species, the root of
-- omega^2 [mu0 sum_s I_s / (B0^2 (1 - omega / Omega_s)) + epsilon0 mu0] = k^2,
-- v_s = -(omega / k) pert / (1 - omega / Omega_s),
-- with I_s = W_s^2 (rho_s + enth_fac p0) the inertia of a species, W_s its Lorentz factor,
-- Omega_s = q_s B0 n_lab / I_s its cyclotron frequency (signed) and n_lab the lab-frame number
-- density of both (no net charge): Newton's method on omega and substitution of the velocities.
for iter = 1, 100 do
  W_elc = 1.0 / math.sqrt(1.0 - v_elc * v_elc)
  W_ion = 1.0 / math.sqrt(1.0 - v_ion * v_ion)
  local n_lab = n0 * W_ion
  rho_elc = mass_elc * n_lab / W_elc
  local inertia_elc = W_elc * W_elc * (rho_elc + enth_fac * p0)
  local inertia_ion = W_ion * W_ion * (rho_ion + enth_fac * p0)
  local Omega_elc = charge_elc * B0 * n_lab / inertia_elc
  local Omega_ion = charge_ion * B0 * n_lab / inertia_ion
  local res_elc = 1.0 - omega / Omega_elc
  local res_ion = 1.0 - omega / Omega_ion
  local sum = mu0 * (inertia_elc / res_elc + inertia_ion / res_ion) / (B0 * B0) + epsilon0 * mu0
  local dsum = mu0 * (inertia_elc / (Omega_elc * res_elc * res_elc) + inertia_ion / (Omega_ion * res_ion * res_ion)) / (B0 * B0)
  omega = omega - (omega * omega * sum - k * k) / (2.0 * omega * sum + omega * omega * dsum)
  v_elc = -(omega / k) * pert / (1.0 - omega / Omega_elc)
  v_ion = -(omega / k) * pert / (1.0 - omega / Omega_ion)
end
E0 = -(omega / k) * pert * B0 -- Amplitude of the electric field.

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

-- Electron/ion equations (ideal gas, HLLC fluxes).
elc_euler = SrEuler.new { eos = G0.SrEulerEOS.Ideal, gasGamma = gas_gamma, vdim = 3, rpType = G0.SrEulerRP.HLLC }
ion_euler = SrEuler.new { eos = G0.SrEulerEOS.Ideal, gasGamma = gas_gamma, vdim = 3, rpType = G0.SrEulerRP.HLLC }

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

  -- Electrons.
  elc = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass_elc,
    equation = elc_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]
      -- Phase of the wave; the wave field rotates in the plane of z and of the direction
      -- (-sin(alpha), cos(alpha), 0) across the wave vector.
      local phase = k * (x * cos_alpha + y * sin_alpha)
      local cos_ph, sin_ph = math.cos(phase), math.sin(phase)

      -- The velocity is along the wave field.
      local u_amp = W_elc * v_elc -- Amplitude of the electron four-velocity.
      local ux = -u_amp * cos_ph * sin_alpha -- Electron four-velocity (x-direction).
      local uy = u_amp * cos_ph * cos_alpha -- Electron four-velocity (y-direction).
      local uz = u_amp * sin_ph -- Electron four-velocity (z-direction).

      -- Electron D, S and tau.
      return SrEuler.consVars(elc_euler, rho_elc, p0 / rho_elc, ux, uy, uz)
    end,
  },

  -- Ions.
  ion = Vlasov.FluidSpecies.new {
    charge = charge_ion, mass = mass_ion,
    equation = ion_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]
      -- Phase of the wave; the wave field rotates in the plane of z and of the direction
      -- (-sin(alpha), cos(alpha), 0) across the wave vector.
      local phase = k * (x * cos_alpha + y * sin_alpha)
      local cos_ph, sin_ph = math.cos(phase), math.sin(phase)

      -- The velocity is along the wave field.
      local u_amp = W_ion * v_ion -- Amplitude of the ion four-velocity.
      local ux = -u_amp * cos_ph * sin_alpha -- Ion four-velocity (x-direction).
      local uy = u_amp * cos_ph * cos_alpha -- Ion four-velocity (y-direction).
      local uz = u_amp * sin_ph -- Ion four-velocity (z-direction).

      -- Ion D, S and tau.
      return SrEuler.consVars(ion_euler, rho_ion, p0 / rho_ion, ux, uy, uz)
    end,
  },

  -- Field.
  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    upwindTau = 0.25,
    mgnErrorSpeedFactor = 1.0,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]
      -- Phase of the wave; the wave field rotates in the plane of z and of the direction
      -- (-sin(alpha), cos(alpha), 0) across the wave vector.
      local phase = k * (x * cos_alpha + y * sin_alpha)
      local cos_ph, sin_ph = math.cos(phase), math.sin(phase)

      -- Electric field (a quarter of a turn ahead of the wave field).
      local Ex = E0 * sin_ph * sin_alpha
      local Ey = -E0 * sin_ph * cos_alpha
      local Ez = E0 * cos_ph
      -- Magnetic field (the guide field and the wave field).
      local Bx = B0 * cos_alpha - pert * B0 * cos_ph * sin_alpha
      local By = B0 * sin_alpha + pert * B0 * cos_ph * cos_alpha
      local Bz = pert * B0 * sin_ph

      return Ex, Ey, Ez, Bx, By, Bz, 0.0, 0.0
    end,
  }
}

-- Run application.
vlasovApp:run()
