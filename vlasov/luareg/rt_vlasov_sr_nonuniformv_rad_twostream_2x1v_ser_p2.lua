-- Relativistic two-stream instability of a pair plasma with Compton radiation drag (Vlasov-Maxwell,
-- 2x1v).
-- Electrons and positrons (n0 each) counter-stream at +-0.5 c with T = 0.1 mc^2; an applied current
-- cancels the pair current. A spectrum of modes k = (n kx, m ky) with kx = 2 pi / Lx, ky = 2 pi /
-- Ly, n = -16..16 (n != 0), m = -16..16, with random amplitudes and phases from a fixed-seed
-- generator (math.random; the C and Lua inputs therefore differ in their seed spectrum), seeds the
-- electron density at amplitude 1e-3, the electric field following from Gauss's law. The Compton
-- drag -(p - p0)/t_cool with t_cool = 3000 would remove 2.8% of a beam's momentum over the run; the
-- applied current holds the mean plasma current, so the drag is balanced by a mean inductive field
-- and the beams' momentum is set by the instability. The momentum grid is uniform near p = 0 (cells
-- of width 0.07) and continues quadratically to |p| = 32.
-- Kinetic linear theory for the 1D Maxwell-Juttner pair beams: the fastest seeded mode is k = 1.0
-- with gamma = 0.120 omega_pe (omega_pe = sqrt(n0 e^2 / (epsilon0 m)) = 1, n0 the rest-frame
-- density per species); k = 0.5 grows at 0.085 and k >= 2 is stable. The theory applies to the ky =
-- 0 modes; the total field energy also contains the oblique modes.
-- Figures of merit (serendipity p2, 16 x 16 x 64 cells): the field energy grows at gamma = 0.084
-- over t = 34-64 and saturates at t = 79; at t = 85 the electron momentum is 1.044 of its initial
-- value and the electron kinetic energy (integral of (gamma - 1) f) 1.15 (instability heating);
-- number conserved to round-off (below 2e-13).

local Vlasov = G0.Vlasov

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_elc = 1.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.
mass_ion = 1.0 -- Positron mass.
charge_ion = 1.0 -- Positron charge.

n0 = 1.0 -- Reference number density.
T = 0.1 -- Temperature (units of mc^2).
Vx_drift = 0.5 -- Drift velocity (x-direction).
t_cool = 3000.0 -- Cooling time. 

alpha = 1.0e-3 -- Applied perturbation amplitude.
mode_init = -16 -- Initial mode to perturb.
mode_final = 16 -- Final mode to perturb.

-- Derived physical quantities (using normalized code units).
gamma = 1.0 / math.sqrt(1.0 - (Vx_drift * Vx_drift)) -- Gamma factor.
Vx_drift_SR = gamma * Vx_drift -- Relativistic drift velocity (x-direction).

-- Simulation parameters.
Nx = 16 -- Cell count (configuration space: x-direction).
Ny = 16 -- Cell count (configuration space: y-direction).
Nvx = 64 -- Cell count (velocity space: vx-direction).
Lx = 4.0 * pi -- Domain size (configuration space: x-direction); two wavelengths of the fastest growing mode.
Ly = 10.0 -- Domain size (configuration space: y-direction).
kx = 2.0*pi/Lx -- Smallest wavenumber (largest wavelength) in the x-domain.
ky = 2.0*pi/Ly -- Smallest wavenumber (largest wavelength) in the y-domain. 
vx_max = 32.0 -- Domain boundary (velocity space: vx-direction).
nonuniform_v_pow = 2.0 -- Quadratic velocity map.
poly_order = 2 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 85.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { -0.5 * Lx, -0.5 * Ly },
  upper = { 0.5 * Lx, 0.5 * Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
    },
  },

  -- Electrons.
  elc = Vlasov.Species.new {
    modelID = G0.Model.SR,
    charge = charge_elc, mass = mass_elc,
    
    -- Velocity space grid.
    lower = { -1.0 },
    upper = { 1.0 },
    cells = { Nvx },

    mapc2pVel = { 
      -- vx mapping 
      { 
        vmap = function (t, xn)
          local vc = xn[1]
          local vp = 0.0

          local ncells = Nvx
          local v1, v2
          local pmin, pint, pmax, p0, vZero

          pmin = 0.07
          pint = 10.0
          pmax = vx_max

          if (vc < 0.0) then 
            v1 = pmin*(-1*vc)*ncells+vx_max*vc^nonuniform_v_pow
            vp = -v1;
          else
            v1 = pmin*vc*ncells+vx_max*vc^nonuniform_v_pow
            vp = v1;
          end
          return vp
        end
      },
    },

    -- Initial conditions.
    numInit = 1,
    projections = {
      {
        projectionID = G0.Projection.LTE,

        densityInit = function (t, xn)
          local x, y = xn[1], xn[2]
          math.randomseed(0)
          local n = n0
          for i = mode_init, mode_final do 
            if (i ~= 0) then 
              for j = mode_init, mode_final do 
                n = n + alpha*math.random()*math.cos(kx*i*x + ky*j*y + 2.0 * pi * math.random())
              end
            end
          end
          return n
        end,
        temperatureInit = function (t, xn)
          return T 
        end,
        driftVelocityInit = function (t, xn)
          return Vx_drift_SR 
        end,

        correctAllMoments = true,
        useLastConverged = true
      },
    },

    radiation = {
      radiationID = G0.VMRadiation.Compton, 
      coolingTime = t_cool, 
      p0 = 0.0, 
    },

    evolve = true, -- Evolve species?
    diagnostics = { G0.Moment.M0, G0.Moment.M1 }
  },

  -- Positrons.
  ion = Vlasov.Species.new {
    modelID = G0.Model.SR,
    charge = charge_ion, mass = mass_ion,
    
    -- Velocity space grid.
    lower = { -1.0 },
    upper = { 1.0 },
    cells = { Nvx },

    mapc2pVel = { 
      -- vx mapping 
      { 
        vmap = function (t, xn)
          local vc = xn[1]
          local vp = 0.0

          local ncells = Nvx
          local v1, v2
          local pmin, pint, pmax, p0, vZero

          pmin = 0.07
          pint = 10.0
          pmax = vx_max

          if (vc < 0.0) then 
            v1 = pmin*(-1*vc)*ncells+vx_max*vc^nonuniform_v_pow
            vp = -v1;
          else
            v1 = pmin*vc*ncells+vx_max*vc^nonuniform_v_pow
            vp = v1;
          end
          return vp
        end
      },
    },

    -- Initial conditions.
    numInit = 1,
    projections = {
      {
        projectionID = G0.Projection.LTE,

        densityInit = function (t, xn)
          return n0
        end,
        temperatureInit = function (t, xn)
          return T 
        end,
        driftVelocityInit = function (t, xn)
          return -Vx_drift_SR 
        end,

        correctAllMoments = true,
        useLastConverged = true
      },
    },

    radiation = {
      radiationID = G0.VMRadiation.Compton, 
      coolingTime = t_cool, 
      p0 = 0.0, 
    },

    evolve = true, -- Evolve species?
    diagnostics = { G0.Moment.M0, G0.Moment.M1 }
  },

  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]
      math.randomseed(0)
      local Ex = 0.0 -- Total electric field (x-direction).
      local Ey = 0.0 -- Total electric field (y-direction).
      for i = mode_init, mode_final do
        if (i ~= 0) then
          for j = mode_init, mode_final do
            local amp, phase = math.random(), math.random()
            local k2 = (kx*i)*(kx*i) + (ky*j)*(ky*j)
            local s = alpha*gamma*amp*math.sin(kx*i*x + ky*j*y + 2.0 * pi * phase)/k2
            Ex = Ex - (kx*i)*s
            Ey = Ey - (ky*j)*s
          end
        end
      end
      local Ez = 0.0 -- Total electric field (z-direction).

      local Bx = 0.0 -- Total magnetic field (x-direction).
      local By = 0.0 -- Total magnetic field (y-direction).
      local Bz = 0.0 -- Total magnetic field (z-direction).

      return Ex, Ey, Ez, Bx, By, Bz, 0.0, 0.0
    end,

    appliedCurrent = function (t, xn)
      local Jx = 2.0*n0*Vx_drift_SR
      return Jx, 0.0, 0.0
    end,

    sigma = function (t, xn)
      local x, y = xn[1], xn[2]
      -- hyperbolic tanh profile for damping EM waves near y boundaries
      return -(math.tanh(y-1) - math.tanh(y+1))
    end,
    
    evolve = true, -- Evolve field?
    elcErrorSpeedFactor = 0.0,
    mgnErrorSpeedFactor = 0.0
  }
}

vlasovApp:run()