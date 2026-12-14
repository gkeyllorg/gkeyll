-- Sod shock tube for a neutral gas with LBO collisions with the PKPM system of equations (1x,
-- normalized parallel velocity w = v_par/xi) on a nonuniform velocity grid:
-- rt_pkpm_neut_lbo_sodshock_1x with the velocity map of
-- vlasov/creg/rt_vlasov_nonuniformv_neut_bgk_sodshock_1x1v.c.
-- Density 1 and pressure 1 on the left, density 1/8 and pressure 1/10 on the right, at rest. The
-- collision frequency puts the mean free path at about one cell, so the solution follows the Euler
-- Sod solution of a gas with three degrees of freedom (PKPM carries the perpendicular temperature),
-- adiabatic index 5/3, with the discontinuities smoothed over a few mean free paths. A static
-- magnetic field along x sets the field direction.
-- The quadratic velocity map w = vx_lin z + (vx_max - vx_lin) z |z| of the computational grid z in
-- [-1, 1] clusters the cells at w = 0: the 16 cells are 0.34 wide at the origin and 1.66 wide at
-- |w| = 8 (1 on the uniform grid). The map is continuous and linear in each cell, and the
-- distributions are stored with its Jacobian. The LBO recovers across two cells of unequal width on
-- the physical cells, and its diffusion rate, 9 nu vtsq (2/dw)^2 with the width dw of the narrowest
-- cells, sets the time step here.
-- Exact solution at t = 0.1: shock at x = 0.684, contact at 0.584, post-shock density 0.230,
-- velocity 0.841.
-- Figures of merit (128 x 16 cells), from the cell averages of frame 1: the shock and the contact,
-- located where the density n crosses the midpoint of its exact jump, sit at 0.684 and 0.576; the
-- mean over the cells in the middle half of the post-shock plateau (the plateau lies between the
-- exact contact and shock) is 0.234 in density and 0.847 in velocity; the density L1 error (the
-- mean over the cells of |n - n_exact|) is 0.014. rt_pkpm_neut_lbo_sodshock_1x, on the uniform grid
-- with the same cell counts, gives the same figures by the same measures.

local Vlasov = G0.Vlasov

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_neut = 1.0 -- Neutral mass.
charge_neut = 0.0 -- Neutral charge.

nl = 1.0 -- Left number density.
Tl = 1.0 -- Left temperature.
nr = 0.125 -- Right number density.
Tr = 0.8 -- Right temperature.
nu = 100.0 -- Collision frequency.
vt = math.sqrt(Tl / mass_neut) -- Thermal velocity (left).
B0 = 1.0 -- Magnetic field along x (sets the field direction b).

-- Simulation parameters.
Nx = 128 -- Cell count (configuration space: x-direction).
Nvx = 16 -- Cell count (velocity space: normalized parallel velocity w).
Lx = 1.0 -- Domain size (configuration space: x-direction).
vx_max = 8.0 -- Domain boundary (velocity space: w = v_par/xi).
vx_lin = 2.0 -- Velocity map: slope at the origin.
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 0.1 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate integrated L2 norm of distribution function.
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
  lower = { 0.0 },
  upper = { Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coordinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Neutrals.
  neut = Vlasov.PKPMSpecies.new {
    charge = charge_neut, mass = mass_neut,

    kinetic = {
      -- Velocity space grid (computational).
      lower = { -1.0 },
      upper = { 1.0 },
      cells = { Nvx },

      -- Quadratic velocity map: finest cells at the origin, stretching to the domain boundary.
      mapc2pVel = {
        {
          vmap = function (t, xn)
            local wc = xn[1]
            return vx_lin * wc + (vx_max - vx_lin) * wc * math.abs(wc)
          end
        }
      },

      -- Initial conditions.
      numInit = 1,
      projections = {
        {
          projectionID = G0.Projection.Func,

          init = function (t, xn)
            local w = xn[2]

            local F = math.exp(-0.5 * w * w) / math.sqrt(2.0 * pi) -- Normalized Maxwellian in w = v_par/xi.

            return F, F, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
          end
        }
      },

      collisions = {
        collisionID = G0.Collisions.LBO,

        selfNu = function (t, xn)
          return nu
        end
      },

      bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }
    },

    fluid = {
      -- Initial conditions.
      init = function (t, xn)
        local x = xn[1]

        local n = 0.0
        local T = 0.0
        if x < 0.5 * Lx then
          n = nl -- Left number density.
          T = Tl -- Left temperature.
        else
          n = nr -- Right number density.
          T = Tr -- Right temperature.
        end
        local rho = mass_neut * n -- Mass density.
        local E = 1.5 * n * T -- Total energy density (at rest).

        return rho, 0.0, 0.0, 0.0, E
      end,

      bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }
    },

    evolve = true -- Evolve species?
  },

  -- Field.
  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    -- Initial conditions function.
    init = function (t, xn)
      return 0.0, 0.0, 0.0, B0, 0.0, 0.0, 0.0, 0.0
    end,

    evolve = false, -- Evolve field?
    elcErrorSpeedFactor = 0.0,
    mgnErrorSpeedFactor = 0.0,

    bcx = { lower = { type = G0.FieldBc.bcCopy }, upper = { type = G0.FieldBc.bcCopy } }
  }
}

vlasovApp:run()
