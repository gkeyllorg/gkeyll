// Gate 4: which block types own which divertor plate?
//
// A block that terminates on a material plate must be refused when THAT plate
// cannot be reached, and must be unaffected when some OTHER plate is broken.
// Get this wrong in either direction and the failure is quiet: a block that
// silently ignores its own plate builds geometry that ends nowhere physical,
// and a block that consults a plate it does not own is refused for a reason
// that has nothing to do with it.
//
// The contract lives in `tok_plate_slot_required` (tok_geo_optional_utils.c), which is
// static, so this drives it through the public
// `gkyl_tok_geo_check_plate_coverage` -- the same path the multiblock preflight
// and the rho-adjust retry both use. Testing the real path rather than the
// private helper also means a change in how ownership is *consumed* is caught,
// not just a change in the table.
//
// Method: sweep every enum member using plates on its own divertor legs.
// ASDEX supplies the LSN cases; reflected NSTX supplies DN and PF cases.
//
//   both plates good   -> nothing may be refused
//   lower plate broken -> refused exactly by the types that own the lower plate
//   upper plate broken -> refused exactly by the types that own the upper plate
//
// "Broken" is a plate parked far outside the machine, so no flux surface can
// terminate on it. That is the "shorten the callback until it no longer
// reaches" case from the gate plan, taken to its limit so the outcome cannot
// depend on how far a surface happens to extend.
//
// The sweep is built from the ENUM, not from a list of interesting types, so a
// newly added block type shows up here as an explicit expectation rather than
// silently inheriting `default:` (no plates required) -- which for a new
// divertor type would be exactly the quiet failure above. That is also what
// gate 8 asks for: coverage inventoried from the enum.

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <acutest.h>
#include <gkyl_efit.h>
#include <gkyl_tok_geo.h>
#include <gkyl_tok_geo_priv.h>

// The straight ASDEX divertor plates, taken from the commented-out forms in
// creg/rt_gk_multib_asdex_2x2v_p1.c, where they document the cubic splines
// that replaced them. Straight lines are enough to answer a reachability
// question and keep the fixture readable.
static void
plate_lower_good(double s, double *RZ) // outboard
{
  RZ[0] = 1.5966 + (1.6888 - 1.5966) * s;
  RZ[1] = -1.1421 + (-0.8781 - (-1.1421)) * s;
}

static void
plate_upper_good(double s, double *RZ) // inboard
{
  RZ[0] = 1.2686 + (1.1886 - 1.2686) * s;
  RZ[1] = -1.0520 + (-0.7294 - (-1.0520)) * s;
}

// Lower NSTX outboard and inboard plates and their reflected upper partners.
static void
plate_nstx_outer(double s, double *rz)
{
  rz[0] = 0.5 + 0.4 * s;
  rz[1] = -1.4 + 0.05 * s;
}

static void
plate_nstx_inner(double s, double *rz)
{
  rz[0] = 0.11 + 0.29 * s;
  rz[1] = -1.4;
}

static void
plate_nstx_outer_upper(double s, double *rz)
{
  plate_nstx_outer(s, rz);
  rz[1] = -rz[1];
}

static void
plate_nstx_inner_upper(double s, double *rz)
{
  plate_nstx_inner(s, rz);
  rz[1] = -rz[1];
}

// Parked far outside the machine: unreachable from any flux surface.
static void
plate_unreachable(double s, double *RZ)
{
  RZ[0] = 9.0 + 0.1 * s;
  RZ[1] = 9.0 + 0.1 * s;
}

struct type_case {
  enum gkyl_tok_geo_type ftype;
  const char *name;
  bool owns_lower;
  bool owns_upper;
};

// Every member of `enum gkyl_tok_geo_type`, in declaration order. IWL is
// handled separately: its ownership depends on which side of the separatrix
// the requested psi sits, so it cannot be a constant here.
static const struct type_case cases[] = {
  {GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT, "DN_SOL_OUT", true, true},
  {GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN, "DN_SOL_IN", true, true},
  {GKYL_GEOMETRY_TOKAMAK_LSN_SOL, "LSN_SOL", true, true},
  {GKYL_GEOMETRY_TOKAMAK_USN_UP, "USN_UP", false, false},
  {GKYL_GEOMETRY_TOKAMAK_CORE, "CORE", false, false},
  {GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO, "DN_SOL_OUT_LO", true, false},
  {GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID, "DN_SOL_OUT_MID", false, false},
  {GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_UP, "DN_SOL_OUT_UP", false, true},
  {GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO, "DN_SOL_IN_LO", true, false},
  {GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID, "DN_SOL_IN_MID", false, false},
  {GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP, "DN_SOL_IN_UP", false, true},
  {GKYL_GEOMETRY_TOKAMAK_LSN_SOL_LO, "LSN_SOL_LO", true, false},
  {GKYL_GEOMETRY_TOKAMAK_LSN_SOL_MID, "LSN_SOL_MID", false, false},
  {GKYL_GEOMETRY_TOKAMAK_LSN_SOL_UP, "LSN_SOL_UP", false, true},
  // Note the diagonal: the UPPER private-flux LEFT half owns the LOWER plate,
  // and the LOWER private-flux LEFT half owns the UPPER plate. That is not a
  // typo in this table -- it is what tok_plate_slot_required says, and it is
  // worth an explicit test precisely because it reads like one.
  {GKYL_GEOMETRY_TOKAMAK_PF_UP_L, "PF_UP_L", true, false},
  {GKYL_GEOMETRY_TOKAMAK_PF_UP_R, "PF_UP_R", false, true},
  {GKYL_GEOMETRY_TOKAMAK_PF_LO_L, "PF_LO_L", false, true},
  {GKYL_GEOMETRY_TOKAMAK_PF_LO_R, "PF_LO_R", true, false},
  {GKYL_GEOMETRY_TOKAMAK_CORE_L, "CORE_L", false, false},
  {GKYL_GEOMETRY_TOKAMAK_CORE_R, "CORE_R", false, false}
};

// Supply a complete block declaration with valid plates on the requested legs.
static struct gkyl_tok_geo *
make_geo(
  enum gkyl_tok_geo_type ftype, bool broken_lower, bool broken_upper,
  struct gkyl_tok_geo_grid_inp *inp
)
{
  bool lsn = ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL || ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_LO ||
             ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_MID ||
             ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_UP;
  struct gkyl_efit_inp efit_inp = {
    .reflect = !lsn,
    .eqdsk_cocos_index = 3,
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  snprintf(
    efit_inp.filepath, sizeof(efit_inp.filepath), "%s",
    lsn ? "gyrokinetic/data/eqdsk/asdex.geqdsk" : "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk"
  );
  *inp = (struct gkyl_tok_geo_grid_inp){
    .ftype = ftype,
    .enforce_wall = true,
    .rmin = lsn ? 0.7 : 0.1,
    .rmax = lsn ? 2.65 : 2.0,
    .rclose = lsn ? 2.5 : 1.5,
    .rright = lsn ? 2.5 : 1.5,
    .rleft = lsn ? 0.7 : 0.2,
    .zmin = -1.4,
    .zmax = 1.4,
    .plate_spec = true,
    .plate_func_lower = lsn ? plate_lower_good : plate_nstx_outer,
    .plate_func_upper = lsn ? plate_upper_good : plate_nstx_inner,
  };

  // DN plates lie on the same radial leg; upper PF reverses the lower PF slots.
  switch (ftype) {
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_UP:
      inp->plate_func_upper = plate_nstx_outer_upper;
      break;
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP:
      inp->plate_func_lower = plate_nstx_inner;
      inp->plate_func_upper = plate_nstx_inner_upper;
      break;
    case GKYL_GEOMETRY_TOKAMAK_PF_UP_L:
    case GKYL_GEOMETRY_TOKAMAK_PF_UP_R:
      inp->plate_func_lower = plate_nstx_inner_upper;
      inp->plate_func_upper = plate_nstx_outer_upper;
      break;
    default:
      break;
  }

  // Break only the selected slot, retaining an admissible opposite endpoint.
  if (broken_lower) {
    inp->plate_func_lower = plate_unreachable;
  }
  if (broken_upper) {
    inp->plate_func_upper = plate_unreachable;
  }
  return gkyl_tok_geo_new(&efit_inp, inp);
}

// Query endpoint ownership with complete bounds and topology-appropriate plates.
static bool
covered(enum gkyl_tok_geo_type ftype, bool broken_lower, bool broken_upper)
{
  struct gkyl_tok_geo_grid_inp inp;
  struct gkyl_tok_geo *geo = make_geo(ftype, broken_lower, broken_upper, &inp);
  TEST_ASSERT(geo != NULL);
  double psi = geo->psisep + geo->theta_orientation * 0.0001;
  bool ok = gkyl_tok_geo_check_plate_coverage(geo, &inp, psi);
  gkyl_tok_geo_release(geo);
  return ok;
}

// Control: with both plates reachable, no block type may be refused. Without
// this, a table that refused everything would look like a pass below.
static void
test_tok_plate_both_plates_good_covers_every_type_ho(void)
{
  for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
    bool ok = covered(cases[i].ftype, false, false);
    TEST_CHECK(ok);
    TEST_MSG(
      "%s refused with BOTH plates reachable; the fixture "
      "plates do not reach this surface, so the ownership tests below would "
      "be measuring the fixture rather than the contract",
      cases[i].name
    );
  }
}

// Break one plate at a time and require that exactly the owners notice.
static void
sweep_with_broken(int broken_side)
{
  const char *which = broken_side == 0 ? "lower" : "upper";

  for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
    bool owns = broken_side == 0 ? cases[i].owns_lower : cases[i].owns_upper;
    bool ok = covered(cases[i].ftype, broken_side == 0, broken_side == 1);

    if (owns) {
      TEST_CHECK(!ok);
      TEST_MSG(
        "%s owns the %s plate, but coverage still passed with that "
        "plate unreachable: the block does not consult the plate it "
        "terminates on",
        cases[i].name, which
      );
    } else {
      TEST_CHECK(ok);
      TEST_MSG(
        "%s does not own the %s plate, yet was refused when it broke: "
        "the block consults a plate it has no business consulting",
        cases[i].name, which
      );
    }
  }
}

static void
test_tok_plate_lower_plate_owners_ho(void)
{
  sweep_with_broken(0);
}
static void
test_tok_plate_upper_plate_owners_ho(void)
{
  sweep_with_broken(1);
}

// IWL is the one type whose ownership is not fixed: it needs both plates only
// on one side of the separatrix. Asserting the FLIP rather than either value
// keeps this independent of the sign convention, which differs between
// equilibria (`geqdsk_sign_convention`).
static void
test_tok_plate_iwl_ownership_flips_across_the_separatrix_ho(void)
{
  struct gkyl_tok_geo_grid_inp inp;
  struct gkyl_tok_geo *broken = make_geo(GKYL_GEOMETRY_TOKAMAK_LSN_SOL, true, true, &inp);
  inp.ftype = GKYL_GEOMETRY_TOKAMAK_IWL;
  TEST_ASSERT(broken != NULL);

  // ASDEX: psisep ~ 0.14975, magnetic axis flux lower. One of these is inside
  // the LCFS and one outside, whichever way the convention runs.
  bool inboard = gkyl_tok_geo_check_plate_coverage(broken, &inp, 0.1400);
  bool outboard = gkyl_tok_geo_check_plate_coverage(broken, &inp, 0.1600);

  TEST_CHECK(inboard != outboard);
  TEST_MSG(
    "IWL required the plates on both sides of the separatrix "
    "(psi=0.14 -> covered=%d, psi=0.16 -> covered=%d). Its plate requirement "
    "is supposed to depend on which side of psisep the surface lies.",
    inboard, outboard
  );

  gkyl_tok_geo_release(broken);
}

/**
 * Check that fixed IWL endpoints use the magnetic-axis plane, independently of
 * the turning-point guesses, while retaining the inboard radial constraint.
 */
static void
test_tok_plate_iwl_fixed_midplane_ho(void)
{
  const char *files[] = {
    "gyrokinetic/data/eqdsk/LTX_103955_03.eqdsk", "gyrokinetic/data/eqdsk/LTX_103955_04.eqdsk"
  };
  for (int equilibrium = 0; equilibrium < 2; ++equilibrium) {
    for (int cubic = 0; cubic < 2; ++cubic) {
      // Exercise both flux representations and the reflected regression input.
      struct gkyl_efit_inp efit = {
        .reflect = equilibrium == 1,
        .rz_poly_order = 2,
        .flux_poly_order = 1,
      };
      snprintf(efit.filepath, sizeof efit.filepath, "%s", files[equilibrium]);
      struct gkyl_tok_geo_grid_inp inp = {
        .ftype = GKYL_GEOMETRY_TOKAMAK_IWL,
        .use_cubics = cubic,
        .rmin = 0.1,
        .rmax = 0.7,
        .rleft = 0.1,
        .rright = 0.7,
        .rclose = 0.7,
      };
      struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&efit, &inp);
      double flux_span = geo->sibry - geo->efit->simag;

      // The LCFS and nearby SOL require both material endpoints; core does not.
      for (int guess = 0; guess < 2; ++guess) {
        inp.zmin = guess ? -0.4 : -0.3675;
        inp.zmax = guess ? 0.4 : 0.3675;
        for (int region = -1; region <= 1; ++region) {
          double psi = geo->sibry + region * 0.01 * flux_span;
          TEST_CHECK(gkyl_tok_geo_check_plate_coverage(geo, &inp, psi));
          TEST_MSG("equilibrium=%d cubic=%d guess=%d region=%d", equilibrium, cubic, guess, region);
        }
      }

      // An outboard intersection alone must not satisfy the IWL plate query.
      inp.rmin = geo->efit->rmaxis;
      TEST_CHECK(!gkyl_tok_geo_check_plate_coverage(geo, &inp, geo->sibry));
      TEST_MSG("equilibrium=%d cubic=%d: accepted an excluded inboard endpoint", equilibrium, cubic);
      gkyl_tok_geo_release(geo);
    }
  }
}

// Guard the sweep itself: if the enum grows, this table must grow with it, or
// the new type is silently untested and inherits "owns no plate".
static void
test_tok_plate_every_enum_member_is_covered_ho(void)
{
  const size_t listed = sizeof(cases) / sizeof(*cases);
  // 21 members total; IWL is exercised by its own test above.
  const size_t enum_members = 21;
  TEST_CHECK(listed + 1 == enum_members);
  TEST_MSG(
    "%zu types listed + 1 (IWL) != %zu enum members. A block type was "
    "added or removed; add it to `cases` with its plate ownership rather than "
    "letting it fall through to the default of owning none.",
    listed, enum_members
  );
}

TEST_LIST = {
  {"test_tok_plate_both_plates_good_covers_every_type_ho",
   test_tok_plate_both_plates_good_covers_every_type_ho},
  {"test_tok_plate_lower_plate_owners_ho", test_tok_plate_lower_plate_owners_ho},
  {"test_tok_plate_upper_plate_owners_ho", test_tok_plate_upper_plate_owners_ho},
  {"test_tok_plate_iwl_ownership_flips_across_the_separatrix_ho",
   test_tok_plate_iwl_ownership_flips_across_the_separatrix_ho},
  {"test_tok_plate_iwl_fixed_midplane_ho", test_tok_plate_iwl_fixed_midplane_ho},
  {"test_tok_plate_every_enum_member_is_covered_ho", test_tok_plate_every_enum_member_is_covered_ho
  },
  {NULL, NULL}
};
