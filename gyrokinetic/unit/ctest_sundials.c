#include <acutest.h>
#include <math.h>

#ifdef GKYL_HAVE_SUNDIALS
#include <sundials/sundials_context.h>
#include <nvector/nvector_serial.h>
#include <nvector/nvector_manyvector.h>
#include <arkode/arkode_erkstep.h>
#include <arkode/arkode.h>

// Test the installed SUNDIALS libraries without Gkeyll's vector adapter.
static int
rhs(sunrealtype time, N_Vector state, N_Vector rate, void *ctx)
{
  N_VScale(-1., state, rate);
  return 0;
}

static void
test_sundials_ho(void)
{
  SUNContext ctx = NULL;
  TEST_ASSERT(SUNContext_Create(SUN_COMM_NULL, &ctx) == SUN_SUCCESS);
  N_Vector state = N_VNew_Serial(4, ctx), extra = N_VNew_Serial(2, ctx);
  TEST_ASSERT(state && extra);
  N_VConst(1., state);
  N_VScale(2., state, state);
  TEST_CHECK(N_VGetLength(state) == 4);
  TEST_CHECK(N_VDotProd(state, state) == 16.);
  N_VAddConst(state, -1., state);
  N_VConst(3., extra);

  // Compose native serial vectors and check the linked ManyVector implementation.
  N_Vector nvectors[] = {state, extra};
  N_Vector combined = N_VNew_ManyVector(2, nvectors, ctx);
  TEST_ASSERT(combined != NULL);
  N_Vector output = N_VClone(combined);
  TEST_ASSERT(output != NULL);
  N_VConst(1., output);
  TEST_CHECK(N_VGetLength(combined) == 6);
  TEST_CHECK(N_VDotProd(combined, combined) == 22.);
  TEST_CHECK(N_VL1Norm(combined) == 10.);
  TEST_CHECK(fabs(N_VWrmsNorm(combined, output) - sqrt(22. / 6.)) < 1e-12);

  // Solve y'=-y to verify ARKODE's context, vector, and stepping linkage.
  N_VConst(1., combined);
  void *stepper = ERKStepCreate(rhs, 0., combined, ctx);
  TEST_ASSERT(stepper != NULL);
  TEST_ASSERT(ARKodeSetFixedStep(stepper, 0.001) == 0);
  TEST_ASSERT(ARKodeSStolerances(stepper, 1e-8, 1e-10) == 0);
  sunrealtype tout;
  TEST_ASSERT(ARKodeEvolve(stepper, 0.1, output, &tout, ARK_NORMAL) == 0);
  TEST_CHECK(fabs(tout - 0.1) < 1e-12);
  TEST_CHECK(fabs(N_VMaxNorm(output) - exp(-0.1)) < 1e-12);
  TEST_CHECK(fabs(N_VL1Norm(output) - 6. * exp(-0.1)) < 1e-12);

  ARKodeFree(&stepper);
  N_VDestroy(output);
  N_VDestroy(combined);
  N_VDestroy(extra);
  N_VDestroy(state);
  TEST_CHECK(SUNContext_Free(&ctx) == SUN_SUCCESS);
}
#endif

TEST_LIST = {
#ifdef GKYL_HAVE_SUNDIALS
  {"test_sundials_ho", test_sundials_ho},
#endif
  {NULL, NULL}
};
