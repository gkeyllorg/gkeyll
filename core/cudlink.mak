# -*- makefile-gmake -*-

# Separate nvcc device-link units of a shared library.
#
# nvcc -shared -rdc=true device-links all relocatable device code (RDC) of a library into one
# module. A group of RDC objects may instead be device-linked into a module of its own only if
# it is closed:
#  - Direct references: no object outside the group references a device symbol the group
#    defines, and the group references none defined outside it. nvlink enforces this: such a
#    dependency is an "Undefined reference" error when the units are linked.
#  - Indirect calls: no device function pointer crosses the group boundary. nvlink bounds the
#    stack and registers of a kernel making an indirect call by the candidate callees of its
#    own unit, so a call into another unit can overflow the stack silently. gkyl_dg_eqn
#    (core hyper_dg -> vlasov/gyrokinetic kernels) and gkyl_wv_eqn (vlasov -> moments wv_*)
#    dispatch cross subsystems this way, which keeps core, moments' wave equations, vlasov and
#    gyrokinetic in one unit. Nothing checks this automatically: a group must own the
#    function-pointer tables it calls through, filled and called only by its own kernels.
#  - No device runtime: a group is linked with --cudadevrt none (one device runtime module,
#    in the main unit, per library).
# Every RDC object is in exactly one unit; a second copy would define its host registration
# (__cudaRegisterLinkedBinary_*) twice. Non-RDC (-rdc=false) objects carry complete cubins
# and nvlink skips them. Small groups get -compress-all (nvcc compresses only large
# fatbinaries by default).
#
# $(call gkyl_cu_dlink,<dir>,<group variables>,<link objects>), a recipe: device-links, for
# each group variable G (shell globs of objects), the objects of G into <dir>/G.o, and all
# other <link objects> into <dir>/main.o. <dir>/*.lst list the objects of each unit.
# $(call gkyl_cu_dlink_objs,<dir>,<group variables>) lists the outputs; link them into the
# library with nvcc -shared -nodlink.

GKYL_CU_DLINK_FLAGS = -arch=sm_${CUDA_ARCH} --compiler-options="-fPIC"

define gkyl_cu_dlink
	$(MKDIR_P) $(1)
	: > $(1)/grouped.lst
	$(foreach g,$(2),ls -1 $($(g)) > $(1)/$(g).lst && $(CC) -dlink $(GKYL_CU_DLINK_FLAGS) --cudadevrt none -Xfatbin -compress-all -o $(1)/$(g).o $$(cat $(1)/$(g).lst) && cat $(1)/$(g).lst >> $(1)/grouped.lst && ) true
	ls -1 $(3) | grep -vxF -f $(1)/grouped.lst > $(1)/main.lst
	$(CC) -dlink $(GKYL_CU_DLINK_FLAGS) -o $(1)/main.o $$(cat $(1)/main.lst)
endef

gkyl_cu_dlink_objs = $(1)/main.o $(foreach g,$(2),$(1)/$(g).o)
