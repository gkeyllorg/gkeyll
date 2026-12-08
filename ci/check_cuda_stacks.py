#!/usr/bin/env python3
"""Check the per-thread stacks of the CUDA kernels of Gkeyll libraries.

The CUDA driver reserves the largest stack of the kernels a process has launched
for every thread the device can hold resident (84 SMs x 1536 threads on an RTX
A6000, 108 x 2048 on an A100, 132 x 2048 on an H100 SXM), whatever the size of
the problem: a 32 KB stack holds 7 GB of an A100. The device linker sizes the
stack of a kernel over its whole device call graph, in which an indirect call
(through a function pointer) reaches every address-taken function of the same
PTX prototype; a double and a pointer have the same PTX type. A cycle in that
graph leaves the stack UNKNOWN: the kernel then runs with the current stack
limit (1 KB by default), and a deeper call chain overflows it.

The script reads `cuobjdump --dump-resource-usage` of each library and
  - fails if a kernel has an UNKNOWN stack,
  - fails if --max-stack is given and a kernel has a larger stack,
  - lists the largest stacks with the memory the driver reserves for them.

Usage:
  ci/check_cuda_stacks.py cuda-build/vlasov/libg0vlasov.so
  ci/check_cuda_stacks.py --top 20 --threads 129024 LIB...
  ci/check_cuda_stacks.py --max-stack 32768 LIB...

The exit status is 1 if a check fails (2 if cuobjdump cannot read a library).
"""

import argparse
import re
import shutil
import subprocess
import sys

# Resident threads of an A100 (108 SMs x 2048): the default for the reservations.
A100_THREADS = 108 * 2048


def kernel_stacks(lib):
  """(name, registers, stack) of each kernel of a library; stack is None if UNKNOWN."""
  out = subprocess.run(
    ["cuobjdump", "--dump-resource-usage", lib], capture_output=True, text=True
  )
  if out.returncode != 0:
    sys.exit(f"cuobjdump failed on {lib}: {out.stderr.strip()}")
  rows, name = [], None
  for line in out.stdout.splitlines():
    m = re.search(r"Function (\S+):", line)
    if m:
      name = m.group(1)
      continue
    m = re.search(r"REG:(\d+) STACK:(\S+)", line)
    if m and name:
      stack = None if m.group(2) == "UNKNOWN" else int(m.group(2))
      rows.append((name, int(m.group(1)), stack))
      name = None
  return rows


def strip_params(name):
  """A demangled name without its trailing parameter list."""
  if not name.endswith(")"):
    return name
  depth = 0
  for i in range(len(name) - 1, -1, -1):
    depth += {")": 1, "(": -1}.get(name[i], 0)
    if depth == 0:
      return name[:i]
  return name


def demangle(names):
  """Readable kernel names (without the static-linkage prefix and the parameters)."""
  names = [re.sub(r"^__nv_static_\w+?_(?=_Z\d)", "", n) for n in names]
  if names and shutil.which("c++filt"):
    out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True)
    names = out.stdout.splitlines()
  return [strip_params(n) for n in names]


def main():
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("libs", nargs="+", help="shared libraries or objects with device code")
  parser.add_argument("--top", type=int, default=10, help="number of largest stacks to list")
  parser.add_argument(
    "--threads",
    type=int,
    default=A100_THREADS,
    help=f"resident threads for the reservations (default {A100_THREADS}, an A100)",
  )
  parser.add_argument("--max-stack", type=int, help="largest stack allowed, in bytes")
  args = parser.parse_args()

  failed = False
  for lib in args.libs:
    rows = kernel_stacks(lib)
    unknown = [r for r in rows if r[2] is None]
    known = sorted((r for r in rows if r[2] is not None), key=lambda r: -r[2])
    print(f"{lib}: {len(rows)} kernels")
    for name in demangle([r[0] for r in unknown]):
      print(f"  UNKNOWN stack (cycle in the device call graph): {name}")
      failed = True
    if args.max_stack is not None:
      over = [r for r in known if r[2] > args.max_stack]
      for r, name in zip(over, demangle([r[0] for r in over])):
        print(f"  stack {r[2]} B above --max-stack {args.max_stack}: {name}")
        failed = True
    top = known[: args.top]
    for r, name in zip(top, demangle([r[0] for r in top])):
      reserve = r[2] * args.threads / 2**30
      print(f"  {r[2]:7d} B  {reserve:6.2f} GiB  reg {r[1]:3d}  {name}")
  return 1 if failed else 0


if __name__ == "__main__":
  sys.exit(main())
