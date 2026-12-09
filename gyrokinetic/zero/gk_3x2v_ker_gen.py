"""Generate restructured copies of generated (Maxima) 3x2v p1 gyrokinetic GPU kernels.

The kernels in gyrokinetic/ker/ are straight-line code. Inlined unchanged into the specialized 3x2v p1 GPU
updaters, several of them need more than 255 registers and spill to local memory. This script reads the
generated sources (never edits them) and writes private headers with restructured copies:

- statement schedule (volume and LBO diffusion kernels): every statement is copied verbatim; only their order
  changes, within all read/write dependencies on local variables, and compiler memory barriers are inserted
  between groups of output updates so that outputs are committed and inputs reloaded instead of kept in
  registers. Every assigned value is the same expression of the same operands as in the generated kernel.
- sum-factorized surface evaluation (collisionless flux kernels): the evaluation of the left and right
  distribution functions at the surface quadrature nodes (JfL_quad, JfR_quad) is replaced by a restriction to
  the face followed by contractions over the outer (configuration) and inner (velocity) surface directions of
  the tensor-product gkhyb basis. The coefficients are computed in 50-digit arithmetic and rounded once; the
  replaced statements are checked against the generated coefficients. Every other statement, in particular
  the phase-space velocity alpha_quad and the upwind flux, is copied verbatim.

usage: python3 -I gk_3x2v_ker_gen.py --repo <gkeyll root> --write    (write the headers into gyrokinetic/zero)
       python3 -I gk_3x2v_ker_gen.py --repo <gkeyll root> --check    (fail if a header is out of date)
       python3 -I gk_3x2v_ker_gen.py --repo <gkeyll root> --wrap <function> --out <file.cu>  (dev harness)
"""
import argparse
import hashlib
import itertools
import re
import sys
from decimal import Decimal, getcontext
from pathlib import Path

getcontext().prec = 50

BARRIER = 'asm volatile("" ::: "memory");'
IDENT_RE = re.compile(r'[A-Za-z_]\w*')
DECL_RE = re.compile(r'^(?:const\s+)?(?:double|int|long)\s*(\*?)\s*(.*)$', re.S)
ASSIGN_RE = re.compile(r'^([A-Za-z_]\w*)\s*(?:\[\s*(\d+)\s*\])?\s*(\+=|-=|=)\s*(.*)$', re.S)
NOT_VARS = {'double', 'const', 'int', 'long', 'return', 'if', 'else', 'pow', 'fabs', 'fmax', 'fmin', 'sqrt',
      'struct', 'fma'}
SIG_RE = re.compile(r'GKYL_CU_DH\s+double\s+(\w+)\s*\((.*?)\)\s*\{', re.S)


# ---------------------------------------------------------------------------------------------------------------
# Parsing of a generated function body into statements with def/use sets.

class Stmt:
  def __init__(self, text, kind, defs=(), uses=(), sink=False, children=None, cond=None):
    self.text, self.kind = text, kind
    self.defs, self.uses = set(defs), set(uses)
    self.sink = sink
    self.children = children
    self.cond = cond


def extract(src, fname):
  """Parameter text and body text of the function fname in the generated source src."""
  for m in SIG_RE.finditer(src):
    if m.group(1) != fname:
      continue
    depth, i = 1, m.end()
    while depth:
      depth += (src[i] == '{') - (src[i] == '}')
      i += 1
    return ' '.join(m.group(2).split()), src[m.end():i - 1]
  raise SystemExit(f'{fname} not found')


def split_top(body):
  """Top-level statements of a block: ('simple', text) or ('if', (condition, [block texts]))."""
  out, i, n = [], 0, len(body)
  while i < n:
    while i < n and body[i].isspace():
      i += 1
    if i >= n:
      break
    if re.match(r'if\s*\(', body[i:]):
      j = body.index('(', i)
      depth, k = 0, j
      while True:
        depth += (body[k] == '(') - (body[k] == ')')
        k += 1
        if depth == 0:
          break
      cond, blocks = body[j:k], []
      k = body.index('{', k)
      while True:
        depth, m = 0, k
        while True:
          depth += (body[m] == '{') - (body[m] == '}')
          m += 1
          if depth == 0:
            break
        blocks.append(body[k + 1:m - 1])
        em = re.match(r'\s*else\s*\{', body[m:])
        if not em:
          i = m
          break
        k = m + em.end() - 1
      out.append(('if', (cond, blocks)))
      continue
    depth, k = 0, i
    while True:
      c = body[k]
      depth += (c in '({') - (c in ')}')
      k += 1
      if c == ';' and depth == 0:
        break
    out.append(('simple', ' '.join(body[i:k].split())))
    i = k
  return out


def refs(expr, local):
  """Local variables read by expr: 'name', 'name[k]' (constant index) or 'name[*]'."""
  res = set()
  for m in re.finditer(r'(?<![\w.])([A-Za-z_]\w*)(\s*\[\s*(\d+)\s*\])?', expr):
    name = m.group(1)
    if name in NOT_VARS or local.get(name) not in ('scalar', 'array'):
      continue
    if local[name] == 'array':
      res.add(f'{name}[{m.group(3)}]' if m.group(3) is not None else f'{name}[*]')
    else:
      res.add(name)
  return res


def split_decl(rest):
  parts, depth, cur = [], 0, ''
  for ch in rest.rstrip(';'):
    depth += (ch in '({') - (ch in ')}')
    if ch == ',' and depth == 0:
      parts.append(cur.strip())
      cur = ''
    else:
      cur += ch
  parts.append(cur.strip())
  return parts


def parse(body, local, outputs):
  """Statements of a block; local maps names to 'scalar'|'array'|'alias' (extended in place); outputs holds
    the names whose element writes are outputs of the function."""
  stmts = []
  for kind, payload in split_top(re.sub(r'//[^\n]*', '', body)):
    if kind == 'if':
      cond, blocks = payload
      children = [parse(b, dict(local), outputs) for b in blocks]
      defs, uses, sink = set(), refs(cond, local), False
      for ch in children:
        for s in ch:
          defs |= {d for d in s.defs if d.split('[')[0] in local}
          uses |= {u for u in s.uses if u.split('[')[0] in local}
          sink |= s.sink
      # A definition on one path keeps the previous value on the other: it also reads what it defines.
      stmts.append(Stmt('', 'if', defs, uses | defs, sink, children, cond))
      continue
    text = payload
    if text.startswith('return'):
      stmts.append(Stmt(text, 'return', (), refs(text[6:], local), True))
      continue
    dm = DECL_RE.match(text)
    if dm and not ASSIGN_RE.match(text.rstrip(';')):
      is_ptr, rest = dm.group(1), dm.group(2)
      if is_ptr:
        name = IDENT_RE.match(rest).group(0)
        target = re.search(r'&\s*([A-Za-z_]\w*)', rest).group(1)
        local[name] = 'alias'
        if target in outputs:
          outputs.add(name)
        stmts.append(Stmt(text, 'decl'))
        continue
      parts = split_decl(rest)
      if len(parts) == 1 and '=' in parts[0] and '{' not in parts[0]:
        name = IDENT_RE.match(parts[0]).group(0)
        if '[' in parts[0].split('=')[0]:
          raise SystemExit(f'unsupported declaration: {text[:100]}')
        local[name] = 'scalar'
        stmts.append(Stmt(text, 'assign', {name}, refs(parts[0].split('=', 1)[1], local)))
        continue
      for p in parts:
        local[IDENT_RE.match(p).group(0)] = 'array' if '[' in p.split('=')[0] else 'scalar'
      stmts.append(Stmt(text, 'decl'))
      continue
    am = ASSIGN_RE.match(text.rstrip(';'))
    if not am:
      raise SystemExit(f'unsupported statement: {text[:100]}')
    name, idx, op, expr = am.groups()
    if name in outputs:
      target = f'{name}[{idx}]'
      stmts.append(Stmt(text, 'out', {target}, refs(expr, local) | ({target} if op != '=' else set()), True))
      continue
    if local.get(name) not in ('scalar', 'array'):
      raise SystemExit(f'assignment to non-local {name}: {text[:100]}')
    target = f'{name}[{idx}]' if idx is not None else name
    stmts.append(Stmt(text, 'assign', {target}, refs(expr, local) | ({target} if op != '=' else set())))
  return stmts


def overlaps(a, b):
  if a == b:
    return True
  ba, bb = a.split('[')[0], b.split('[')[0]
  return ba == bb and (a.endswith('[*]') or b.endswith('[*]'))


def dependencies(stmts):
  """preds[i]: statements that must precede i (read after write, write after read, write after write);
    cons[j]: statements reading a value statement j writes."""
  preds = [set() for _ in stmts]
  cons = [set() for _ in stmts]
  last_def, readers = {}, {}
  for i, s in enumerate(stmts):
    for u in s.uses:
      for d, j in last_def.items():
        if overlaps(d, u):
          preds[i].add(j)
          cons[j].add(i)
    for d in s.defs:
      for k, j in last_def.items():
        if overlaps(k, d):
          preds[i].add(j)
      for k, rs in readers.items():
        if overlaps(k, d):
          preds[i] |= rs
    for u in s.uses:
      readers.setdefault(u, set()).add(i)
    for d in s.defs:
      last_def[d] = i
      readers[d] = set()
    preds[i].discard(i)
    for j in range(len(stmts)):
      cons[j].discard(j)
  return preds, cons


def sink_into_ifs(stmts):
  """Move assignments whose values are read only by a following if statement into each of its blocks."""
  while True:
    moved = False
    for t, s in enumerate(stmts):
      if s.kind != 'if':
        continue
      movable = []
      for i in range(t - 1, -1, -1):
        c = stmts[i]
        if c.kind != 'assign':
          continue
        users = [j for j in range(i + 1, len(stmts)) if c.defs & stmts[j].uses or c.defs & stmts[j].defs]
        if users and all(j == t or j in movable for j in users):
          movable.append(i)
      if movable:
        moved_stmts = [stmts[i] for i in sorted(movable)]
        for ch in s.children:
          ch[0:0] = moved_stmts
        moved_defs = set().union(*(m.defs for m in moved_stmts))
        s.uses = (s.uses - moved_defs) | set().union(*(m.uses for m in moved_stmts))
        stmts = [x for i, x in enumerate(stmts) if i not in set(movable)]
        moved = True
        break
    if not moved:
      return stmts


def schedule(stmts, cluster_fanout):
  """Statement order: declarations first; then output statements one at a time, the next being the one with
    the fewest statements still to emit, each preceded by those statements. A statement brings along its
    cluster: statements joined through values read by at most cluster_fanout statements (e.g. the three
    velocity-mode terms sharing one f/J value). Inside a group the emission is greedy: fewest net new live
    values, then the newest operands, then the consumer closest to ready, then source order."""
  preds, cons = dependencies(stmts)
  n = len(stmts)
  done, order, born = [False] * n, [], {}
  for i, s in enumerate(stmts):
    if s.kind == 'decl':
      done[i] = True
      order.append(i)
  parent = list(range(n))

  def find(x):
    while parent[x] != x:
      parent[x] = parent[parent[x]]
      x = parent[x]
    return x
  for j, cs in enumerate(cons):
    if stmts[j].kind == 'assign' and 0 < len(cs) <= cluster_fanout:
      for c in cs:
        if stmts[c].kind == 'assign':
          parent[find(c)] = find(j)
  members = {}
  for i in range(n):
    members.setdefault(find(i), []).append(i)

  def closure(i):
    res, stack = set(), [i]
    while stack:
      k = stack.pop()
      if done[k] or k in res:
        continue
      res.add(k)
      stack.extend(preds[k])
      stack.extend(m for m in members[find(k)] if not stmts[m].sink)
    return res

  users_left = [len(c) for c in cons]
  prods = [set() for _ in stmts]
  for j, cs in enumerate(cons):
    for c in cs:
      prods[c].add(j)

  def emit_set(group):
    group = set(group)
    while group:
      ready = [i for i in group if all(done[q] for q in preds[i])]

      def key(i):
        births = len(stmts[i].defs) if users_left[i] else 0
        kills = sum(len(stmts[j].defs) for j in prods[i] if users_left[j] == 1)
        newest = max((born.get(j, -1) for j in prods[i]), default=-1)
        missing = min((sum(1 for q in preds[c] if not done[q] and q != i) for c in cons[i] if c in group),
               default=n)
        return (births - kills, -newest, missing, i)
      i = min(ready, key=key)
      group.remove(i)
      done[i] = True
      born[i] = len(order)
      order.append(i)
      for j in prods[i]:
        users_left[j] -= 1

  remaining = [i for i, s in enumerate(stmts) if s.sink and s.kind != 'return']
  while remaining:
    best = min(remaining, key=lambda i: (len(closure(i)), i))
    emit_set(closure(best))
    remaining.remove(best)
  for i in range(n):
    if not done[i]:
      emit_set(closure(i))
  return order


def emit(stmts, order, barrier_every, cluster_fanout, indent='  '):
  lines, nout = [], 0
  for i in order:
    s = stmts[i]
    if s.kind == 'if':
      lines.append(f'{indent}if {s.cond} {{')
      for b, blk in enumerate(s.children):
        if b:
          lines.append(f'{indent}}} else {{')
        lines.extend(emit(blk, schedule(blk, cluster_fanout), barrier_every, cluster_fanout, indent + '  '))
      lines.append(f'{indent}}}')
      continue
    lines.append(indent + s.text)
    if s.kind == 'out':
      nout += 1
      if barrier_every and nout % barrier_every == 0:
        lines.append(indent + BARRIER)
  return lines


def outputs_of(params):
  outs = set()
  for p in params.split(','):
    if 'GKYL_RESTRICT' in p or ('*' in p and 'const' not in p):
      outs.add(IDENT_RE.findall(p)[-1])
  return outs


def scheduled_body(params, body, barrier_every, cluster_fanout):
  stmts = sink_into_ifs(parse(body, {}, outputs_of(params)))
  return '\n'.join(emit(stmts, schedule(stmts, cluster_fanout), barrier_every, cluster_fanout))


COL_STRIDE = 'GK_3X2V_KER_COL_STRIDE'


def shared_column_body(params, body, barrier_every, cluster_fanout, arrays, volatile_inputs):
  """scheduled_body (without if statements), with the elements of the local arrays named in arrays kept in a
    shared-memory column of the calling thread, sf_col[slot*GK_3X2V_KER_COL_STRIDE], instead of registers, and
    the column and the input arrays named in volatile_inputs accessed as volatile, so that the code generator
    keeps the order of the schedule (it may not reorder volatile accesses). A slot is reused after the last
    read of its value (interval colouring over the statement order). Storing a double and reading it back is
    exact. Returns the body and the number of slots."""
  stmts = parse(body, {}, outputs_of(params))
  if any(s.kind == 'if' for s in stmts):
    raise SystemExit('shared_column_body: if statements unsupported')
  order = schedule(stmts, cluster_fanout)
  last_use = {}
  for t, i in enumerate(order):
    for u in stmts[i].uses:
      if u.split('[')[0] in arrays:
        last_use[u] = t
  slot_of, free, freed, nslots = {}, [], set(), 0
  col = '((volatile double *)sf_col)'
  elem_re = re.compile(r'(?<![\w.])(' + '|'.join(arrays) + r')\[(\d+)\]')
  input_re = re.compile(r'(?<![\w.])(' + '|'.join(volatile_inputs) + r')\[(\d+)\]')
  rewritten = {}
  for t, i in enumerate(order):
    s = stmts[i]
    for e, lu in last_use.items():  # values last read by an earlier statement free their slots
      if lu < t and e in slot_of and e not in freed:
        freed.add(e)
        free.append(slot_of[e])
    free.sort()
    for d in sorted(s.defs):
      if d.split('[')[0] not in arrays:
        continue
      if d in slot_of:
        raise SystemExit(f'shared_column_body: {d} assigned twice')
      if d not in last_use:
        raise SystemExit(f'shared_column_body: {d} never read')
      if free:
        slot_of[d] = free.pop(0)
      else:
        slot_of[d] = nslots
        nslots += 1
    if s.kind in ('assign', 'out'):
      text = elem_re.sub(
        lambda m: f'{col}[{slot_of[m.group(0)]}*{COL_STRIDE}]' if m.group(0) in slot_of else m.group(0),
        s.text)
      text = input_re.sub(lambda m: f'((const volatile double *){m.group(1)})[{m.group(2)}]', text)
      rewritten[i] = Stmt(text, s.kind, s.defs, s.uses, s.sink)
  final = [rewritten.get(i, stmts[i]) for i in range(len(stmts))]
  return '\n'.join(emit(final, order, barrier_every, cluster_fanout)), nslots


def barrier_body(params, body, before):
  """Source order, with a barrier before the first statement assigning each array named in before."""
  stmts = parse(body, {}, outputs_of(params))
  lines, seen = [], set()
  for s in stmts:
    if s.kind == 'if':
      raise SystemExit('barrier_body: if statements unsupported')
    name = s.text.split('[')[0].split('=')[0].strip()
    if s.kind == 'assign' and name in before and name not in seen:
      seen.add(name)
      lines.append('  ' + BARRIER)
    lines.append('  ' + s.text)
  if seen != set(before):
    raise SystemExit(f'barrier_body: arrays not found: {set(before) - seen}')
  return '\n'.join(lines)


# ---------------------------------------------------------------------------------------------------------------
# Sum-factorized evaluation of the distribution function at the surface quadrature nodes (flux kernels).

def gkhyb_modes(repo):
  """Exponents (per dimension 0..4: 0, 1 or 2) of each of the 48 gkhyb 3x2v p1 basis functions."""
  src = (repo / 'core/ker/basis/basis_eval_gkhyb.c').read_text()
  body = src.split('eval_3x2v_gkhyb_p1(const double *z, double *b )')[1].split('}')[0]
  res = []
  for m in re.finditer(r'b\[(\d+)\] = (.*?);', body):
    terms = m.group(2).replace(' ', '')
    e = [0] * 5
    for d in range(5):
      if f'(z{d}*z{d})' in terms:
        e[d] = 2
      elif re.search(rf'z{d}\b', terms):
        e[d] = 1
    res.append(tuple(e))
  if len(res) != 48 or len(set(res)) != 48:
    raise SystemExit('unexpected gkhyb 3x2v p1 basis')
  return res


def legendre(e, x):
  """Orthonormal Legendre polynomial of degree e on [-1, 1] at x, in Decimal arithmetic."""
  x = Decimal(x)
  if e == 0:
    return 1 / Decimal(2).sqrt()
  if e == 1:
    return (Decimal(3) / 2).sqrt() * x
  return (Decimal(5) / 2).sqrt() * (3 * x * x - 1) / 2


GAUSS = {2: [-1 / Decimal(3).sqrt(), 1 / Decimal(3).sqrt()],
    3: [-(Decimal(3) / 5).sqrt(), Decimal(0), (Decimal(3) / 5).sqrt()]}
VPAR = 3  # the p2 direction of the gkhyb basis


def ndeg(d):
  return 3 if d == VPAR else 2


class Lin:
  """Linear combination of array elements (name[k]) with double coefficients, for reading generated
    expressions such as -(0.27*JfL[47])+0.15*(JfL[42]+JfL[41])."""
  def __init__(self, d=None):
    self.d = d or {}

  @staticmethod
  def of(o):
    return o if isinstance(o, Lin) else Lin({'1': float(o)})

  def __add__(self, o):
    o, r = Lin.of(o), dict(self.d)
    for k, v in o.d.items():
      r[k] = r.get(k, 0.0) + v
    return Lin(r)
  __radd__ = __add__

  def __neg__(self):
    return Lin({k: -v for k, v in self.d.items()})

  def __sub__(self, o):
    return self + (-Lin.of(o))

  def __rsub__(self, o):
    return Lin.of(o) + (-self)

  def __mul__(self, o):
    o = Lin.of(o)
    if set(o.d) == {'1'}:
      return Lin({k: v * o.d['1'] for k, v in self.d.items()})
    if set(self.d) == {'1'}:
      return o * self
    raise SystemExit('nonlinear expression')
  __rmul__ = __mul__

  def __pos__(self):
    return self


class ArrSym:
  def __init__(self, name):
    self.name = name

  def __getitem__(self, k):
    return Lin({f'{self.name}[{k}]': 1.0})


def linear_coeffs(expr, name):
  """The 48 coefficients of name[0..47] in a generated linear expression (Python-evaluable C syntax)."""
  if not re.fullmatch(r'[\s\d.eE+\-*()\[\]A-Za-z_]*', expr) or set(IDENT_RE.findall(expr)) - {name, 'e', 'E'}:
    raise SystemExit(f'unexpected surface expression: {expr[:80]}')
  lin = eval(expr, {'__builtins__': {}}, {name: ArrSym(name)})  # arithmetic on a whitelisted expression
  row = [0.0] * 48
  for k, v in Lin.of(lin).d.items():
    if k != '1':
      row[int(k.split('[')[1][:-1])] = v
  return row


def fma_chain(terms):
  """terms: [(coefficient float, operand text)] -> nested fma expression, first term innermost."""
  terms = [(c, x) for c, x in terms if c != 0.0]
  if not terms:
    return '0.0'
  expr = f'{terms[0][0]!r}*{terms[0][1]}'
  for c, x in terms[1:]:
    expr = f'fma({c!r}, {x}, {expr})'
  return expr


def flux_body(repo, params, body, face_dir):
  """Flux kernel body with JfL_quad/JfR_quad evaluated by restriction + outer/inner contractions."""
  modes = gkhyb_modes(repo)
  surf = [d for d in range(5) if d != face_dir]
  outer = [d for d in surf if d < 3]
  inner = [d for d in surf if d >= 3]
  sides = {'JfL': Decimal(1), 'JfR': Decimal(-1)}
  surf_modes = list(itertools.product(*[range(ndeg(d)) for d in surf]))
  outer_modes = list(itertools.product(*[range(ndeg(d)) for d in outer]))
  inner_modes = list(itertools.product(*[range(ndeg(d)) for d in inner]))
  mode_index = {e: k for k, e in enumerate(modes)}

  def full(e_face, sm):
    e = [0] * 5
    e[face_dir] = e_face
    for d, v in zip(surf, sm):
      e[d] = v
    return mode_index[tuple(e)]

  stmts = split_top(re.sub(r'//[^\n]*', '', body))
  # node tuples of the generated rows, in order, matched against the tensor nodes
  node_list = list(itertools.product(*[range(ndeg(d)) for d in surf]))

  def exact_row(side, node):
    row = []
    for e in modes:
      v = legendre(e[face_dir], sides[side])
      for j, d in enumerate(surf):
        v *= legendre(e[d], GAUSS[ndeg(d)][node[j]])
      row.append(v)
    return row
  exact = {(s, t): exact_row(s, t) for s in sides for t in node_list}

  out_lines, count, emitted_restrict, current_outer = [], {'JfL': 0, 'JfR': 0}, False, None
  nodes_seen = []
  for kind, text in stmts:
    if kind != 'simple':
      raise SystemExit('flux_body: unexpected control flow')
    m = re.match(r'(JfL|JfR)_quad = (.*);$', text)
    if not m or ('JfL[' not in m.group(2) and 'JfR[' not in m.group(2)):
      out_lines.append('  ' + text)
      continue
    side, expr = m.group(1), m.group(2).strip()
    divisor = ''
    dm = re.fullmatch(r'\((.*)\)\s*(/vmap_prime_[lr]\[0\])', expr)
    if dm:
      expr, divisor = dm.group(1), dm.group(2)
    row = linear_coeffs(expr, side)
    scale = max(abs(c) for c in row)
    node = min(node_list, key=lambda t: max(abs(Decimal(row[k]) - exact[(side, t)][k]) for k in range(48)))
    err = max(abs(Decimal(row[k]) - exact[(side, node)][k]) for k in range(48)) / Decimal(scale)
    if err > Decimal('4e-15'):
      raise SystemExit(f'flux_body: {side} row {count[side]} matches no tensor node (rel err {err:.2e})')
    count[side] += 1
    o_node = tuple(node[surf.index(d)] for d in outer)
    i_node = tuple(node[surf.index(d)] for d in inner)
    if not emitted_restrict:
      # face restriction: g[s] = sum over the face-direction degree of phi(e, +-1) f[k(e, s)]
      for sname, xf in sides.items():
        for si, sm in enumerate(surf_modes):
          terms = [(float(legendre(e, xf)), f'{sname}[{full(e, sm)}]') for e in range(ndeg(face_dir))]
          out_lines.append(f'  const double sf_g{sname[2]}{si} = {fma_chain(terms)};')
      emitted_restrict = True
    if o_node != current_outer:
      if o_node in [n_[0] for n_ in nodes_seen]:
        raise SystemExit('flux_body: nodes not grouped by outer node')
      current_outer = o_node
      for sname in sides:
        for ii, im in enumerate(inner_modes):
          terms = []
          for om in outer_modes:
            w = Decimal(1)
            for j, d in enumerate(outer):
              w *= legendre(om[j], GAUSS[ndeg(d)][o_node[j]])
            sm = tuple(om[outer.index(d)] if d in outer else im[inner.index(d)] for d in surf)
            terms.append((float(w), f'sf_g{sname[2]}{surf_modes.index(sm)}'))
          out_lines.append(f'  const double sf_h{sname[2]}{"".join(map(str, o_node))}_{ii} = '
                  f'{fma_chain(terms)};')
    nodes_seen.append((o_node, i_node, side))
    terms = []
    for ii, im in enumerate(inner_modes):
      v = Decimal(1)
      for j, d in enumerate(inner):
        v *= legendre(im[j], GAUSS[ndeg(d)][i_node[j]])
      terms.append((float(v), f'sf_h{side[2]}{"".join(map(str, o_node))}_{ii}'))
    value = fma_chain(terms)
    out_lines.append(f'  {side}_quad = ({value}){divisor};' if divisor else f'  {side}_quad = {value};')
  if count['JfL'] != len(node_list) or count['JfR'] != len(node_list):
    raise SystemExit(f'flux_body: expected {len(node_list)} nodes per side, got {count}')
  return '\n'.join(out_lines)


# ---------------------------------------------------------------------------------------------------------------
# What to restructure and how.

def specs():
  """(header, ker source, function, transform, options)."""
  dg, lbo, fl = 'dg_gyrokinetic', 'lbo_gyrokinetic', 'gk_collisionless_flux'
  res = [('gkyl_dg_gyrokinetic_3x2v_ker_cu_priv.h', f'{dg}/dg_gyrokinetic_vol_3x2v_ser_p1.c',
      'dg_gyrokinetic_vol_3x2v_ser_p1', 'barrier', ('alphay', 'alphaz', 'alphavpar')),
     ('gkyl_dg_gyrokinetic_3x2v_ker_cu_priv.h', f'{dg}/dg_gyrokinetic_no_by_vol_3x2v_ser_p1.c',
      'dg_gyrokinetic_no_by_vol_3x2v_ser_p1', 'barrier', ('alphavpar',))]
  for fn, src, opts in [
    ('lbo_gyrokinetic_diff_notmapped_surfvpar_3x2v_ser_p1', 'lbo_gyrokinetic_diff_surfvpar_3x2v_ser_p1.c', (24, 6)),
    ('lbo_gyrokinetic_diff_notmapped_surfmu_3x2v_ser_p1', 'lbo_gyrokinetic_diff_surfmu_3x2v_ser_p1.c', (24, 6)),
    ('lbo_gyrokinetic_diff_mapped_surfmu_3x2v_ser_p1', 'lbo_gyrokinetic_diff_surfmu_3x2v_ser_p1.c', (24, 6)),
    ('lbo_gyrokinetic_diff_mapped_boundary_surfvpar_3x2v_ser_p1',
    'lbo_gyrokinetic_diff_boundary_surfvpar_3x2v_ser_p1.c', (24, 6)),
    ('lbo_gyrokinetic_diff_mapped_boundary_surfmu_3x2v_ser_p1',
    'lbo_gyrokinetic_diff_boundary_surfmu_3x2v_ser_p1.c', (24, 6)),
  ]:
    res.append(('gkyl_lbo_gyrokinetic_3x2v_ker_cu_priv.h', f'{lbo}/{src}', fn, 'schedule', opts))
  # The mapped vpar diffusion kernel must hold the 48 surface factors of half the velocity modes at once
  # (each f/J value feeds three of them). They live in a shared-memory column of the thread, and the
  # column and the distribution functions are accessed as volatile, so the code generator keeps the
  # schedule's order (otherwise it hoists later factors and spills).
  res.append(('gkyl_lbo_gyrokinetic_3x2v_ker_cu_priv.h', f'{lbo}/lbo_gyrokinetic_diff_surfvpar_3x2v_ser_p1.c',
        'lbo_gyrokinetic_diff_mapped_surfvpar_3x2v_ser_p1', 'shared',
        (24, 6, ('phaseFacl', 'phaseFacr'), ('fl', 'fc', 'fr'))))
  for model in ('', 'no_by_'):
    for kind in ('', 'edge_'):
      for d, x in enumerate('xyz'):
        fn = f'gk_collisionless_flux_{model}{kind}surf{x}_3x2v_ser_p1'
        res.append(('gkyl_gk_collisionless_flux_3x2v_ker_cu_priv.h', f'{fl}/{fn}.c', fn, 'flux', d))
    fn = f'gk_collisionless_flux_{model}surfvpar_3x2v_ser_p1'
    res.append(('gkyl_gk_collisionless_flux_3x2v_ker_cu_priv.h', f'{fl}/{fn}.c', fn, 'flux', VPAR))
  return res


def restructured(repo, spec):
  header, rel, fname, transform, opts = spec
  src = (repo / 'gyrokinetic/ker' / rel).read_text()
  params, body = extract(src, fname)
  if transform == 'barrier':
    new_body = barrier_body(params, body, opts)
  elif transform == 'schedule':
    new_body = scheduled_body(params, body, *opts)
  elif transform == 'shared':
    new_body, nslots = shared_column_body(params, body, *opts)
    if nslots:
      params = params + ', double *GKYL_RESTRICT sf_col'
    return params, new_body, nslots
  else:
    new_body = flux_body(repo, params, body, opts)
  return params, new_body, 0


HEADER_INTRO = {
  'gkyl_dg_gyrokinetic_3x2v_ker_cu_priv.h':
    'the electrostatic volume kernels of the collisionless gyrokinetic equation, with a compiler memory\n'
    '// barrier between the terms of the directions, so that the RHS is committed and the distribution\n'
    '// function reloaded between them instead of all being kept in registers.',
  'gkyl_lbo_gyrokinetic_3x2v_ker_cu_priv.h':
    'the diffusion surface kernels of the gyrokinetic LBO operator, with the statements reordered so that\n'
    '// each intermediate is consumed soon after it is computed, and compiler memory barriers between groups of\n'
    '// RHS updates.',
  'gkyl_gk_collisionless_flux_3x2v_ker_cu_priv.h':
    'the collisionless surface flux kernels, with the distribution function evaluated at the surface\n'
    '// quadrature nodes by a restriction to the face followed by contractions over the configuration and the\n'
    '// velocity directions of the surface (coefficients computed in 50-digit arithmetic and rounded once),\n'
    '// instead of one 48-term sum per node. Every other statement is the generated one.',
}


def sha256(path):
  with open(path, 'rb') as f:
    return hashlib.file_digest(f, 'sha256').hexdigest()


def function_text(name, params, body):
  return (f'__device__ __forceinline__ static double\n{name}({params})\n{{\n{body}\n}}\n')


def headers(repo):
  by_header = {}
  for spec in specs():
    by_header.setdefault(spec[0], []).append(spec)
  out = {}
  for header, group in by_header.items():
    guard_includes = ['#include <gkyl_util.h>', '#include <math.h>']
    if 'flux' in header:
      guard_includes += ['#include <gkyl_dg_geom.h>', '#include <gkyl_gk_dg_geom.h>']
    lines = [
      '// clang-format off',
      '// Generated by gyrokinetic/zero/gk_3x2v_ker_gen.py from the ker/ files named below: generated; do not edit.',
      '// Private header, not for direct use in user code; CUDA C++ only. Restructured copies of',
      '// ' + HEADER_INTRO[header],
      '// Each function has the signature of the generated kernel whose name follows gk_3x2v_ker_.',
      '// Sources (sha256):',
    ]
    for spec in sorted({s[1] for s in group}):
      lines.append(f'//   gyrokinetic/ker/{spec} {sha256(repo / "gyrokinetic/ker" / spec)}')
    lines += ['#pragma once', '', *guard_includes, '',
         '// The generated kernels declare variables some of them never use (diagnostics 177 and 550).',
         '#pragma nv_diag_suppress 177', '#pragma nv_diag_suppress 550', '']
    if any(spec[3] == 'shared' for spec in group):
      lines += ['// Threads per block of a kernel calling a function with a shared-memory column (sf_col: the',
           '// address of the calling thread\'s first slot, slot s at sf_col[s*GK_3X2V_KER_COL_STRIDE]).',
           f'enum {{ {COL_STRIDE} = 128 }};', '']
    for spec in group:
      params, body, nslots = restructured(repo, spec)
      if spec[3] == 'shared':
        lines += [f'// Number of shared-memory column slots of gk_3x2v_ker_{spec[2]}.',
             f'enum {{ GK_3X2V_KER_{spec[2].upper()}_NUM_COL = {nslots} }};', '']
      lines.append(function_text(f'gk_3x2v_ker_{spec[2]}', params, body))
    lines += ['#pragma nv_diag_default 177', '#pragma nv_diag_default 550', '']
    out[header] = '\n'.join(lines)
  return out


def wrapper_tu(repo, fname):
  for spec in specs():
    if spec[2] != fname:
      continue
    params, body, nslots = restructured(repo, spec)
    params_shown = params.rsplit(',', 1)[0] if nslots else params
    args, nptr, nscal = [], 0, 0
    for p in [q.strip() for q in params_shown.split(',') if q.strip()]:
      p = ' '.join(p.replace('GKYL_RESTRICT', '').split())
      if '*' in p:
        args.append(f'reinterpret_cast<{p[:p.rindex("*")].strip()} *>(P[{nptr}] + 64 * i)')
        nptr += 1
      elif p.startswith(('const int', 'int')):
        args.append(f'(int)S[{nscal}]')
        nscal += 1
      else:
        args.append(f'S[{nscal}]')
        nscal += 1
    includes = '#include <gkyl_util.h>\n#include <math.h>\n#include <gkyl_dg_geom.h>\n#include <gkyl_gk_dg_geom.h>\n'
    smem = ''
    if nslots:
      includes += f'enum {{ {COL_STRIDE} = 128 }};\n'
      smem = f'  __shared__ double sf_col_smem[{nslots} * {COL_STRIDE}];\n'
      args.append('&sf_col_smem[threadIdx.x]')
    return (includes + function_text(f'gk_3x2v_ker_{fname}', params, body) +
        '\n__global__ void __launch_bounds__(128)\nw_k(double *const *P, const double *S, double *ret)\n{\n'
        + smem +
        '  long i = threadIdx.x + blockIdx.x * (long)blockDim.x;\n'
        f'  ret[i] = gk_3x2v_ker_{fname}({", ".join(args)});\n}}\n')
  raise SystemExit(f'{fname} is not restructured')


def check(repo, header_dir):
  """Regenerate every header in memory and compare it byte for byte with the one in header_dir, and compare
    the sha256 recorded in each header with the current ker/ sources. Returns the list of problems."""
  problems = []
  for name, text in headers(repo).items():
    path = header_dir / name
    if not path.exists():
      problems.append(f'{name}: missing')
      continue
    with open(path, 'rb') as f:
      current = f.read()
    if current != text.encode():
      problems.append(f'{name}: differs from the regenerated header')
    for rel, digest in re.findall(r'^//   gyrokinetic/ker/(\S+) ([0-9a-f]{64})$', current.decode(errors='replace'),
                   re.M):
      if not (repo / 'gyrokinetic/ker' / rel).exists() or sha256(repo / 'gyrokinetic/ker' / rel) != digest:
        problems.append(f'{name}: recorded sha256 of gyrokinetic/ker/{rel} does not match the source')
    print(f'{name}: sha256 {sha256(path)}')
  return problems


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--repo', default=Path(__file__).resolve().parents[2], type=Path)
  ap.add_argument('--write', action='store_true', help='write the headers into gyrokinetic/zero')
  ap.add_argument('--check', action='store_true',
          help='regenerate in memory and compare with the headers and their recorded input hashes')
  ap.add_argument('--header-dir', type=Path, help='directory of the headers to check (default gyrokinetic/zero)')
  ap.add_argument('--wrap', help='write a test translation unit for one function (stack-floor measurements)')
  ap.add_argument('--out', type=Path)
  a = ap.parse_args()
  if a.wrap:
    a.out.write_text(wrapper_tu(a.repo, a.wrap))
    return
  if a.write:
    for name, text in headers(a.repo).items():
      (a.repo / 'gyrokinetic/zero' / name).write_text(text)
  if a.check:
    problems = check(a.repo, a.header_dir or a.repo / 'gyrokinetic/zero')
    for problem in problems:
      print('CHECK FAILED:', problem)
    if problems:
      sys.exit(1)
    print('check passed: every header equals its regeneration and records the current ker/ sha256')


if __name__ == '__main__':
  main()
