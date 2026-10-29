# Security & Privacy

This document is the honest, technical account of PrePro Auto's trust boundaries.
It is written for the developer evaluating whether to run this on their data.

## Threat model & intended deployment

PrePro Auto is designed as a **single-user, local-machine tool** (and an
optionally self-hosted, single-tenant service). The trust boundary is:

> The person running the server is the same person whose data and expressions
> are being processed.

It is **not** designed to safely execute expressions from *untrusted* third
parties (i.e. it is not a hostile multi-tenant code sandbox). If you expose the
workbench to users you do not trust, run each instance in its own isolated
container/VM with no secrets, no network egress, and a non-privileged user.

## The expression evaluator

The Transform → Expression feature evaluates a single pandas expression so power
users can do one-off feature engineering (e.g. `df["revenue"] - df["cost"]`).

**Mechanism (be precise, because this matters to reviewers):**

**The namespace is the primary control.** The expression does NOT see the real
`pandas` and `numpy` modules. Handing those over hands over their whole
submodule graph, and every module in it carries its own imports as ordinary,
non-underscore attributes — `pd.compat.os` *is* the `os` module, so
`pd.compat.os.spawnv(...)` would be arbitrary code execution no matter how many
method names were denied. Instead the sandbox builds curated read-only
namespaces (`_build_pd_namespace` / `_build_np_namespace`) holding only vetted
callables and constants: `pd.to_numeric`, `pd.cut`, `np.log1p`, `np.where`, and
so on. Anything not listed does not exist inside an expression, so module
traversal has nowhere to start. `__builtins__` is likewise replaced with a
15-name allowlist.

**The syntax tree is the second control**, covering attributes resolved on real
pandas/numpy *objects* (`df`, a Series, an ndarray), which carry their own
escape hatches:

1. The input is parsed with `ast.parse(expr, mode="eval")`. A statement — an
   assignment, an import, a loop — is a `SyntaxError` in expression mode and is
   rejected there, with a pointed message for the common `df[...] = ...` mistake.
   Validation runs on the **syntax tree**, not on the raw text, which is why a
   keyword argument (`errors="coerce"`) and a column named `important_flag` are
   both legal: an `=` inside a call is not an assignment, and a string literal is
   data, not code.
2. The tree is then walked and rejected if it contains:
   - `Lambda`, `Await`, `NamedExpr` (walrus), or any comprehension/generator —
     these are how a callable or a loop gets smuggled into an expression;
   - a `Name` in the blocked set (`eval`, `exec`, `open`, `compile`,
     `globals`/`locals`, `getattr`/`setattr`/`delattr`, `input`, `breakpoint`,
     `__import__`, `vars`, `memoryview`, `exit`, `quit`);
   - an `Attribute` whose name starts with `_` (all dunder and private traversal,
     including `__class__`/`__globals__`);
   - an `Attribute` naming a module or the import machinery (`os`, `sys`,
     `subprocess`, `compat`, `core`, `io`, `lib`, `util`, `testing`, `npyio`, …);
   - an `Attribute` in the blocked set: `.eval`/`.query` (they parse strings as
     code with real builtins), `.apply`/`.applymap`/`.pipe` (they execute an
     arbitrary callable), `.system`/`.popen`, `.plot`/`.style` (they reach
     matplotlib and an exporting Styler), `.dump`/`.dumps` (pickle to disk),
     `ExcelWriter`/`HDFStore`/`DataSource`, and the pandas/numpy file surface;
   - an `Attribute` matching a file-API *prefix* — `read_*`, `save*`, `write*`,
     `open*`, and `to_*` outside an allowlist of in-memory conversions
     (`to_numeric`, `to_datetime`, `to_dict`, `to_numpy`, …). Prefix rules exist
     because an enumerated list keeps missing entries: `np.savez` was denied
     while `np.savez_compressed` was not.
   `.map`, `.agg` and `.transform` are deliberately **allowed**: with lambdas and
   comprehensions blocked, the only callables reachable are the safe builtins and
   pd/np functions, so dict-maps and named aggregations (`"mean"`) work.
3. It is evaluated with `eval()` against the curated namespace described above —
   `df`, the vetted `pd`/`np` surfaces, and the safe builtins (`abs`, `min`,
   `max`, `round`, `len`, `sum`, `sorted`, `str`, `int`, `float`, `bool`,
   `list`, `dict`, `range`, `zip`) — with `__builtins__` replaced.
4. Length is capped (2000 chars).

The same validator guards the `filter_expr` preset condition, the metric counter,
and every expression an LLM proposes — an AI-generated expression gets no more
trust than a hand-typed one.

**Honest limitations.**

- A curated namespace plus an AST denylist raises the bar substantially but is
  **not** a guarantee against a determined adversary who controls the
  expression — Python `eval` hardening is inherently best-effort. The object-
  attribute layer is still a denylist, so a future pandas/numpy version could
  add a method that reaches new surface from a DataFrame or an ndarray.
- There is **no CPU or memory limit**. An expression like `np.ones((10**6,
  10**6))` or `9**9**9` can exhaust the machine's resources. This is a
  denial-of-service against yourself on a local single-user tool, not a
  confidentiality or integrity breach.

Because the intended trust boundary is single-user/local, this is an acceptable
design for that context. For untrusted input, isolate at the OS level as above.
A future hardening option is to move evaluation to a separate, sandboxed
subprocess (seccomp/nsjail) with resource limits — tracked on the roadmap.

## Data privacy (AI features)

The preprocessing engine is fully local and makes no network calls. The
**optional** AI layer is the only component that uses the network, and only when
you configure a provider key. When enabled it sends column names, dtypes, a few
sample values per column, and a 2-row before/after preview — never the full
dataset.

Two controls (see `app/core/config.py`):

- `LLM_MASK_PII` (default `True`): redacts emails, phone numbers, long IDs and
  card-like numbers, and fully masks samples from PII-named columns, before any
  value leaves the machine.
- `LLM_SEND_VALUES` (default `True`): set `False` to send **no** raw values —
  only names, dtypes and aggregate descriptors.

For **zero** network egress, leave AI disabled or point it at a local
OpenAI-compatible endpoint (e.g. Ollama).

API keys are held **in memory** when set via the notebook or the UI. The `.env`
option persists keys in plaintext on disk — fine for a personal machine, never
on a shared or hosted deployment.

## Reporting a vulnerability

Please open a security advisory or issue at
https://github.com/Chilliflex/prepro_auto . Do not include exploit details in a
public issue for unpatched, high-severity findings; request a private channel
first.
