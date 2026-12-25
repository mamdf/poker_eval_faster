# Repository Guidelines

Cython hand evaluator with a Python API and the `poker-eval` CLI. Usage, build and release steps: [README.md](README.md).

## Build and test

```bash
uv sync --extra dev
uv run python -m pytest tests -q
```

- The `.c` files in `poker_eval_faster/eval_cython/` are generated but committed: installs and wheels build
  without Cython and compile them as they are. After editing a `.pyx` or `.pxd`, run
  `uv run python setup.py build_ext --inplace` and commit the `.c` too.
- A new extension module goes in `EXTENSION_NAMES` (`setup.py`).

## Conventions

- Keep small Python wrappers in `main.py` and performance-critical loops in `eval_cython/`.
- Card ids are `1..52` in `int32` arrays; strings are rank plus suit (`Ac`, `Th`).
- Most Cython kernels do not validate their input and bounds checks are off; validate in the Python API.
- Cover every behavior change in `tests/test_<feature>.py`. For a speed-sensitive path, also add or update a
  benchmark in `benchmarks/` rather than weakening correctness tests.
- Commits: short imperative summaries, often in Spanish.

## Data

Git tracks `poker_eval_faster/data/HandRanks.dat.gz`; an uncompressed `HandRanks.dat` beside it is ignored by git and
takes precedence. One of the two is required at import. Packaging of the data files is declared in both
`pyproject.toml` (`package-data`) and `MANIFEST.in`.
