# AGENTS.md

Guidance for coding agents (and people) working in this repository. It holds what rarely
changes; the README, CONTRIBUTING.md, docstrings and code hold the rest.

## What this is

aperta is a Python library for multi-modal accessibility analysis: networks, OD pairs, routing,
travel costs, accessibility metrics, calibration and traffic flows. Pure algorithms on
numpy / pandas / scipy / numba, region-agnostic, with no project-specific file layouts or data
schemas. Code in `src/aperta/`, tests in `tests/`, runnable notebooks in `examples/`, Sphinx
docs in `docs/` (built on ReadTheDocs). Overview and workflow: [README.md](README.md).

## Status

Pre-1.0 alpha. Version 0.5 replaces most of the routing and OD internals (see the README's
"Status"). Until it ships, fix bugs in the 0.4 code, but ask before adding new API to modules
that 0.5 replaces.

## Standards

- **Library-grade.** Every behavior change comes with tests; public API changes are deliberate
  and kept slim. Semantic versioning; before 1.0, breaking changes are allowed in minor
  releases.
- **Changelog.** Every user-visible change gets an entry under `## [Unreleased]` in
  [CHANGELOG.md](CHANGELOG.md) (Added / Changed / Fixed / Removed), saying what changed and
  why it matters to a user.
- **Dependencies.** Permissive licences only (MIT, BSD, Apache 2.0); optional features go into
  extras (`osm`, `topo`, `h3`) rather than the core dependencies.
- **Errors.** Raise the exceptions in `aperta.errors` (`ContextError`, `DataError`,
  `ProcessingError`) rather than bare `ValueError`.
- **Style.** Lines up to 100 characters (ruff). In prose, "aperta" is lowercase except where
  orthography forces a capital; American English.

## Checks

```bash
pip install -e '.[osm,topo,h3,dev]'
python -m unittest discover -s tests -t .   # tests
ruff check src/ tests/ && ruff format src/ tests/
mypy --config-file pyproject.toml
```

CI (`.github/workflows/test.yml`) runs ruff, mypy, and the tests on Python 3.12 and 3.13.
Pre-commit hooks (`pre-commit install`, plus `pre-commit install --hook-type pre-push`) run
ruff and jupytext on commit, mypy and the tests on push.

## Notebooks

Examples are jupytext pairs (`.py` + `.ipynb`): edit either side and sync with
`jupytext --sync <file>`. Example notebooks ship with their executed outputs; re-run them
before committing changes to them. Details: [CONTRIBUTING.md](CONTRIBUTING.md).
