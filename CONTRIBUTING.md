# Contributing

Thank you for contributing to algo-energy-trading. Please read this guide before opening a PR.

## Setup

```bash
git clone https://github.com/your-org/algo-energy-trading.git
cd algo-energy-trading
make install-dev
```

This installs all dependencies and activates pre-commit hooks.

## Workflow

1. Branch from `dev` (not `main`): `git checkout -b feat/my-feature dev`
2. Make your changes with tests
3. Ensure `make lint` and `make test` pass locally
4. Open a PR against `dev` with a [Conventional Commit](https://www.conventionalcommits.org/) title
5. A maintainer will review — CI must be green before merge

## Standards

- All new code must have type annotations
- All new modules must have unit tests (≥ 70% coverage enforced in CI)
- No credentials, data files, or model artefacts committed — see `.gitignore`
- Notebook outputs must be stripped before committing (handled by pre-commit hook)

## Marking integration tests

Tests that call real external APIs (ECMWF, NOMADS, DWD) must be marked:

```python
@pytest.mark.integration
def test_fetch_ecmwf_real():
    ...
```

These are skipped in CI by default and only run when credentials are available.

