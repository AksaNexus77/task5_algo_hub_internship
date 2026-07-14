# Contributing

Thanks for considering a contribution to this project. It started as Week 5
of the AlgoHub ML Internship, but is structured to be maintainable as a
real codebase.

## Getting started

1. Fork the repo and clone your fork.
2. Set up the environment: `make install` (or `run.sh` / `run.bat`).
3. Create a branch: `git checkout -b feature/your-feature-name`.
4. Install the pre-commit hooks: `pre-commit install`.

## Development workflow

- Run the full pipeline with `make pipeline` before touching model code, so
  you have a baseline to compare against.
- Run tests with `make test` before opening a PR — all tests must pass.
- Run `make lint` and `make format` to keep the codebase consistent with
  Black/isort/flake8.
- Keep functions small and single-purpose; prefer composition over deeply
  nested conditionals.
- Add or update tests for any behavioral change in `src/`, `api/`, or `app/`.

## Commit messages

Use clear, imperative commit messages, e.g. `Add macro-F1 scoring to the search`
rather than `updated stuff`.

## Pull requests

- Describe what changed and why.
- Reference any related issue.
- Include before/after metrics if you changed the model or training pipeline
  (the leaderboard in `models/leaderboard.csv` is a good source).

## Reporting bugs

Open an issue with:
- Steps to reproduce
- Expected vs. actual behavior
- Python version and OS

Thanks for helping improve the project!
