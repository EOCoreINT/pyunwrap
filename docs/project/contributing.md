# Contributing

Reports, corrections, tests and documentation are welcome.
[CONTRIBUTING.md](https://github.com/EOCoreINT/pyunwrap/blob/main/CONTRIBUTING.md) in the repository holds the full rules. This page is a
short guide.

## Set up

```bash
git clone https://github.com/EOCoreINT/pyunwrap.git
cd pyunwrap
pip install -e ".[dev,hf]"
pytest -m "not slow"
```

Before you open a pull request, run the same checks as GitHub:

```bash
black pyunwrap tests
ruff check pyunwrap tests
mypy pyunwrap --config-file pyproject.toml
```

## Rules for the method

- The network predicts whole cycles, never the phase.
- Phase is never averaged across tiles. Only cycles are joined.
- Training and use prepare their inputs with the same functions.
- A claim about quality needs a test against SNAPHU **and** against no unwrapping.
- Data kept for testing is never used to train, calibrate or choose.

## Report a problem

[Open an issue](https://github.com/EOCoreINT/pyunwrap/issues) with the version, a small example, and the result you expected next to the
one you got. For unwrapping, include the numbers. An error of one cycle is hard to find in a description.

## Improve the documentation

The pages are Markdown files in `docs/`. The API pages are made from the docstrings at every build, so correct them in the code. See
[Testing](../reference/testing.md#test-the-documentation) to build the site and run its examples.
