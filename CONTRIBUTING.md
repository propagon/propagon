# Contributing to Propagon

Thank you for helping. Bug reports, questions, measured parameter tables, antenna
patterns, new scenarios and code are all welcome.

## Ask a question or report a bug

- **Questions and ideas:** post in [Discussions](https://github.com/propagon/propagon/discussions) (Q&A for questions,
  Ideas for feature requests). Search there first; you can also open an issue with the
  [question template](https://github.com/propagon/propagon/issues/new?template=question.yml).
- **Bugs:** use the [bug template](https://github.com/propagon/propagon/issues/new?template=bug.yml).
  Include the Propagon version (`python -c "import propagon; print(propagon.__version__)"`),
  your Python version and operating system, and the shortest script that shows the problem.
- **Wrong numbers against a specification:** name the document, version, table or
  equation, and the value you expected. Calibration differences that are already known
  are listed on the [calibration page](https://propagon.github.io/docs/calibration/).

## Set up a development copy

```bash
git clone https://github.com/propagon/propagon.git
cd propagon
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q    # the whole suite; CI runs it on Linux, macOS and Windows
```

Run a single file while you work, for example `python -m pytest -q tests/test_antenna.py`.

## Make a change

1. Fork the repository and create a branch from `main`.
2. Keep a pull request to one subject. Add or update tests in `tests/` for every
   change in behaviour.
3. Public functions get a docstring with units (Hz, metres, degrees, dB) and a
   reference to the specification section they implement.
4. Add a line to `CHANGELOG.md` under the next version. Changes that move numbers
   (path loss, spreads, calibration results) must say so.
5. Open the pull request against `main`. CI must pass before review.

## Rules for models and data

- **Specification values come from the official documents.** Extract 3GPP and ITU
  tables with a script in `tools/` from the published file (for example
  `tools/extract_38901_tables.py`) and store the result in `propagon/data/`. Never
  type tables from memory or copy them from another simulator.
- **Do not copy code from simulators with incompatible licences.** QuaDRiGa, for
  example, is non-commercial: you may read its papers and documentation, but do not
  port its source code.
- **Calibrate.** A new scenario ships with a comparison against the 3GPP calibration
  results or published measurements it is based on, in `propagon/data/` and a test.

## Contribute a parameter table or antenna pattern

The [scenario and antenna library](https://propagon.github.io/docs/library/) lists what
ships today. To add to it:

- **Parameter tables:** one JSON (or `.conf`) file per propagation state, in the format
  of `propagon/data/scenarios/`. Give the measurement campaign or paper in the
  `source` field and add it under `propagon/data/scenarios/`.
- **Antenna patterns:** a QDANT file (`pg.write_qdant`) or a generator in
  `propagon/arrayant.py` registered in `GENERATORS`, with the datasheet or paper it is
  based on.

## Licence

Propagon is released under the Apache License 2.0. By opening a pull request you agree
that your contribution is released under the same licence.
