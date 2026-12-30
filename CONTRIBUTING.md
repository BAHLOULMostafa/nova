# Contributing to Nova

Thank you for helping. Bug reports, questions and ideas are welcome as GitHub issues.

## Code and text contributions
Nova is licensed under the Apache License, version 2.0. As its section 5 says, every contribution you send (code, documentation, examples, tests)
is given under the same license, unless you clearly say otherwise. By sending one, you also confirm that it is your own work,
or that you have the right to give it under this license.

## Before sending a change
- Every optimization must keep the results equal to the simple interpreter: run `python3 tests/test_nova.py` (and `tests/test_gpu.py` on an NVIDIA GPU).
- Never report a speed that was not measured; say what was compared, on which machine, and where Nova loses.

## Making a release (for the maintainer)
1. Put the new version in `pyproject.toml` (`version = "..."`) and in `nova.py` (`--version`), and its changes under a heading `## <version> (<date>)` in `CHANGELOG.md`.
2. Run all the tests, on a CPU and on an NVIDIA GPU, and commit.
3. Tag the commit and push the tag: `git tag v<version>` and `git push origin v<version>`.
   `.github/workflows/release.yml` then builds the package, checks it in a fresh environment, and makes the GitHub release with the files to download.
4. PyPI: once PyPI's trusted publishing is set up for this repository (environment `pypi`) and the repository variable `PUBLISH_TO_PYPI` is `true`,
   the same workflow also publishes the package there.
