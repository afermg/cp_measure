# Contributing to cp_measure

Thank you for your interest in contributing to cp_measure! We welcome contributions from the community and appreciate your efforts to help improve this project.

## Project Philosophy

cp_measure aims to be **lean in dependencies and complexity to maximize its accessibility for the ML/Bio communities**. We strive to provide programmatic access to CellProfiler measurements while keeping the codebase as transparent and self-contained as possible.

## Getting Started

1. Fork the repository on GitHub
2. Clone your fork locally:
   ```bash
   git clone git@github.com:YOUR_USERNAME/cp_measure.git
   cd cp_measure
   ```
3. Set up the development environment using [uv](https://github.com/astral-sh/uv?tab=readme-ov-file#installation), and activate it:
   ```bash
   uv sync --all-groups --extra test --extra numba
   source .venv/bin/activate
   ```

## Types of Contributions

We welcome various types of contributions:

- **Documentation improvements**: Help clarify usage, add examples, or improve docstrings
- **Bug fixes**: Report and fix issues you encounter
- **Performance improvements**: Optimize existing measurements while maintaining compatibility
- **New features**: Propose and implement new measurement modules (please discuss first via issues)
- **Tests**: Add or improve test coverage, especially numerical validation against CellProfiler

## Development Process

### Before You Start

1. Check existing issues and pull requests to avoid duplicate work
2. For significant changes, open an issue to discuss your proposal first

### Making Changes

1. Create a new branch for your changes:

   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Follow the existing code style and conventions:

   - Each measurement module should be as self-contained as possible
   - (Recommended) Use float32 values between 0 and 1 for images to match CellProfiler

3. Write or update tests for your changes

4. Run the test suite, and the code blocks in `README.md` and `docs/`:
   ```bash
   pytest test/
   pytest --markdown-docs --ignore=docs/_build --ignore=docs/conf.py README.md docs/
   ```

   The `docs` extra cannot be installed together with the `test` extra, so `nox -s docs` builds the docs in an environment of its own. The docs build needs Python 3.12 or later and the session uses 3.14, while the package itself runs on Python 3.11.

### Code Quality Standards

All contributions must pass:

- **Linting & Formatting**: CI runs `nix fmt` and `nix flake check`. They format and lint Python with ruff, and format Markdown, JSON and YAML with dprint. Without Nix, `ruff format src test` and `ruff check src test` cover the Python part.
- **Tests**: All existing and new tests must pass, and so must the code blocks in `README.md` and `docs/`.

CI will check for all these before it can be merged into the main branch.

### Submitting Your Contribution

1. Commit your changes with clear, descriptive commit messages
2. Push your branch to your fork
3. Create a pull request against the main branch of the original repository
4. In the PR description:
   - Explain what changes you've made and why
   - Reference any related issues
   - Include any relevant test results or benchmarks
5. Give the PR a title that reads as a release-note line, and one of these labels.
   GitHub's generated release notes list each PR under the section of its label:
   - `breaking`: changes a default, removes or renames public API, or changes
     results that users have already computed
   - `enhancement`: a new feature or option
   - `bug`: a bug fix
   - `performance`: a speedup or memory saving with unchanged results
   - `documentation`: documentation only
   - `ignore-for-release`: CI, tests, release preparation and other internal changes
6. If users need to act on the change, for example recompute features or pass an
   option to keep the old behavior, explain the required action in the PR
   description so it can be included in the release notes.

### Making a release

1. Run `gh release create vX.Y.Z --draft --generate-notes`. Without `--draft` the
   release is published at once, and publishing uploads it to PyPI.
2. Review the merged PR descriptions and add any migration or recomputation
   warnings to the draft. Check that every PR merged since the last release is
   listed. A PR whose commit reached
   `main` without its PR link (for example a stacked PR merged into another PR's
   branch) is missing from the generated notes.
3. Publish the reviewed draft.

## Testing Guidelines

- Unit tests should be added for all new functionality
- Tests go in the `test/` directory following the existing structure
- When adding new measurements, include validation against CellProfiler's output where possible
- CI runs on Ubuntu with Python 3.11 to 3.14, and on macOS with Python 3.14

## Current Roadmap & Priorities

The project is actively developing in these areas:

1. **Speed improvements**: JIT compilation (optional Numba backend)
2. **Numerical validation**: Comprehensive tests comparing cp_measure to CellProfiler outputs
3. **Interface formalization**: Standardizing input/output formats for 2D/3D images and masks
4. **Documentation**: Improving examples and API documentation

### Notes on the current design

- We aim to reproduce CellProfiler's results. [Differences from CellProfiler](https://cp-measure.readthedocs.io/en/latest/cellprofiler.html) lists where the defaults deliberately differ, and the options that match CellProfiler. The numba backend is the default when numba is installed, and the tests compare it against the NumPy implementation.
- The Image-wide functions will not be implemented directly, they were originally implemented independently to the Object (mask) functions. We will adjust the existing functions assume that an image-wide measurement is the same as measuring an object with the same size as the intensity image.
- `featurize` validates input shapes and dtypes, skips images with no objects, and returns a table without rows for an all-empty batch. Raw measurement functions check less, and empty masks have no uniform contract: some return empty results, others raise. See [measurement support](docs/functions.md#2d-and-3d).

## Communication

- **Issues**: Use GitHub issues for bug reports, feature requests, and general discussions
- **Pull Requests**: For code contributions and documentation improvements
- **Discussions**: Feel free to start discussions about potential improvements or use cases

## Notes on Project Relationship to CellProfiler/cellprofiler_library

cp_measure focuses specifically on reimplementing CellProfiler's measurement modules with a unified interface, while the CellProfiler team's `cellprofiler_library` project aims to port many CellProfiler modules, not only measurement modules. While there may be some overlap in the future, cp_measure maintains its focus on:

- Minimal dependencies
- Transparent, self-contained measurement implementations
- Unified interface for ML/computational biology workflows
- Performance optimizations (JIT compilation)

## Questions?

If you have any questions about contributing, please open an issue and we'll be happy to help!

Thank you for contributing to cp_measure!
