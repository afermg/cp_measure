import nox

PYTHON_VERSIONS = ["3.11", "3.12", "3.13", "3.14"]

nox.options.default_venv_backend = "uv"


@nox.session(python=PYTHON_VERSIONS)
def tests(session: nox.Session) -> None:
    """Run the test suite under each supported Python version."""
    try:
        session.install(
            "pytest",
            "pytest-cov",
            "pytest-markdown-docs",
            # Editable, so numba's cache in CI sees the checkout's fixed mtimes.
            "-e",
            ".[numba,test]",  # numba backend + centrosome, the tests' reference
        )
    except Exception:
        session.skip(
            f"Could not install dependencies for Python {session.python} "
            "(likely missing binary wheels for C extensions — run via CI instead)"
        )
    session.run("pytest", "test/", "-q", "--cov", "--cov-report=xml")


@nox.session(python=PYTHON_VERSIONS)
def mypy(session: nox.Session) -> None:
    """Run static type checking against each supported Python version."""
    # Install mypy + numpy only; cp_measure installed without its C-extension
    # dependencies so mypy can resolve the package source without needing
    # mahotas wheels (--ignore-missing-imports covers the rest).
    session.install("mypy>=1.0,<1.20", "pathspec>=0.10,<1.0", "numpy")
    session.install("--no-deps", ".")
    session.run(
        "mypy",
        "src/cp_measure/core/",
        f"--python-version={session.python}",
        "--ignore-missing-imports",
    )


@nox.session(python="3.14")
def docs(session: nox.Session) -> None:
    """Build the docs site into docs/_build/html, failing on any warning."""
    session.install("-e", ".[docs,numba]")
    session.run(
        "sphinx-build", "-M", "html", "docs", "docs/_build", "-W", "--keep-going"
    )


@nox.session(python="3.14")
def examples(session: nox.Session) -> None:
    """Run every runnable Python block in README.md and docs/*.md."""
    session.install("-e", ".[numba,test]")
    session.run(
        "pytest",
        "--markdown-docs",
        "-p",
        "no:cacheprovider",
        "--ignore=docs/_build",
        "--ignore=docs/conf.py",
        "README.md",
        "docs/",
    )
