# Installation

Run the `pip install` commands below in a terminal. To run the tutorials, install [JupyterLab](https://jupyter.org) too (`pip install jupyterlab`), start it with `jupyter lab`, and copy the code into a notebook.

cp_measure needs Python 3.11 or newer. Install it with the numba backend, which is many times faster (see [Backends](backends.md)):

```bash
pip install "cp-measure[numba]"
```

Without numba, cp_measure needs only NumPy, SciPy, scikit-image and mahotas:

```bash
pip install cp-measure
```

To install the latest development version from GitHub:

```bash
pip install "cp-measure[numba] @ git+https://github.com/afermg/cp_measure"
```

The tutorials also use pandas and matplotlib, which cp_measure doesn't need:

```bash
pip install pandas matplotlib
```
