---
og:description: cp_measure measures cells in microscopy images the way CellProfiler does, from NumPy arrays of images and segmentation masks, and returns one table of features per experiment.
---

```{include} ../README.md
:start-after: "</div>"
:end-before: "[![cp_measure measures every object"
```

```{image} _static/paper/fig1_overview.png
:width: 420px
:align: center
:alt: cp_measure measures every object in every channel and channel pair, and returns one table for the whole experiment
:target: https://arxiv.org/abs/2507.01163
```

```{include} ../README.md
:start-after: "fig1_overview.png)](https://arxiv.org/abs/2507.01163)"
:end-before: "## Documentation"
```

::::{grid} 1 2 3 3
:gutter: 2

:::{grid-item-card} Installation {octicon}`plug;1em;`
:link: installation
:link-type: doc

Install cp_measure with pip.
:::

:::{grid-item-card} Quickstart {octicon}`play;1em;`
:link: tutorials/quickstart
:link-type: doc

Measure the demo image and look at the result as a table and a plot.
:::

:::{grid-item-card} Your own images {octicon}`image;1em;`
:link: tutorials/own_images
:link-type: doc

Measure your own channels and segmentation masks, and save the table.
:::

:::{grid-item-card} Many fields {octicon}`stack;1em;`
:link: tutorials/many_fields
:link-type: doc

Measure a whole plate quickly with the numba backend.
:::

:::{grid-item-card} Differences from CellProfiler {octicon}`git-compare;1em;`
:link: cellprofiler
:link-type: doc

Every known difference from CellProfiler 4.2.8, and how to match it where possible.
:::

:::{grid-item-card} API reference {octicon}`book;1em;`
:link: api
:link-type: doc

Every public function and its options.
:::
::::

Questions and bug reports go to [GitHub issues](https://github.com/afermg/cp_measure/issues). If you use cp_measure, please cite:

```{include} ../README.md
:start-after: "## Citation"
:end-before: "## Similar projects"
```

```{toctree}
:hidden:
:caption: Getting started

installation
tutorials/quickstart
tutorials/own_images
tutorials/many_fields
```

```{toctree}
:hidden:
:caption: Guides

featurizer
functions
backends
scaling
```

```{toctree}
:hidden:
:caption: Reference

cellprofiler
glossary
api
Release notes <https://github.com/afermg/cp_measure/releases>
Contributing <https://github.com/afermg/cp_measure/blob/main/CONTRIBUTING.md>
GitHub <https://github.com/afermg/cp_measure>
```
