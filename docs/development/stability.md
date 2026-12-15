# Stability, versioning and deprecation

This page states what the package promises to keep stable, how versions are numbered, and how a public
name is retired.

## The public API

The public API is the set of names listed in the `__all__` of each public module. A module is public when
it has a page in the [Reference](../reference/catalog.md) section of this site and is listed in
`PUBLIC_MODULES` of `tests/test_docstrings.py`, the gate that holds every public object to complete
numpydoc documentation.

Everything else is private and may change in any release:

- any module or name that starts with an underscore (`stochastics._kernels`, `stochastics._platform`, a
  module-level `_helper`);
- names a public module imports but does not list in its `__all__`;
- the test suite, the benchmark suite, the verification scripts and the examples.

The `stochastics` command and its documented subcommands and options are public on the same terms as the
Python API.

## Data contracts

Persisted files and interchange documents carry their own identifier and version (for example
`stochastics.recipe` 1.0 or `stochastics.forcing.catalog-blob` 1.2), specified in the
[data contracts](../contracts.md). Contract versions are independent of the package version. A package
release never changes the bytes an existing contract version writes or the way it reads them; an
incompatible change takes a new contract version, and the readers of earlier versions stay.

## Version numbers

From 1.0 the package follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html):

- a **major** release (2.0) may remove or change public names incompatibly;
- a **minor** release (1.1) adds public names or behaviour and may deprecate names, but removes nothing;
- a **patch** release (1.0.1) fixes defects without changing the public API.

A change to computed values (a corrected method, a different reduction order) is a defect fix or a minor
change and is listed in the [changelog](https://github.com/USACE-RMC/Stochastics/blob/main/CHANGELOG.md)
with the values it moves. Releases before 1.0 may change the public API in a minor release; the changelog
states each such change.

## Deprecation

A public name is retired in two steps:

1. A minor release marks it deprecated: using it warns with `DeprecationWarning`, naming the replacement,
   and the changelog lists it under *Deprecated*.
2. It is removed in a later major release, no earlier than one minor release **and** six months after the
   release that deprecated it.

The deprecation period applies to the Python API and the command line. Data contracts are not deprecated
this way: earlier contract versions remain readable.
