# Compatibility

Since version 2.0.0, stability comes first. Code written for one 2.x release of MDAPY keeps
working in every later 2.x release and gives the same results. The only thing that may change is
the module from which you import a name. In that case the old import first works with a warning
for two minor releases.

## Versions

Version numbers follow [semantic versioning](https://semver.org), major.minor.patch:

| Release | What it may contain |
|---|---|
| Patch, such as 2.0.1 | bug fixes and documentation |
| Minor, such as 2.1.0 | new features, which leave the existing ones as they were; a name may move to another module |
| Major, such as 3.0.0 | also removals and changes of what exists |

Pre-releases, such as 2.0.0b1 or 2.0.0rc1, make no promise. `pip` installs them only with
`--pre`.

## What stays

The following stays the same within 2.x:

- every name of the [Python API](../reference/api/index.md): functions, classes, their methods
  and the attributes of their results. A name may move to another module
  ([see below](#when-something-has-to-change)). Names that begin with an underscore are not part
  of the API;
- the parameters of each function and class, with their names, order and defaults;
- the types, shapes and [units](../reference/units.md) of the results;
- the names of the columns that analyses add to a system;
- the files that MDAPY writes: every later 2.x release can read them.

New features are added in a way that does not affect existing code. A new parameter has a default
that keeps the earlier behavior, and it can only be given by name. A new result is added beside
the old ones and never replaces one. MDAPY creates the result objects, such as a
`RadialDistributionResult`, itself. Therefore only their attributes are part of the API and not
their constructors, so that a later release can add attributes.

The look of pictures is an exception: the colors of the structures and the default style may
change in a minor release, as they did in 2.3, and the release notes say so. When a script sets a
`style` and colors, they are drawn as before.

A test checks these promises. It compares the API with that of the last release, and it fails
when a name has disappeared from its module and from every other, when a parameter has changed,
or when the release notes do not name an addition or a move.

## When something has to change

- **A name is replaced.** The old name keeps working until 3.0. From the release that replaces
  it, using it raises a `DeprecationWarning` that says what to use instead.
- **A name moves to another module**, so that related names are together. Its parameters and
  results stay the same, and only its import changes. The old import keeps working in the minor
  release that moves the name and in the next one, with a `DeprecationWarning` that says where
  the name is now. It is removed two minor releases after the move. For example, names moved to
  `mdapy.properties` in 2.2, so their old imports work in 2.2 and 2.3, but not in 2.4. The
  release notes list every move.
- **A result was wrong.** Only then does a result change. The release notes name every result
  that a fix changes.

## Python and the packages MDAPY requires

MDAPY supports each version of Python for at least three years after that version came out. The
lowest supported versions of Python and of the required packages (NumPy, polars, matplotlib,
spglib and seekpath) can only rise in a minor release, and the release notes say so. The tests run
with the lowest and the newest supported versions, and once a week also with the coming releases
of NumPy and polars (see [Contributing](contributing.md#tests)).

## MDAPY 1.x

MDAPY 1.x is no longer developed. Its code stays on the branch
[`1.x`](https://github.com/mushroomfire/mdapy/tree/1.x), and its releases stay on PyPI:

```bash
pip install "mdapy<2"
```
