# stochastics.cli

The `stochastics` command. `stochastics gridded <subcommand>` runs the archive data plane;
`python -m stochastics.gridded <subcommand>` is an alias of it. `stochastics.cli.gridded` holds
the scan subcommands and assembles the command, `stochastics.cli.catalog` the catalog blob
subcommands, and `stochastics.cli.basin` the fixed-basin subcommands. `stochastics study` (`stochastics.cli.study`)
runs and plans a study, and `stochastics frequency` (`stochastics.cli.frequency`) writes frequency curves; both are
walked through in [the study and frequency commands guide](../guides/study-and-frequency-commands.md). `stochastics postprocess assemble`
(`stochastics.cli.postprocess`) is documented with the post-processor on
[Frequency-curve post-processor](postprocess.md).

::: stochastics.cli
    options:
      members: false

::: stochastics.cli.main

::: stochastics.cli.gridded

::: stochastics.cli.catalog

::: stochastics.cli.basin

::: stochastics.cli.study

::: stochastics.cli.frequency
