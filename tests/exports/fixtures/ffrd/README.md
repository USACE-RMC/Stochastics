# FFRD plugin fixtures

`seed-generator-blocks-398-505.json` holds blocks 399 to 506 (0-based elements 398 to 505) of
seed-generator-plugin's own `internal/testdata/blocks.json` (repository commit `bedc5f7`, the file last changed in
`1d865a8`): 108 blocks that include a zero-count block (block 404 of realization 1) and the edge between realizations 1
and 2. It was cut by parsing the Go-written file and re-serialising the slice compactly, and the bytes were checked
to occur verbatim inside the original (`text[1:-1] in raw`). Re-serialising the whole original the same way
reproduces all 2,287,526 bytes, so the slice is exactly what the Go generator writes for those blocks.
