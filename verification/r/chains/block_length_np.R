# Politis-White automatic block lengths (with the Patton-Politis-White 2009 correction) from the R
# package np (np::b.star), on the committed benchmark series. The output pins
# stochastics.chains.optimal_block_length.
#
# Run from the repository root with the project-local library (verification/r/install.R):
#   Rscript verification/r/chains/block_length_np.R
# np is GPL; it is run as a reference only, never read or ported. Its outputs are data.

.libPaths(c(normalizePath("verification/r/.library"), .libPaths()))
suppressPackageStartupMessages(library(np))

input <- read.csv("tests/chains/assets/benchmark_series.csv", comment.char = "#")
output <- "tests/chains/assets/block_length_np.csv"
fmt <- function(v) sprintf("%.17g", v)

lines <- c(
  "# generator: verification/r/chains/block_length_np.R",
  sprintf("# %s; np %s", R.version.string, as.character(packageVersion("np"))),
  "# np::b.star(x, round = FALSE): BstarSB (stationary bootstrap) and BstarCB (circular block bootstrap)",
  "series,n,stationary,circular"
)
for (name in unique(input$series)) {
  x <- input$value[input$series == name]
  b <- np::b.star(x, round = FALSE)
  lines <- c(lines, paste(name, length(x), fmt(b[1, "BstarSB"]), fmt(b[1, "BstarCB"]), sep = ","))
}
con <- file(output, open = "wb")
writeLines(lines, con, sep = "\n")
close(con)
cat("wrote", output, "\n")
