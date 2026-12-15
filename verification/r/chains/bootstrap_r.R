# Stationary and moving-block bootstrap replicates from R boot::tsboot and tseries::tsbootstrap on a
# committed AR(1) series, for the distributional checks of stochastics.chains.
#
# Each reference resamples the INDEX series 1..n, so its replicates are index sequences; the script
# reduces each replicate to the statistics the test compares (the resampled series' mean and lag-1
# autocorrelation) and pools the replicates' run lengths (maximal runs of consecutive indices; the
# circular methods count n -> 1 as a continuation). The R and Mersenne Twister generators differ,
# so the comparison is distributional, never draw for draw.
#
# Run from the repository root with the project-local library (verification/r/install.R):
#   Rscript verification/r/chains/bootstrap_r.R
# boot is run under its own licence; tseries is GPL and is run as a reference only, never read or ported.

.libPaths(c(normalizePath("verification/r/.library"), .libPaths()))
suppressPackageStartupMessages({
  library(boot)
  library(tseries)
})

series_name <- "ar1_p06_n500"
mean_block <- 10
replicates <- 2000
max_run <- 200
input <- read.csv("tests/chains/assets/benchmark_series.csv", comment.char = "#")
x <- input$value[input$series == series_name]
n <- length(x)
fmt <- function(v) sprintf("%.17g", v)

statistics <- function(index) {
  y <- x[index]
  m <- mean(y)
  d <- y - m
  c(m, sum(d[-1] * d[-n]) / sum(d * d))
}

run_lengths <- function(index, circular) {
  following <- index[-1]
  expected <- index[-n] + 1
  if (circular) expected[expected > n] <- 1
  breaks <- which(following != expected)
  diff(c(0, breaks, n))
}

methods <- list(
  boot_geom = list(circular = TRUE, seed = 11, draw = function() {
    tsboot(seq_len(n), function(z) z, R = replicates, l = mean_block, sim = "geom", endcorr = TRUE)$t
  }),
  boot_fixed = list(circular = FALSE, seed = 12, draw = function() {
    tsboot(seq_len(n), function(z) z, R = replicates, l = mean_block, sim = "fixed", endcorr = FALSE)$t
  }),
  tseries_stationary = list(circular = TRUE, seed = 13, draw = function() {
    t(tsbootstrap(seq_len(n), nb = replicates, b = mean_block, type = "stationary"))
  }),
  tseries_block = list(circular = FALSE, seed = 14, draw = function() {
    t(tsbootstrap(seq_len(n), nb = replicates, b = mean_block, type = "block"))
  })
)

header <- c(
  "# generator: verification/r/chains/bootstrap_r.R",
  sprintf("# %s; boot %s; tseries %s", R.version.string, as.character(packageVersion("boot")),
          as.character(packageVersion("tseries"))),
  sprintf("# series %s (n = %d); mean block length %d; %d replicates per method; RNG %s",
          series_name, n, mean_block, replicates, paste(RNGkind(), collapse = "/")),
  "# boot_geom: tsboot(sim='geom', endcorr=TRUE); boot_fixed: tsboot(sim='fixed', endcorr=FALSE);",
  "# tseries_stationary: tsbootstrap(type='stationary'); tseries_block: tsbootstrap(type='block')"
)
replicate_lines <- c(header, "# seeds: set.seed per method (boot_geom 11, boot_fixed 12, tseries_stationary 13, tseries_block 14)",
                     "method,replicate,mean,acf1")
run_lines <- c(header, sprintf("# run lengths above %d pooled into length %d", max_run, max_run),
               "method,length,count")
for (name in names(methods)) {
  method <- methods[[name]]
  set.seed(method$seed)
  indices <- method$draw()
  stopifnot(nrow(indices) == replicates, ncol(indices) == n)
  stats <- t(apply(indices, 1, statistics))
  replicate_lines <- c(replicate_lines,
                       paste(name, seq_len(replicates) - 1, sprintf("%.12g", stats[, 1]), sprintf("%.12g", stats[, 2]), sep = ","))
  runs <- unlist(lapply(seq_len(replicates), function(r) run_lengths(indices[r, ], method$circular)))
  runs[runs > max_run] <- max_run
  counts <- tabulate(runs, nbins = max_run)
  run_lines <- c(run_lines, paste(name, seq_len(max_run), counts, sep = ","))
}
write_lf <- function(lines, path) {
  con <- file(path, open = "wb")
  writeLines(lines, con, sep = "\n")
  close(con)
  cat("wrote", path, "\n")
}
write_lf(replicate_lines, "tests/chains/assets/bootstrap_replicates_r.csv")
write_lf(run_lines, "tests/chains/assets/bootstrap_runs_r.csv")
