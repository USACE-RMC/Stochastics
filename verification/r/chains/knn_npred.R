# Single-site lag-1 kNN successor chains from NPRED::knn (Sharma's UNSW group; CRAN, GPL-3), for the
# draw-for-draw check of stochastics.chains DateIndexChainSampler.knn.
#
# NPRED is GPL: this script RUNS it as a black box and never reads or ports its code; its outputs are
# data. The call is the conditional bootstrap of the lag-1 successor, as the design fixes it:
#   knn(x = y[t + 1], z = y[t], zout = y[state], k, pw = 1, reg = FALSE, nensemble = 2,
#       tailcorrection = FALSE, extrap = FALSE)
# one call per chain step, keeping the first ensemble member (NPRED refuses nensemble = 1). The
# chain sampler's counterpart is a record of the series with no season conditioning (every step with a successor is a candidate, the state itself included) and the
# Lall-Sharma kernel. Observed by running it: a call consumes exactly one runif per ensemble member, in
# member order (the script asserts the count; the Python test's draw-for-draw match confirms the
# order), and the returned value identifies the drawn successor uniquely (asserted). The first state
# is drawn by the sampler's rule, min(floor(u n), n - 1) over the n candidates, from the first
# uniform of the stream; each later step's uniform is the one NPRED consumed for the kept member (the
# second member's uniform is discarded). The kept uniforms are exported with the indices.
#
# A second output holds NPRED's ensemble at one dry state of the zero-inflated rain series, where
# every dry day ties at distance zero: nensemble = 4000 members at zout = 0 (one uniform per member,
# in member order), exported as successor VALUES (tied candidates make the index ambiguous). It pins
# NPRED's tie order (record order, the sampler's ties = "index") and lets the test contrast the
# sampler's default ties = "share".
#
# Run from the repository root with the project-local library (verification/r/install.R):
#   Rscript verification/r/chains/knn_npred.R

.libPaths(c(normalizePath("verification/r/.library"), .libPaths()))
suppressPackageStartupMessages(library(NPRED))

input <- read.csv("tests/chains/assets/benchmark_series.csv", comment.char = "#")
fmt <- function(v) sprintf("%.17g", v)

run_case <- function(name, series_name, k, length, seed) {
  y <- input$value[input$series == series_name]
  x <- y[-1]
  z <- matrix(y[-length(y)], ncol = 1)
  n <- nrow(z)
  stopifnot(!anyDuplicated(x))
  set.seed(seed)
  stream <- runif(1 + 2 * (length - 1) + 1)
  u <- stream[c(1, seq(2, by = 2, length.out = length - 1))]
  set.seed(seed)
  first <- runif(1)
  out <- integer(length)
  out[1] <- min(floor(first * n), n - 1)  # zero-based record index of the first state
  for (step in seq_len(length)[-1]) {
    value <- NPRED::knn(x, z, matrix(y[out[step - 1] + 1], ncol = 1), k = k, pw = 1, reg = FALSE,
                        nensemble = 2, tailcorrection = FALSE, extrap = FALSE)
    position <- which(x == value[1, 1])
    stopifnot(length(position) == 1)
    out[step] <- position  # x[position] = y[position + 1], zero-based record index `position`
  }
  stopifnot(runif(1) == stream[length(stream)])  # exactly two uniforms per call
  data.frame(case = name, step = seq_len(length) - 1L, uniform = u, index = out)
}

cases <- data.frame(
  case = c("ar1_p06_default_k", "ar1_p06_k5", "ma3_default_k"),
  series = c("ar1_p06_n500", "ar1_p06_n500", "ma3_n1000"),
  k = c(0L, 5L, 0L),
  length = c(400L, 400L, 400L),
  seed = c(31L, 32L, 33L),
  stringsAsFactors = FALSE
)
results <- do.call(rbind, lapply(seq_len(nrow(cases)), function(i) {
  with(cases[i, ], run_case(case, series, k, length, seed))
}))

ties_state <- function(series_name, members, seed) {
  y <- input$value[input$series == series_name]
  x <- y[-1]
  z <- matrix(y[-length(y)], ncol = 1)
  state <- which(z[, 1] == 0)[1]  # one-based: the first dry candidate
  set.seed(seed)
  u <- runif(members + 1)
  set.seed(seed)
  value <- NPRED::knn(x, z, matrix(z[state, 1], ncol = 1), k = 0, pw = 1, reg = FALSE, nensemble = members,
                      tailcorrection = FALSE, extrap = FALSE)
  stopifnot(runif(1) == u[members + 1])  # one uniform per member
  data.frame(series = series_name, state = state - 1L, member = seq_len(members) - 1L, uniform = u[seq_len(members)],
             value = value[1, ])
}
ties <- ties_state("rain_n3650", 4000L, 34L)

provenance <- c(
  "# generator: verification/r/chains/knn_npred.R",
  sprintf("# %s; NPRED %s (CRAN, GPL-3, run only); RNG %s", R.version.string,
          as.character(packageVersion("NPRED")), paste(RNGkind(), collapse = "/")),
  "# knn(x = y[t+1], z = y[t], zout = y[state], k, pw = 1, reg = FALSE, nensemble = 2, tailcorrection = FALSE, extrap = FALSE); member 1 kept",
  "# k = 0 is NPRED's Lall-Sharma default neighbour count"
)
case_lines <- c(provenance, "case,series,k,length,seed", do.call(paste, c(cases, sep = ",")))
chain_lines <- c(provenance, "case,step,uniform,index",
                 paste(results$case, results$step, fmt(results$uniform), results$index, sep = ","))
ties_lines <- c(provenance, "# ties: rain_n3650 at its first dry state, k = 0, nensemble = 4000, seed 34",
                "series,state,member,uniform,value",
                paste(ties$series, ties$state, ties$member, fmt(ties$uniform), fmt(ties$value), sep = ","))
for (item in list(list(case_lines, "tests/chains/assets/knn_npred_cases.csv"),
                  list(chain_lines, "tests/chains/assets/knn_npred_chains.csv"),
                  list(ties_lines, "tests/chains/assets/knn_npred_ties.csv"))) {
  con <- file(item[[2]], open = "wb")
  writeLines(item[[1]], con, sep = "\n")
  close(con)
  cat("wrote", item[[2]], "\n")
}
