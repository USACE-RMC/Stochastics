# kNN successor chains driven by the Deltares weathergenr rank draw (MIT licence), for the draw-for-draw
# check of stochastics.chains DateIndexChainSampler.knn.
#
# weathergenr's daily generator (resample_weather_dates) pre-filters candidates by its three-state
# Markov occurrence chain, uses monthly anomalies, a +-3-day window on the calendar and a same-year
# rule; none of that is the chain sampler's design, so this script bypasses the generator and calls
# its rank kernel directly: weathergenr:::.knn_draw_one_rank(candidates, target, k, weights, u), which
# takes the uniform and returns the drawn candidate row (weighted squared Euclidean distance, R's
# stable order() among equal distances, the 1/j rank weights, the draw u <= cumsum(p)). The script
# supplies what the kernel leaves to its caller, as the chain sampler defines it (design section 10.4):
#   - the season pool of the previous target date (day-of-year or month window, or none), restricted to
#     steps with a valid successor (29 February maps to 28 February);
#   - the per-pool standardization, passed as the kernel's feature weights omega_m / sd_m^2 (sd over the
#     pool, R's sd);
#   - the neighbour count max(1, round(sqrt(n))) unless the case fixes k;
#   - the first state min(floor(u n), n - 1) from the pool of the start date, and the successor rule
#     (next state = drawn candidate + 1).
# The R uniforms (runif, Mersenne-Twister) are exported with the indices; the Python sampler given the
# same uniforms must reproduce every index. Index ties are R's order(): ties by record index, the
# sampler's ties="index" (the zero-inflated case exercises them).
#
# Run from the repository root with the project-local library (verification/r/install.R):
#   Rscript verification/r/chains/knn_weathergenr.R

.libPaths(c(normalizePath("verification/r/.library"), .libPaths()))
suppressPackageStartupMessages(library(weathergenr))
draw_rank <- weathergenr:::.knn_draw_one_rank

fmt <- function(v) sprintf("%.17g", v)
write_lf <- function(lines, path) {
  con <- file(path, open = "wb")
  writeLines(lines, con, sep = "\n")
  close(con)
  cat("wrote", path, "\n")
}

# ---- the record: six daily years (1995-2000, two leap days) with gaps ----------------------------
set.seed(20261018)
dates <- seq(as.Date("1995-01-01"), as.Date("2000-12-31"), by = "day")
N <- length(dates)
doy_season <- 2 * pi * as.numeric(format(dates, "%j")) / 365
temperature <- 12 + 9 * sin(doy_season - 1.9) + as.numeric(arima.sim(list(ar = 0.7), N, sd = 2.2))
rain <- ifelse(runif(N) < 0.35 + 0.15 * cos(doy_season), rgamma(N, 0.7, scale = 8), 0)
pressure <- 1013 + as.numeric(arima.sim(list(ar = 0.9), N, sd = 3)) - 0.2 * rain
rain_tenths <- round(rain, 1)
valid <- rep(TRUE, N)
valid[c(400:409, 1200, 1777:1800)] <- FALSE
features_all <- cbind(f1 = temperature, f2 = rain, f3 = pressure, p0 = rain_tenths)

# ---- season keys, exactly as the sampler defines them ----------------------------------------------
month_length_2001 <- c(31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
cumulative_2001 <- c(0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)
season_key <- function(date, kind) {
  month <- as.integer(format(date, "%m"))
  day <- as.integer(format(date, "%d"))
  if (kind == "month") return(month - 1L)
  if (kind == "day_of_year") return(cumulative_2001[month] + pmin(day, month_length_2001[month]) - 1L)
  rep(0L, length(date))
}
member <- function(kind, width, key, record_keys) {
  if (kind == "none") return(rep(TRUE, length(record_keys)))
  circle <- if (kind == "month") 12L else 365L
  distance <- abs(record_keys - key)
  pmin(distance, circle - distance) <= width
}
has_successor <- c(valid[-N] & valid[-1], FALSE)

run_case <- function(case) {
  kind <- case$window
  record_keys <- season_key(dates, kind)
  starts <- as.Date(case$start) + if (case$anchor == "event") rep(0L, case$length) else seq_len(case$length) - 1L
  keys <- season_key(starts, kind)
  columns <- strsplit(case$features, ";")[[1]]
  omega <- as.numeric(strsplit(case$weights, ";")[[1]])
  features <- features_all[, columns, drop = FALSE]
  pool_of <- function(key) which(has_successor & member(kind, case$width, key, record_keys))
  u <- runif(case$length)
  out <- integer(case$length)
  pool <- pool_of(keys[1])
  out[1] <- pool[min(floor(u[1] * length(pool)), length(pool) - 1) + 1]
  for (k in seq_len(case$length)[-1]) {
    pool <- pool_of(keys[k - 1])
    n <- length(pool)
    candidates <- features[pool, , drop = FALSE]
    sd_pool <- apply(candidates, 2, sd)
    weights <- ifelse(is.finite(sd_pool) & sd_pool > 0, omega / sd_pool^2, 0)
    k_n <- if (case$k > 0) case$k else min(max(1L, round(sqrt(n))), n)
    row <- draw_rank(candidates, features[out[k - 1], ], k_n, weights, u[k])
    out[k] <- pool[row] + 1L
  }
  data.frame(case = case$case, step = seq_len(case$length) - 1L, uniform = u, index = out - 1L)
}

cases <- data.frame(
  case = c("none_f1", "doy15_f1f2", "month1_event_f1f2f3_k7", "doy10_rain_ties", "doy15_weighted"),
  window = c("none", "day_of_year", "month", "day_of_year", "day_of_year"),
  width = c(0L, 15L, 1L, 10L, 15L),
  anchor = c("position", "position", "event", "position", "position"),
  features = c("f1", "f1;f2", "f1;f2;f3", "p0", "f1;f2;f3"),
  weights = c("1", "1;1", "1;1;1", "1", "2;1;0.5"),
  k = c(0L, 0L, 7L, 0L, 0L),
  ties = c("index", "index", "index", "index", "index"),
  start = c("1997-06-01", "2001-03-10", "2000-07-15", "1996-02-20", "1995-12-25"),
  length = c(400L, 730L, 200L, 500L, 365L),
  stringsAsFactors = FALSE
)
set.seed(424242)
results <- do.call(rbind, lapply(seq_len(nrow(cases)), function(i) run_case(cases[i, ])))

provenance <- c(
  "# generator: verification/r/chains/knn_weathergenr.R",
  sprintf("# %s; weathergenr %s (github Deltares/weathergenr@ee752a080357ff4f29cdb1f1ab037988a26d6b34, MIT); RNG %s",
          R.version.string, as.character(packageVersion("weathergenr")), paste(RNGkind(), collapse = "/")),
  "# record seed 20261018; uniforms seed 424242 (runif, one stream across the cases in order)"
)
record_lines <- c(provenance, "index,year,month,day,valid,f1,f2,f3,p0",
                  paste(seq_len(N) - 1L, format(dates, "%Y"), as.integer(format(dates, "%m")),
                        as.integer(format(dates, "%d")), ifelse(valid, 1L, 0L), fmt(temperature), fmt(rain),
                        fmt(pressure), fmt(rain_tenths), sep = ","))
case_lines <- c(provenance, "case,window,width,anchor,features,weights,k,ties,start,length",
                do.call(paste, c(cases, sep = ",")))
chain_lines <- c(provenance, "case,step,uniform,index",
                 paste(results$case, results$step, fmt(results$uniform), results$index, sep = ","))
write_lf(record_lines, "tests/chains/assets/knn_weathergenr_record.csv")
write_lf(case_lines, "tests/chains/assets/knn_weathergenr_cases.csv")
write_lf(chain_lines, "tests/chains/assets/knn_weathergenr_chains.csv")
