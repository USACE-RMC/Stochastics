# Install the R reference packages of the chain-sampler benchmarks into the project-local library
# verification/r/.library (gitignored), never into a user or site library.
#
# Run from the repository root:
#   Rscript verification/r/install.R
#
# The committed benchmark files were generated with R 4.4.3 and: boot 1.3.32, np 0.60.20, tseries 0.10.61,
# NPRED 1.1.0 (CRAN Windows binaries, 2026-10-18) and weathergenr 2.0.1 from GitHub at the pinned commit
# below. np, tseries and NPRED are GPL and are run as black boxes only; weathergenr is MIT (its LICENSE
# file was checked at the pinned commit). Every generator records the versions it ran with.

library_path <- file.path("verification", "r", ".library")
dir.create(library_path, recursive = TRUE, showWarnings = FALSE)
library_path <- normalizePath(library_path)
.libPaths(c(library_path, .libPaths()))
options(repos = c(CRAN = "https://cloud.r-project.org"))
binary <- if (.Platform$OS.type == "windows") "binary" else getOption("pkgType")
install.packages(c("boot", "np", "tseries", "NPRED", "remotes"), lib = library_path, type = binary)
remotes::install_github("Deltares/weathergenr@ee752a080357ff4f29cdb1f1ab037988a26d6b34", lib = library_path,
                        dependencies = NA, upgrade = "never", build_vignettes = FALSE)
for (name in c("boot", "np", "tseries", "NPRED", "weathergenr")) {
  cat(name, as.character(packageVersion(name, lib.loc = library_path)), "\n")
}
