# Step 2b - calibration of the Lake Schwerin (inner basin) GLM 4.0.0 setup with the calibration routine of glmtools
# (glmtools::calibrate_sim, CMA-ES).
#
#   Rscript scripts/2b_calibrate_glmtools.R
#   (from the GLM_Schwerin folder after step 2a; GLM_EXEC = full path of the GLM executable)

suppressPackageStartupMessages(library(glmtools))

args <- commandArgs(trailingOnly = TRUE)
N_RUNS <- if (length(args) > 0) as.integer(args[1]) else 310
SEED <- 2026

root <- normalizePath(".")
case <- file.path(root, "runs", "calibration", "case")
if (!file.exists(file.path(case, "glm4.nml")) || !file.exists(file.path(case, "observed.txt")))
  stop("run  python scripts/2a_prepare_calibration.py  first")
glm_exe <- Sys.getenv("GLM_EXEC")
if (glm_exe == "" || !file.exists(glm_exe)) stop("set GLM_EXEC to the GLM 4.0.0 executable")
glmcmd <- shQuote(normalizePath(glm_exe))

calib_setup <- data.frame(pars = c("wind_factor", "lw_factor", "coef_mix_hyp", "Kw"),
                          x0 = c(1, 1, 0.4, 0.8))
calib_setup$lb <- calib_setup$x0 * 0.3
calib_setup$ub <- calib_setup$x0 * 1.7
calib_setup$lb[4] <- 0.01
calib_setup$ub[4] <- 2.0
print(calib_setup)

period <- list(calibration = list(start = "2016-04-18 00:00:00", stop = "2020-01-01 00:00:00"),
               validation  = list(start = "2020-01-01 00:00:00", stop = "2020-12-31 00:00:00"),
               total       = list(start = "2016-04-18 00:00:00", stop = "2020-12-31 00:00:00"))

setwd(case)
# results of an earlier calibration in this folder (glmtools appends to them)
unlink(c("calib_results_RMSE_temp.csv", "calib_par_temp.csv", "evaluations.csv", "best_parameters.csv"))
# glmtools reads the observations by file extension (.csv or .tsv): the same table as observed.csv
# (LUNG data: never publish)
file.copy("observed.txt", "observed.csv", overwrite = TRUE)

set.seed(SEED)
# first.attempt = FALSE: glm4.nml is already the calibration namelist (with TRUE, glmtools would copy the namelist
# onto itself)
calibrated <- calibrate_sim(var = "temp", path = ".", field_file = "observed.csv",
                            nml_file = "glm4.nml", glm_file = "glm4.nml", calib_setup = calib_setup,
                            glmcmd = glmcmd, first.attempt = FALSE, period = period, scaling = TRUE,
                            method = "CMA-ES", metric = "RMSE", target.fit = 0, target.iter = N_RUNS,
                            plotting = TRUE, output = "output/output.nc")

# every GLM run of the calibration in the order of evaluation (glmtools writes the newest first), without the
# time stamp of each run (glmtools' DateTime column), and the best set
runs <- read.csv("calib_results_RMSE_temp.csv")
runs <- runs[rev(seq_len(nrow(runs))), setdiff(names(runs), "DateTime")]
runs <- data.frame(evaluation = seq_len(nrow(runs)), runs, check.names = FALSE)
write.csv(runs, "evaluations.csv", row.names = FALSE)
best <- runs[which.min(runs$RMSE), c(calib_setup$pars, "RMSE")]
write.csv(best, "best_parameters.csv", row.names = FALSE)
# glmtools prints the last evaluated set as "calibrated"; the best set is this one
cat("\nbest set (evaluation", runs$evaluation[which.min(runs$RMSE)], "of", nrow(runs), "):\n")
print(best, row.names = FALSE)
