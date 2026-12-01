# Hourly DWD data of station 4625 (Schwerin) with the R package rdwd, gaps filled from
# nearby stations. This download is the basis of the GLM forcing.
#
#Rscript preprocessing/download_dwd.R (from the GLM_Schwerin folder)
#inputs/raw/meteo/4625_Schwerin_consolidated.csv (hourly, UTC)
#
# Other stations or periods: change PRIMARY_STATION, BACKUP_STATIONS and the dates below.

library(rdwd)   # install.packages("rdwd")

# =============================================================================
# STATION DEFINITIONS - PRIMARY + BACKUP STATIONS (ordered by proximity)
# =============================================================================
# Primary station with complete hourly data
PRIMARY_STATION <- list(id = 4625, name = "Schwerin")

# Backup stations ordered by distance/relevance for gap-filling
# These will be used to fill any missing data from the primary station
BACKUP_STATIONS <- data.frame(
  id = c(4626, 4627, 4163, 2272, 3090, 2909),
  name = c("Schwerin-Goerries", "Schwerin-Muess", "Retgendorf",
           "Ventschow", "Luebstorf", "Leezen"),
  distance_km = c(3.5, 4.2, 8.5, 12.0, 10.5, 9.8),  # Approximate distances
  stringsAsFactors = FALSE
)

# Order by distance
BACKUP_STATIONS <- BACKUP_STATIONS[order(BACKUP_STATIONS$distance_km), ]

cat("=== Station Priority Configuration ===\n")
cat(sprintf("PRIMARY: %d - %s (all hourly variables)\n",
            PRIMARY_STATION$id, PRIMARY_STATION$name))
cat("\nBACKUP STATIONS (for gap-filling, ordered by proximity):\n")
for (i in 1:nrow(BACKUP_STATIONS)) {
  cat(sprintf("  %d. %d - %s (~%.1f km)\n", i, BACKUP_STATIONS$id[i],
              BACKUP_STATIONS$name[i], BACKUP_STATIONS$distance_km[i]))
}

# =============================================================================
# DATE RANGE CONFIGURATION
# =============================================================================
start.date <- as.POSIXct("1994-01-01 00:00:00", tz = "GMT")
end.date <- as.POSIXct("2023-12-31 23:00:00", tz = "GMT")

cat(sprintf("\nDate range: %s to %s\n", start.date, end.date))

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

# Function to interpolate NA values
interpolate_na <- function(df, time_col, value_col) {
  na_idx <- which(is.na(df[[value_col]]))
  if (length(na_idx) > 0 && length(na_idx) < nrow(df)) {
    valid_idx <- which(!is.na(df[[value_col]]))
    if (length(valid_idx) > 1) {
      df[[value_col]][na_idx] <- approx(
        x = df[[time_col]][valid_idx],
        y = df[[value_col]][valid_idx],
        xout = df[[time_col]][na_idx]
      )$y
    }
  }
  return(df)
}

# Function to safely download and extract DWD data
safe_download <- function(station_id, resolution, variable, period = "h", quiet = FALSE) {
  tryCatch({
    link <- selectDWD(id = station_id, res = resolution, var = variable, per = period)
    data <- dataDWD(link)
    return(data)
  }, error = function(e) {
    if (!quiet) {
      cat(sprintf("    [No data] %s for station %d\n", variable, station_id))
    }
    return(NULL)
  })
}

# Function to fill gaps in primary data from backup station
fill_gaps_from_backup <- function(primary_df, backup_data, time_col, value_col, backup_value_col) {
  if (is.null(backup_data)) return(primary_df)

  na_idx <- which(is.na(primary_df[[value_col]]))
  if (length(na_idx) == 0) return(primary_df)

  # Match backup data to primary timestamps
  backup_values <- backup_data[[backup_value_col]][match(primary_df$UTC[na_idx], backup_data$MESS_DATUM)]
  filled_count <- sum(!is.na(backup_values))

  if (filled_count > 0) {
    primary_df[[value_col]][na_idx] <- backup_values
  }

  return(list(df = primary_df, filled = filled_count))
}

# =============================================================================
# MAIN FUNCTION: Extract data with gap-filling from backup stations
# =============================================================================
extract_data_with_gapfill <- function(primary_id, primary_name, backup_stations,
                                       start.date, end.date) {

  cat("\n", strrep("=", 60), "\n", sep = "")
  cat(sprintf("=== EXTRACTING DATA: Primary Station %d (%s) ===\n", primary_id, primary_name))
  cat(strrep("=", 60), "\n", sep = "")

  # Create time series data frame
  df <- data.frame(UTC = seq.POSIXt(from = start.date, to = end.date, by = "hour"))
  n_hours <- nrow(df)
  cat(sprintf("Time series: %d hours (%.1f years)\n\n", n_hours, n_hours / 8760))

  # Track data sources
  sources <- list()

  # =========================================================================
  # 1. AIR TEMPERATURE & HUMIDITY
  # =========================================================================
  cat("--- Air Temperature & Humidity ---\n")
  cat(sprintf("  [Primary] Station %d...\n", primary_id))
  data_at <- safe_download(primary_id, "hourly", "air_temperature")

  if (!is.null(data_at)) {
    df$airT <- data_at$TT_TU[match(df$UTC, data_at$MESS_DATUM)]
    df$relH <- data_at$RF_TU[match(df$UTC, data_at$MESS_DATUM)]
    sources$airT <- primary_name
    sources$relH <- primary_name
  }

  # Try backup stations if needed
  for (i in 1:nrow(backup_stations)) {
    if (is.null(df$airT) || all(is.na(df$airT))) {
      cat(sprintf("  [Backup %d] Station %d (%s)...\n", i,
                  backup_stations$id[i], backup_stations$name[i]))
      backup_data <- safe_download(backup_stations$id[i], "hourly", "air_temperature", quiet = TRUE)
      if (!is.null(backup_data)) {
        df$airT <- backup_data$TT_TU[match(df$UTC, backup_data$MESS_DATUM)]
        df$relH <- backup_data$RF_TU[match(df$UTC, backup_data$MESS_DATUM)]
        sources$airT <- backup_stations$name[i]
        sources$relH <- backup_stations$name[i]
        break
      }
    }
  }

  # Interpolate remaining gaps
  if (!is.null(df$airT)) {
    df <- interpolate_na(df, "UTC", "airT")
    df <- interpolate_na(df, "UTC", "relH")
  }
  cat(sprintf("  Result: airT NAs=%d, relH NAs=%d | Source: %s\n",
              sum(is.na(df$airT)), sum(is.na(df$relH)),
              ifelse(is.null(sources$airT), "NONE", sources$airT)))

  # =========================================================================
  # 2. WIND
  # =========================================================================
  cat("\n--- Wind Data ---\n")
  cat(sprintf("  [Primary] Station %d...\n", primary_id))
  data_wi <- safe_download(primary_id, "hourly", "wind")

  if (!is.null(data_wi)) {
    df$windV <- data_wi$F[match(df$UTC, data_wi$MESS_DATUM)]
    df$windD <- data_wi$D[match(df$UTC, data_wi$MESS_DATUM)]
    sources$wind <- primary_name
  }

  for (i in 1:nrow(backup_stations)) {
    if (is.null(df$windV) || all(is.na(df$windV))) {
      cat(sprintf("  [Backup %d] Station %d (%s)...\n", i,
                  backup_stations$id[i], backup_stations$name[i]))
      backup_data <- safe_download(backup_stations$id[i], "hourly", "wind", quiet = TRUE)
      if (!is.null(backup_data)) {
        df$windV <- backup_data$F[match(df$UTC, backup_data$MESS_DATUM)]
        df$windD <- backup_data$D[match(df$UTC, backup_data$MESS_DATUM)]
        sources$wind <- backup_stations$name[i]
        break
      }
    }
  }

  if (!is.null(df$windV)) {
    df <- interpolate_na(df, "UTC", "windV")
    df <- interpolate_na(df, "UTC", "windD")
  }
  cat(sprintf("  Result: windV NAs=%d, windD NAs=%d | Source: %s\n",
              sum(is.na(df$windV)), sum(is.na(df$windD)),
              ifelse(is.null(sources$wind), "NONE", sources$wind)))

  # =========================================================================
  # 3. PRESSURE
  # =========================================================================
  cat("\n--- Pressure Data ---\n")
  cat(sprintf("  [Primary] Station %d...\n", primary_id))
  data_pr <- safe_download(primary_id, "hourly", "pressure")

  if (!is.null(data_pr)) {
    df$press <- data_pr$P[match(df$UTC, data_pr$MESS_DATUM)]
    df$press0 <- data_pr$P0[match(df$UTC, data_pr$MESS_DATUM)]
    sources$pressure <- primary_name
  }

  for (i in 1:nrow(backup_stations)) {
    if (is.null(df$press) || all(is.na(df$press))) {
      cat(sprintf("  [Backup %d] Station %d (%s)...\n", i,
                  backup_stations$id[i], backup_stations$name[i]))
      backup_data <- safe_download(backup_stations$id[i], "hourly", "pressure", quiet = TRUE)
      if (!is.null(backup_data)) {
        df$press <- backup_data$P[match(df$UTC, backup_data$MESS_DATUM)]
        df$press0 <- backup_data$P0[match(df$UTC, backup_data$MESS_DATUM)]
        sources$pressure <- backup_stations$name[i]
        break
      }
    }
  }

  if (!is.null(df$press)) {
    df <- interpolate_na(df, "UTC", "press")
    df <- interpolate_na(df, "UTC", "press0")
  }
  cat(sprintf("  Result: press NAs=%d, press0 NAs=%d | Source: %s\n",
              sum(is.na(df$press)), sum(is.na(df$press0)),
              ifelse(is.null(sources$pressure), "NONE", sources$pressure)))

  # =========================================================================
  # 4. CLOUDINESS
  # =========================================================================
  cat("\n--- Cloudiness Data ---\n")
  cat(sprintf("  [Primary] Station %d...\n", primary_id))
  data_cl <- safe_download(primary_id, "hourly", "cloudiness")

  if (!is.null(data_cl)) {
    df$cloud <- data_cl$V_N[match(df$UTC, data_cl$MESS_DATUM)]
    df$cloud[which(df$cloud == -1)] <- 8  # Foggy = full cloud
    sources$cloud <- primary_name
  }

  for (i in 1:nrow(backup_stations)) {
    if (is.null(df$cloud) || all(is.na(df$cloud))) {
      cat(sprintf("  [Backup %d] Station %d (%s)...\n", i,
                  backup_stations$id[i], backup_stations$name[i]))
      backup_data <- safe_download(backup_stations$id[i], "hourly", "cloudiness", quiet = TRUE)
      if (!is.null(backup_data)) {
        df$cloud <- backup_data$V_N[match(df$UTC, backup_data$MESS_DATUM)]
        df$cloud[which(df$cloud == -1)] <- 8
        sources$cloud <- backup_stations$name[i]
        break
      }
    }
  }

  if (!is.null(df$cloud)) {
    df <- interpolate_na(df, "UTC", "cloud")
  }
  cat(sprintf("  Result: cloud NAs=%d | Source: %s\n",
              sum(is.na(df$cloud)),
              ifelse(is.null(sources$cloud), "NONE", sources$cloud)))

  # =========================================================================
  # 5. PRECIPITATION
  # =========================================================================
  cat("\n--- Precipitation Data ---\n")
  cat(sprintf("  [Primary] Station %d...\n", primary_id))
  data_rain <- safe_download(primary_id, "hourly", "precipitation")

  if (!is.null(data_rain)) {
    df$rain <- data_rain$R1[match(df$UTC, data_rain$MESS_DATUM)]
    sources$rain <- primary_name
  }

  # Try backup for precipitation (Ventschow 2272 has hourly precip)
  for (i in 1:nrow(backup_stations)) {
    na_count <- sum(is.na(df$rain))
    if (is.null(df$rain) || na_count > n_hours * 0.1) {  # >10% missing
      cat(sprintf("  [Backup %d] Station %d (%s) for gap-fill...\n", i,
                  backup_stations$id[i], backup_stations$name[i]))
      backup_data <- safe_download(backup_stations$id[i], "hourly", "precipitation", quiet = TRUE)
      if (!is.null(backup_data)) {
        if (is.null(df$rain)) {
          df$rain <- backup_data$R1[match(df$UTC, backup_data$MESS_DATUM)]
          sources$rain <- backup_stations$name[i]
        } else {
          # Fill only NAs
          na_idx <- which(is.na(df$rain))
          backup_vals <- backup_data$R1[match(df$UTC[na_idx], backup_data$MESS_DATUM)]
          df$rain[na_idx] <- backup_vals
          filled <- sum(!is.na(backup_vals))
          if (filled > 0) {
            cat(sprintf("    Filled %d values from %s\n", filled, backup_stations$name[i]))
          }
        }
      }
    }
  }

  # Fill remaining NAs with 0 (assuming no rain if no data)
  if (!is.null(df$rain) && any(is.na(df$rain))) {
    df$rain[is.na(df$rain)] <- 0
  }
  cat(sprintf("  Result: rain NAs=%d | Source: %s\n",
              sum(is.na(df$rain)),
              ifelse(is.null(sources$rain), "NONE", sources$rain)))

  # =========================================================================
  # 6. SOLAR RADIATION (10-minute resolution -> aggregated to hourly)
  # =========================================================================
  cat("\n--- Solar Radiation Data ---\n")
  cat(sprintf("  [Primary] Station %d...\n", primary_id))
  data_solar <- safe_download(primary_id, "10_minutes", "solar")

  # Helper function to process solar data (handles list or data.frame)
  process_solar <- function(solar_data) {
    # If it's a list of data frames, combine them
    if (is.list(solar_data) && !is.data.frame(solar_data)) {
      # Check if it's a list of data frames
      n_files <- length(solar_data)
      if (n_files > 0 && is.data.frame(solar_data[[1]])) {
        # Find common columns
        common_cols <- Reduce(intersect, lapply(solar_data, names))

        # We need at least MESS_DATUM and a solar column
        if (!"MESS_DATUM" %in% common_cols) return(NULL)

        # Find solar column in common columns
        solar_col <- NULL
        for (col in c("FG_LBERG", "GS_10", "FG_10", "SD_10")) {
          if (col %in% common_cols) {
            solar_col <- col
            break
          }
        }

        if (is.null(solar_col)) {
          cat(sprintf("    Available common columns: %s\n", paste(common_cols, collapse=", ")))
          return(NULL)
        }

        cat(sprintf("    Using column: %s (combined from %d files)\n", solar_col, n_files))

        # Extract only needed columns and combine
        combined_data <- do.call(rbind, lapply(solar_data, function(x) {
          x[, c("MESS_DATUM", solar_col), drop = FALSE]
        }))

        # Aggregate 10-minute data to hourly
        combined_data$hour <- format(combined_data$MESS_DATUM, "%Y-%m-%d %H:00:00")
        solar_hourly <- aggregate(combined_data[[solar_col]],
                                  by = list(hour = combined_data$hour),
                                  FUN = function(x) mean(x, na.rm = TRUE))
        names(solar_hourly) <- c("hour", "solar_value")
        solar_hourly$hour <- as.POSIXct(solar_hourly$hour, tz = "GMT")

        return(solar_hourly)
      } else {
        return(NULL)
      }
    }

    if (!is.data.frame(solar_data)) return(NULL)

    # Find the solar column (global radiation)
    solar_col <- NULL
    for (col in c("FG_LBERG", "GS_10", "FG_10", "SD_10")) {
      if (col %in% names(solar_data)) {
        solar_col <- col
        break
      }
    }

    if (is.null(solar_col)) {
      cat(sprintf("    Available columns: %s\n", paste(names(solar_data), collapse=", ")))
      return(NULL)
    }

    cat(sprintf("    Using column: %s\n", solar_col))

    # Aggregate 10-minute data to hourly
    solar_data$hour <- format(solar_data$MESS_DATUM, "%Y-%m-%d %H:00:00")
    solar_hourly <- aggregate(solar_data[[solar_col]],
                              by = list(hour = solar_data$hour),
                              FUN = function(x) mean(x, na.rm = TRUE))
    names(solar_hourly) <- c("hour", "solar_value")
    solar_hourly$hour <- as.POSIXct(solar_hourly$hour, tz = "GMT")

    return(solar_hourly)
  }

  if (!is.null(data_solar)) {
    solar_hourly <- process_solar(data_solar)
    if (!is.null(solar_hourly)) {
      df$solar <- solar_hourly$solar_value[match(df$UTC, solar_hourly$hour)]
      sources$solar <- primary_name
    }
  }

  for (i in 1:nrow(backup_stations)) {
    if (is.null(df$solar) || all(is.na(df$solar))) {
      cat(sprintf("  [Backup %d] Station %d (%s)...\n", i,
                  backup_stations$id[i], backup_stations$name[i]))
      backup_data <- safe_download(backup_stations$id[i], "10_minutes", "solar", quiet = TRUE)
      if (!is.null(backup_data)) {
        solar_hourly <- process_solar(backup_data)
        if (!is.null(solar_hourly)) {
          df$solar <- solar_hourly$solar_value[match(df$UTC, solar_hourly$hour)]
          sources$solar <- backup_stations$name[i]
          break
        }
      }
    }
  }

  if (!is.null(df$solar)) {
    df <- interpolate_na(df, "UTC", "solar")
  }
  cat(sprintf("  Result: solar NAs=%d | Source: %s\n",
              sum(is.na(df$solar)),
              ifelse(is.null(sources$solar), "NONE", sources$solar)))

  # =========================================================================
  # SUMMARY
  # =========================================================================
  cat("\n", strrep("=", 60), "\n", sep = "")
  cat("=== DATA EXTRACTION SUMMARY ===\n")
  cat(sprintf("Total hours: %d\n", n_hours))
  cat("\nData sources used:\n")
  for (var in names(sources)) {
    cat(sprintf("  %s: %s\n", var, sources[[var]]))
  }

  cat("\nFinal NA counts:\n")
  for (col in c("airT", "relH", "windV", "windD", "press", "press0", "cloud", "rain", "solar")) {
    if (col %in% names(df)) {
      na_pct <- round(100 * sum(is.na(df[[col]])) / n_hours, 2)
      cat(sprintf("  %s: %d NAs (%.2f%%)\n", col, sum(is.na(df[[col]])), na_pct))
    } else {
      cat(sprintf("  %s: NOT AVAILABLE\n", col))
    }
  }

  return(list(data = df, sources = sources))
}

# =============================================================================
# MAIN EXECUTION
# =============================================================================

# Extract data from primary station with gap-filling from backups
result <- extract_data_with_gapfill(
  primary_id = PRIMARY_STATION$id,
  primary_name = PRIMARY_STATION$name,
  backup_stations = BACKUP_STATIONS,
  start.date = start.date,
  end.date = end.date
)

# Get the final data frame
climate_data <- result$data

# Save the consolidated output file
out_dir <- file.path("inputs", "raw", "meteo")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
csv_file <- file.path(out_dir, sprintf("%d_%s_consolidated.csv", PRIMARY_STATION$id, PRIMARY_STATION$name))
write.csv(climate_data, csv_file, row.names = FALSE)
cat(sprintf("\n=== Saved: %s ===\n", csv_file))

cat("\n=== Data extraction completed successfully ===\n")
