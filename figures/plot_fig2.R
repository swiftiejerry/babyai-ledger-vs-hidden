#!/usr/bin/env Rscript
# Fig. 2 (V2) -- Native grid frameless four-cell composition and tabular forest plots.
# Visual grammar cloned from paper-redraw rf-0111 (Panel a), rf-0087 (Panel b), rf-0088 (Panel c).
#
# Run:
#   Rscript plot_fig2.R

suppressPackageStartupMessages({
  library(grid)
  library(jsonlite)
})

args <- commandArgs(FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
here <- if (length(file_arg)) {
  dirname(normalizePath(sub("^--file=", "", file_arg[1]), winslash = "/", mustWork = TRUE))
} else {
  getwd()
}
root <- normalizePath(file.path(here, ".."), winslash = "/", mustWork = TRUE)
stage_dir <- Sys.getenv("V4_FIG_STAGE", unset = file.path(tempdir(), "v4_fig2"))
dir.create(stage_dir, recursive = TRUE, showWarnings = FALSE)
setwd(here)

# Palette (colorblind-safe Nature system)
INK <- "#17232C"
MUTED <- "#46515C"
LIGHT <- "#637381"
GRID_LINE <- "#E5E8EB"
AXIS_COL <- "#46515C"
ZEBRA <- "#F6F8F9"
SUBHDR <- "#EAEFF3"

COBALT <- "#2C5F8A"
TEAL <- "#167C80"
AMBER <- "#C96A29"
CELL_A <- "#2C5F8A"   # treated-only win
CELL_B <- "#C96A29"   # comparator-only win
CELL_C <- "#7BA6A4"   # both succeed
CELL_D <- "#D8DFE4"   # both fail

FONT <- "Arial"
gp <- function(...) grid::gpar(..., fontfamily = FONT)

# Load and assert exact match against frozen RECALCULATED_SUMMARY.json
read_f2 <- function(contrast) {
  folder <- switch(
    contrast,
    L = "F2_L_ledger_repair",
    H = "F2_H_task_hidden",
    S = "F2_S_no_fault_descriptive"
  )
  p <- file.path(root, "data/derived/figure_inputs/plot_data", folder, "plot_values.csv")
  d <- read.csv(
    p, check.names = FALSE, fileEncoding = "UTF-8-BOM",
    stringsAsFactors = FALSE,
    colClasses = c(treated_arm = "character", comparator_arm = "character")
  )
  names(d)[1] <- sub("^\ufeff", "", names(d)[1])
  for (col in c("controller", "contrast", "treated_arm", "comparator_arm", "category")) {
    d[[col]] <- as.character(d[[col]])
  }
  d
}

d <- do.call(rbind, lapply(c("L", "H", "S"), read_f2))
d$common_success <- NA_integer_
d$common_failure <- NA_integer_
d$mcnemar_p <- NA_real_

for (ctr in c("C1", "C3", "C4")) {
  sp <- file.path(
    root, "data/receipts", ctr, "RECALCULATED_SUMMARY.json"
  )
  s <- fromJSON(sp, simplifyVector = FALSE)
  for (g in c("L", "H", "S")) {
    idx <- which(d$controller == ctr & d$contrast == g)
    stopifnot(length(idx) == 1)
    con <- s$contrasts[[g]]
    stopifnot(
      d$discordant_treated_only[idx] == con$a,
      d$discordant_comparator_only[idx] == con$b
    )
    d$common_success[idx] <- as.integer(con$common_success)
    d$common_failure[idx] <- as.integer(con$common_failure)
    d$mcnemar_p[idx] <- as.numeric(con$mcnemar_exact_two_sided_p)
  }
}

stopifnot(all(d$discordant_treated_only + d$discordant_comparator_only + d$common_success + d$common_failure == 1000L))

fmt_p <- function(p) {
  if (p < 1e-10) {
    sprintf("%.2e", p)
  } else if (p < 0.001) {
    sprintf("%.2e", p)
  } else {
    sprintf("%.4f", p)
  }
}

draw_fig2 <- function() {
  grid.newpage()
  grid.rect(gp = gp(fill = "#FFFFFF", col = NA))

  # =========================================================================
  # PANEL a: Four-cell paired McNemar composition (rf-0111 style)
  # =========================================================================
  grid.text("a", x = 0.015, y = 0.985, just = c("left", "top"), gp = gp(fontsize = 11.0, fontface = "bold", col = INK))
  grid.text(
    "Four-cell paired McNemar composition across valid controllers",
    x = 0.042, y = 0.983, just = c("left", "top"),
    gp = gp(fontsize = 8.8, fontface = "bold", col = INK)
  )
  grid.text(
    "Each bar partitions n = 1,000 paired opportunities into discordant (a, b) and concordant (c, d) outcomes",
    x = 0.042, y = 0.960, just = c("left", "top"),
    gp = gp(fontsize = 5.9, col = MUTED)
  )

  # Compact inline legend for Panel a
  leg_items <- list(
    list(lbl = "Treated-only win (a)", col = CELL_A, x = 0.195),
    list(lbl = "Comparator-only win (b)", col = CELL_B, x = 0.345),
    list(lbl = "Both succeed (c)", col = CELL_C, x = 0.515),
    list(lbl = "Both fail (d)", col = CELL_D, x = 0.640)
  )
  for (it in leg_items) {
    grid.rect(x = it$x, y = 0.931, width = 0.015, height = 0.011, just = c("left", "center"), gp = gp(fill = it$col, col = "#94A3B8", lwd = 0.4))
    grid.text(it$lbl, x = it$x + 0.020, y = 0.931, just = c("left", "center"), gp = gp(fontsize = 5.6, col = INK))
  }

  # Headers for Panel a table columns
  bar_x0 <- 0.195
  bar_x1 <- 0.675
  col_a <- 0.745
  col_b <- 0.805
  col_c <- 0.875
  col_d <- 0.950

  grid.text("Contrast / Ctr", x = 0.020, y = 0.908, just = c("left", "center"), gp = gp(fontsize = 6.2, fontface = "bold", col = MUTED))
  grid.text("Outcome share (%)", x = (bar_x0 + bar_x1) / 2, y = 0.908, just = c("center", "center"), gp = gp(fontsize = 6.2, fontface = "bold", col = MUTED))
  grid.text("a", x = col_a, y = 0.908, just = c("right", "center"), gp = gp(fontsize = 6.2, fontface = "bold", col = CELL_A))
  grid.text("b", x = col_b, y = 0.908, just = c("right", "center"), gp = gp(fontsize = 6.2, fontface = "bold", col = CELL_B))
  grid.text("c", x = col_c, y = 0.908, just = c("right", "center"), gp = gp(fontsize = 6.2, fontface = "bold", col = "#2D6A68"))
  grid.text("d", x = col_d, y = 0.908, just = c("right", "center"), gp = gp(fontsize = 6.2, fontface = "bold", col = LIGHT))

  # 9 rows ordered L (C1,C3,C4), H (C1,C3,C4), S (C1,C3,C4)
  pa_order <- list(
    c("L", "C1"), c("L", "C3"), c("L", "C4"),
    c("H", "C1"), c("H", "C3"), c("H", "C4"),
    c("S", "C1"), c("S", "C3"), c("S", "C4")
  )
  y_top_a <- 0.890
  rh_a <- 0.020
  gap_a <- c(0, 0, 0, 0.007, 0.007, 0.007, 0.014, 0.014, 0.014)
  ys_a <- y_top_a - (seq_len(9) - 0.5) * rh_a - gap_a

  # Vertical reference gridlines inside stacked bars
  y_bot_a <- tail(ys_a, 1) - rh_a * 0.55
  for (pct in c(0, 0.25, 0.50, 0.75, 1.0)) {
    xx <- bar_x0 + pct * (bar_x1 - bar_x0)
    grid.segments(xx, y_bot_a, xx, y_top_a + 0.004, gp = gp(col = GRID_LINE, lwd = 0.6))
  }

  # Group brackets on left
  grp_labels <- list(
    list(lbl = "L (11 vs 01)", idx = 1:3, col = COBALT),
    list(lbl = "H (11 vs 10)", idx = 4:6, col = AMBER),
    list(lbl = "S (Nz vs N)", idx = 7:9, col = LIGHT)
  )
  for (g in grp_labels) {
    y_hi <- ys_a[min(g$idx)] + rh_a * 0.42
    y_lo <- ys_a[max(g$idx)] - rh_a * 0.42
    grid.segments(0.018, y_lo, 0.018, y_hi, gp = gp(col = g$col, lwd = 1.6))
    grid.text(g$lbl, x = 0.026, y = (y_hi + y_lo) / 2, just = c("left", "center"), gp = gp(fontsize = 6.0, fontface = "bold", col = g$col))
  }

  for (i in seq_len(9)) {
    ctr <- pa_order[[i]][2]
    con <- pa_order[[i]][1]
    row <- d[d$controller == ctr & d$contrast == con, ]
    yy <- ys_a[i]

    # Subtle zebra background across row label & counts
    if (i %% 2 == 1) {
      grid.rect(x = 0.135, y = yy, width = 0.052, height = rh_a * 0.92, just = c("left", "center"), gp = gp(fill = ZEBRA, col = NA))
      grid.rect(x = 0.688, y = yy, width = 0.295, height = rh_a * 0.92, just = c("left", "center"), gp = gp(fill = ZEBRA, col = NA))
    }
    grid.text(ctr, x = 0.155, y = yy, just = c("center", "center"), gp = gp(fontsize = 6.2, fontface = "bold", col = INK))

    # Stacked horizontal composition segments
    vals <- c(row$discordant_treated_only, row$discordant_comparator_only, row$common_success, row$common_failure) / 1000
    cols <- c(CELL_A, CELL_B, CELL_C, CELL_D)
    cur_x <- bar_x0
    for (k in seq_len(4)) {
      if (vals[k] > 0) {
        w <- vals[k] * (bar_x1 - bar_x0)
        grid.rect(x = cur_x, y = yy, width = w, height = rh_a * 0.68, just = c("left", "center"), gp = gp(fill = cols[k], col = "#FFFFFF", lwd = 0.55))
        cur_x <- cur_x + w
      }
    }

    # Right aligned exact counts
    grid.text(format(row$discordant_treated_only, big.mark = ","), x = col_a, y = yy, just = c("right", "center"), gp = gp(fontsize = 5.9, col = INK))
    grid.text(format(row$discordant_comparator_only, big.mark = ","), x = col_b, y = yy, just = c("right", "center"), gp = gp(fontsize = 5.9, col = INK))
    grid.text(format(row$common_success, big.mark = ","), x = col_c, y = yy, just = c("right", "center"), gp = gp(fontsize = 5.9, col = INK))
    grid.text(format(row$common_failure, big.mark = ","), x = col_d, y = yy, just = c("right", "center"), gp = gp(fontsize = 5.9, col = MUTED))
  }

  # Open x-axis at bottom of Panel a
  grid.segments(bar_x0, y_bot_a, bar_x1, y_bot_a, gp = gp(col = AXIS_COL, lwd = 0.75))
  for (pct in c(0, 0.25, 0.50, 0.75, 1.0)) {
    xx <- bar_x0 + pct * (bar_x1 - bar_x0)
    grid.segments(xx, y_bot_a, xx, y_bot_a - 0.005, gp = gp(col = AXIS_COL, lwd = 0.7))
    grid.text(paste0(pct * 100, "%"), x = xx, y = y_bot_a - 0.015, just = c("center", "center"), gp = gp(fontsize = 5.8, col = MUTED))
  }

  # Shared column x-anchors for Panels b & c (rf-0087 / rf-0088 frameless tabular forest)
  xc_ctr <- 0.022
  xc_arm <- 0.075
  xc_suc <- 0.180
  xc_ab  <- 0.256
  fx0    <- 0.282
  fx1    <- 0.515
  xc_est <- 0.532
  xc_pv  <- 0.755
  xc_cat <- 0.768

  # =========================================================================
  # PANEL b: Primary contrast L (11 vs 01) [0, +100] pp
  # =========================================================================
  grid.text("b", x = 0.015, y = 0.640, just = c("left", "top"), gp = gp(fontsize = 11.0, fontface = "bold", col = INK))
  grid.text(
    "Primary contrast L: explicit ledger repair (arm 11 vs arm 01)",
    x = 0.042, y = 0.638, just = c("left", "top"),
    gp = gp(fontsize = 8.8, fontface = "bold", col = INK)
  )
  grid.text(
    "Paired Clopper–Pearson difference bounds (one-sided α = 0.05/26); no cross-controller pooling",
    x = 0.042, y = 0.615, just = c("left", "top"),
    gp = gp(fontsize = 5.9, col = MUTED)
  )

  hb_y <- 0.585
  grid.text("Ctr", x = xc_ctr, y = hb_y, just = c("left", "center"), gp = gp(fontsize = 6.1, fontface = "bold", col = MUTED))
  grid.text("Arms", x = xc_arm, y = hb_y, just = c("left", "center"), gp = gp(fontsize = 6.1, fontface = "bold", col = MUTED))
  grid.text("Successes", x = xc_suc, y = hb_y, just = c("right", "center"), gp = gp(fontsize = 6.1, fontface = "bold", col = MUTED))
  grid.text("a : b", x = xc_ab, y = hb_y, just = c("right", "center"), gp = gp(fontsize = 6.1, fontface = "bold", col = MUTED))
  grid.text("Difference (pp)", x = (fx0 + fx1) / 2, y = hb_y, just = c("center", "center"), gp = gp(fontsize = 6.1, fontface = "bold", col = MUTED))
  grid.text("Estimate [CP bounds]", x = xc_est, y = hb_y, just = c("left", "center"), gp = gp(fontsize = 6.1, fontface = "bold", col = MUTED))
  grid.text("McNemar p", x = xc_pv, y = hb_y, just = c("right", "center"), gp = gp(fontsize = 6.1, fontface = "bold", col = MUTED))
  grid.text("Frozen category", x = xc_cat, y = hb_y, just = c("left", "center"), gp = gp(fontsize = 6.1, fontface = "bold", col = MUTED))

  mapx_b <- function(v) fx0 + (v - (-5)) / (105 - (-5)) * (fx1 - fx0)
  rh_b <- 0.028
  ys_b <- 0.556 - (seq_len(3) - 1) * rh_b
  yb_top <- 0.573
  yb_bot <- tail(ys_b, 1) - rh_b * 0.52

  # Vertical gridlines & zero line
  for (v in c(0, 25, 50, 75, 100)) {
    xx <- mapx_b(v)
    grid.segments(xx, yb_bot, xx, yb_top, gp = gp(col = if (v == 0) LIGHT else GRID_LINE, lwd = if (v == 0) 0.9 else 0.6, lty = if (v == 0) 2 else 1))
  }

  for (i in seq_len(3)) {
    ctr <- c("C1", "C3", "C4")[i]
    row <- d[d$controller == ctr & d$contrast == "L", ]
    yy <- ys_b[i]
    bg <- if (i %% 2 == 1) ZEBRA else "#FFFFFF"
    grid.rect(x = 0.015, y = yy, width = 0.970, height = rh_b * 0.92, just = c("left", "center"), gp = gp(fill = bg, col = NA))
    # White column separators (rf-0087 hallmark)
    for (sx in c(0.272, 0.523)) {
      grid.rect(x = sx, y = yy, width = 0.008, height = rh_b * 0.95, gp = gp(fill = "#FFFFFF", col = NA))
    }

    grid.text(ctr, x = xc_ctr, y = yy, just = c("left", "center"), gp = gp(fontsize = 6.3, fontface = "bold", col = INK))
    grid.text("11 vs 01", x = xc_arm, y = yy, just = c("left", "center"), gp = gp(fontsize = 6.0, col = MUTED))
    grid.text(sprintf("%d / %d", row$success_treated, row$success_comparator), x = xc_suc, y = yy, just = c("right", "center"), gp = gp(fontsize = 6.0, col = INK))
    grid.text(sprintf("%d : %d", row$discordant_treated_only, row$discordant_comparator_only), x = xc_ab, y = yy, just = c("right", "center"), gp = gp(fontsize = 6.0, col = INK))

    # Re-draw vertical line segment over zebra rect
    for (v in c(0, 25, 50, 75, 100)) {
      xx <- mapx_b(v)
      grid.segments(xx, yy - rh_b * 0.46, xx, yy + rh_b * 0.46, gp = gp(col = if (v == 0) LIGHT else GRID_LINE, lwd = if (v == 0) 0.9 else 0.55, lty = if (v == 0) 2 else 1))
    }

    # Whisker + square point
    x_lo <- mapx_b(row$lower_pp)
    x_hi <- mapx_b(row$upper_pp)
    x_es <- mapx_b(row$estimate_pp)
    grid.segments(x_lo, yy, x_hi, yy, gp = gp(col = COBALT, lwd = 1.35))
    grid.segments(x_lo, yy - 0.005, x_lo, yy + 0.005, gp = gp(col = COBALT, lwd = 1.0))
    grid.segments(x_hi, yy - 0.005, x_hi, yy + 0.005, gp = gp(col = COBALT, lwd = 1.0))
    grid.rect(x = x_es, y = yy, width = unit(2.2, "mm"), height = unit(2.2, "mm"), gp = gp(fill = COBALT, col = INK, lwd = 0.5))

    grid.text(sprintf("%+.1f [%+.2f, %+.2f]", row$estimate_pp, row$lower_pp, row$upper_pp), x = xc_est, y = yy, just = c("left", "center"), gp = gp(fontsize = 5.9, col = INK))
    grid.text(fmt_p(row$mcnemar_p), x = xc_pv, y = yy, just = c("right", "center"), gp = gp(fontsize = 5.9, col = INK))
    grid.text(row$category, x = xc_cat, y = yy, just = c("left", "center"), gp = gp(fontsize = 5.7, fontface = "bold", col = COBALT))
  }

  # Open x-axis for Panel b + directional arrow
  grid.segments(mapx_b(0), yb_bot, mapx_b(100), yb_bot, gp = gp(col = AXIS_COL, lwd = 0.75))
  for (v in c(0, 25, 50, 75, 100)) {
    xx <- mapx_b(v)
    grid.segments(xx, yb_bot, xx, yb_bot - 0.005, gp = gp(col = AXIS_COL, lwd = 0.7))
    lbl <- if (v == 0) "0" else paste0("+", v)
    grid.text(lbl, x = xx, y = yb_bot - 0.014, just = c("center", "center"), gp = gp(fontsize = 5.8, col = MUTED))
  }
  grid.segments(mapx_b(5), yb_bot - 0.030, mapx_b(95), yb_bot - 0.030, arrow = arrow(type = "open", ends = "last", length = unit(1.5, "mm")), gp = gp(col = COBALT, lwd = 0.8))
  grid.text("Favors ledger repair (arm 11)", x = mapx_b(50), y = yb_bot - 0.041, just = c("center", "center"), gp = gp(fontsize = 5.7, col = COBALT))

  # =========================================================================
  # PANEL c: H (11 vs 10) and S (Nz vs N) on [-10, +10] pp (rf-0088 + rf-0087)
  # =========================================================================
  grid.text("c", x = 0.015, y = 0.398, just = c("left", "top"), gp = gp(fontsize = 11.0, fontface = "bold", col = INK))
  grid.text(
    "Incremental contrast H (11 vs 10) and no-fault descriptive control S (Nz vs N)",
    x = 0.042, y = 0.396, just = c("left", "top"),
    gp = gp(fontsize = 8.8, fontface = "bold", col = INK)
  )
  grid.text(
    "Common [-10, +10] pp scale; dashed rule separates post-fault H from no-fault control S; shape encodes frozen category",
    x = 0.042, y = 0.373, just = c("left", "top"),
    gp = gp(fontsize = 5.9, col = MUTED)
  )

  hc_y <- 0.343
  grid.text("Ctr", x = xc_ctr, y = hc_y, just = c("left", "center"), gp = gp(fontsize = 6.1, fontface = "bold", col = MUTED))
  grid.text("Arms", x = xc_arm, y = hc_y, just = c("left", "center"), gp = gp(fontsize = 6.1, fontface = "bold", col = MUTED))
  grid.text("Successes", x = xc_suc, y = hc_y, just = c("right", "center"), gp = gp(fontsize = 6.1, fontface = "bold", col = MUTED))
  grid.text("a : b", x = xc_ab, y = hc_y, just = c("right", "center"), gp = gp(fontsize = 6.1, fontface = "bold", col = MUTED))
  grid.text("Difference (pp)", x = (fx0 + fx1) / 2, y = hc_y, just = c("center", "center"), gp = gp(fontsize = 6.1, fontface = "bold", col = MUTED))
  grid.text("Estimate [CP bounds]", x = xc_est, y = hc_y, just = c("left", "center"), gp = gp(fontsize = 6.1, fontface = "bold", col = MUTED))
  grid.text("McNemar p", x = xc_pv, y = hc_y, just = c("right", "center"), gp = gp(fontsize = 6.1, fontface = "bold", col = MUTED))
  grid.text("Frozen category", x = xc_cat, y = hc_y, just = c("left", "center"), gp = gp(fontsize = 6.1, fontface = "bold", col = MUTED))

  mapx_c <- function(v) fx0 + (v - (-10.5)) / (10.5 - (-10.5)) * (fx1 - fx0)
  rh_c <- 0.025

  # Rows: H subheader, C1 H, C3 H, C4 H, S subheader, C1 S, C3 S, C4 S
  c_specs <- list(
    list(typ = "hdr", lbl = "H  11 vs 10  ·  added task-hidden restoration after forced Toggle", y = 0.319),
    list(typ = "dat", ctr = "C1", con = "H", arm = "11 vs 10", y = 0.293),
    list(typ = "dat", ctr = "C3", con = "H", arm = "11 vs 10", y = 0.267),
    list(typ = "dat", ctr = "C4", con = "H", arm = "11 vs 10", y = 0.241),
    list(typ = "hdr", lbl = "S  Nz vs N  ·  no-fault descriptive control (autonomous paths)", y = 0.207),
    list(typ = "dat", ctr = "C1", con = "S", arm = "Nz vs N", y = 0.181),
    list(typ = "dat", ctr = "C3", con = "S", arm = "Nz vs N", y = 0.155),
    list(typ = "dat", ctr = "C4", con = "S", arm = "Nz vs N", y = 0.129)
  )
  yc_bot <- 0.129 - rh_c * 0.55

  for (idx in seq_along(c_specs)) {
    sp <- c_specs[[idx]]
    yy <- sp$y
    if (sp$typ == "hdr") {
      grid.rect(x = 0.015, y = yy, width = 0.970, height = rh_c * 0.86, just = c("left", "center"), gp = gp(fill = SUBHDR, col = NA))
      grid.text(sp$lbl, x = xc_ctr, y = yy, just = c("left", "center"), gp = gp(fontsize = 6.0, fontface = "bold", col = INK))
      next
    }
    row <- d[d$controller == sp$ctr & d$contrast == sp$con, ]
    bg <- if (idx %% 2 == 0) ZEBRA else "#FFFFFF"
    grid.rect(x = 0.015, y = yy, width = 0.970, height = rh_c * 0.92, just = c("left", "center"), gp = gp(fill = bg, col = NA))
    for (sx in c(0.272, 0.523)) {
      grid.rect(x = sx, y = yy, width = 0.008, height = rh_c * 0.95, gp = gp(fill = "#FFFFFF", col = NA))
    }
    for (v in c(-10, -5, 0, 5, 10)) {
      xx <- mapx_c(v)
      grid.segments(xx, yy - rh_c * 0.46, xx, yy + rh_c * 0.46, gp = gp(col = if (v == 0) LIGHT else GRID_LINE, lwd = if (v == 0) 0.9 else 0.55, lty = if (v == 0) 2 else 1))
    }

    grid.text(sp$ctr, x = xc_ctr, y = yy, just = c("left", "center"), gp = gp(fontsize = 6.2, fontface = "bold", col = INK))
    grid.text(sp$arm, x = xc_arm, y = yy, just = c("left", "center"), gp = gp(fontsize = 5.9, col = MUTED))
    grid.text(sprintf("%d / %d", row$success_treated, row$success_comparator), x = xc_suc, y = yy, just = c("right", "center"), gp = gp(fontsize = 5.9, col = INK))
    grid.text(sprintf("%d : %d", row$discordant_treated_only, row$discordant_comparator_only), x = xc_ab, y = yy, just = c("right", "center"), gp = gp(fontsize = 5.9, col = INK))

    cat_str <- row$category
    pt_col <- if (cat_str == "JOINT_WORSE") AMBER else if (cat_str == "RESET_HELPS_WITHOUT_FAULT") TEAL else if (sp$con == "H") COBALT else LIGHT
    x_lo <- mapx_c(row$lower_pp)
    x_hi <- mapx_c(row$upper_pp)
    x_es <- mapx_c(row$estimate_pp)
    grid.segments(x_lo, yy, x_hi, yy, gp = gp(col = pt_col, lwd = 1.3))
    grid.segments(x_lo, yy - 0.0045, x_lo, yy + 0.0045, gp = gp(col = pt_col, lwd = 1.0))
    grid.segments(x_hi, yy - 0.0045, x_hi, yy + 0.0045, gp = gp(col = pt_col, lwd = 1.0))

    if (cat_str == "JOINT_WORSE") {
      grid.rect(x = x_es, y = yy, width = unit(2.2, "mm"), height = unit(2.2, "mm"), gp = gp(fill = AMBER, col = INK, lwd = 0.5))
    } else if (cat_str == "RESET_HELPS_WITHOUT_FAULT") {
      dx_d <- 0.0065
      dy_d <- 0.0075
      grid.polygon(x = c(x_es, x_es + dx_d, x_es, x_es - dx_d), y = c(yy + dy_d, yy, yy - dy_d, yy), gp = gp(fill = TEAL, col = INK, lwd = 0.5))
    } else if (sp$con == "H") {
      grid.rect(x = x_es, y = yy, width = unit(2.0, "mm"), height = unit(2.0, "mm"), gp = gp(fill = "#FFFFFF", col = COBALT, lwd = 1.0))
    } else {
      grid.circle(x = x_es, y = yy, r = unit(1.05, "mm"), gp = gp(fill = "#FFFFFF", col = LIGHT, lwd = 1.0))
    }

    grid.text(sprintf("%+.1f [%+.2f, %+.2f]", row$estimate_pp, row$lower_pp, row$upper_pp), x = xc_est, y = yy, just = c("left", "center"), gp = gp(fontsize = 5.7, col = INK))
    grid.text(fmt_p(row$mcnemar_p), x = xc_pv, y = yy, just = c("right", "center"), gp = gp(fontsize = 5.7, col = INK))
    grid.text(cat_str, x = xc_cat, y = yy, just = c("left", "center"), gp = gp(fontsize = 5.3, fontface = if (cat_str %in% c("JOINT_WORSE", "RESET_HELPS_WITHOUT_FAULT")) "bold" else "plain", col = if (cat_str == "JOINT_WORSE") AMBER else if (cat_str == "RESET_HELPS_WITHOUT_FAULT") TEAL else MUTED))
  }

  # Dashed rule separating H and S
  grid.segments(0.015, 0.224, 0.985, 0.224, gp = gp(col = LIGHT, lwd = 0.85, lty = 2))

  # Open x-axis for Panel c + rf-0087 bidirectional arrows
  grid.segments(mapx_c(-10), yc_bot, mapx_c(10), yc_bot, gp = gp(col = AXIS_COL, lwd = 0.75))
  for (v in c(-10, -5, 0, 5, 10)) {
    xx <- mapx_c(v)
    grid.segments(xx, yc_bot, xx, yc_bot - 0.005, gp = gp(col = AXIS_COL, lwd = 0.7))
    lbl <- if (v > 0) paste0("+", v) else as.character(v)
    grid.text(lbl, x = xx, y = yc_bot - 0.014, just = c("center", "center"), gp = gp(fontsize = 5.8, col = MUTED))
  }
  grid.segments(mapx_c(-9.5), yc_bot - 0.030, mapx_c(-0.8), yc_bot - 0.030, arrow = arrow(type = "open", ends = "first", length = unit(1.4, "mm")), gp = gp(col = AMBER, lwd = 0.75))
  grid.segments(mapx_c(0.8), yc_bot - 0.030, mapx_c(9.5), yc_bot - 0.030, arrow = arrow(type = "open", ends = "last", length = unit(1.4, "mm")), gp = gp(col = TEAL, lwd = 0.75))
  grid.text("Favors comparator", x = mapx_c(-5.2), y = yc_bot - 0.042, just = c("center", "center"), gp = gp(fontsize = 5.6, col = AMBER))
  grid.text("Favors treated", x = mapx_c(5.2), y = yc_bot - 0.042, just = c("center", "center"), gp = gp(fontsize = 5.6, col = TEAL))

  # Two-row crisp 4-shape key in bottom right under Panel c (zero crowding)
  ky1 <- yc_bot - 0.028
  ky2 <- yc_bot - 0.044
  grid.rect(x = 0.560, y = ky1, width = unit(2.0, "mm"), height = unit(2.0, "mm"), gp = gp(fill = AMBER, col = INK, lwd = 0.5))
  grid.text("JOINT_WORSE", x = 0.571, y = ky1, just = c("left", "center"), gp = gp(fontsize = 5.3, col = AMBER, fontface = "bold"))
  grid.rect(x = 0.765, y = ky1, width = unit(1.9, "mm"), height = unit(1.9, "mm"), gp = gp(fill = "#FFFFFF", col = COBALT, lwd = 0.9))
  grid.text("NO_MEANINGFUL_INCREMENT", x = 0.776, y = ky1, just = c("left", "center"), gp = gp(fontsize = 5.3, col = MUTED))

  grid.polygon(x = c(0.560, 0.566, 0.560, 0.554), y = c(ky2 + 0.006, ky2, ky2 - 0.006, ky2), gp = gp(fill = TEAL, col = INK, lwd = 0.5))
  grid.text("RESET_HELPS_WITHOUT_FAULT", x = 0.571, y = ky2, just = c("left", "center"), gp = gp(fontsize = 5.3, col = TEAL, fontface = "bold"))
  grid.circle(x = 0.765, y = ky2, r = unit(0.95, "mm"), gp = gp(fill = "#FFFFFF", col = LIGHT, lwd = 0.9))
  grid.text("NO_EFFECT_WITHOUT_FAULT", x = 0.776, y = ky2, just = c("left", "center"), gp = gp(fontsize = 5.3, col = MUTED))

  # =========================================================================
  # Footnote (>= 5.3 pt, zero forbidden phrases)
  # =========================================================================
  grid.segments(0.015, 0.052, 0.985, 0.052, gp = gp(col = GRID_LINE, lwd = 0.7))
  grid.text(
    paste0(
      "Frozen paired Clopper–Pearson difference bounds (one-sided α = 0.05/26); C1/C3/C4 n = 1,000 paired opportunities each, no pooling.\n",
      "C2 (INCOMPLETE, 428/1,000) and C0 (NOT_RUN / INCOMPLETE, 0 eligible, effect UNKNOWN) are excluded rather than coded as zero."
    ),
    x = 0.015, y = 0.041, just = c("left", "top"),
    gp = gp(fontsize = 5.4, col = MUTED, lineheight = 1.15)
  )
}

# Export via ASCII stage_dir then copy cleanly
png_stage <- file.path(stage_dir, "Fig2.png")
pdf_stage <- file.path(stage_dir, "Fig2.pdf")
svg_stage <- file.path(stage_dir, "Fig2.svg")
eps_stage <- file.path(stage_dir, "Fig2.eps")

ragg::agg_png(png_stage, width = 6.85, height = 7.05, units = "in", res = 300, background = "#FFFFFF")
draw_fig2(); dev.off()

grDevices::cairo_pdf(pdf_stage, width = 6.85, height = 7.05, family = FONT, bg = "#FFFFFF")
draw_fig2(); dev.off()

grDevices::svg(svg_stage, width = 6.85, height = 7.05, family = FONT, bg = "#FFFFFF")
draw_fig2(); dev.off()

grDevices::cairo_ps(eps_stage, width = 6.85, height = 7.05, family = FONT, bg = "#FFFFFF", onefile = FALSE)
draw_fig2(); dev.off()

for (fn in c("Fig2.png", "Fig2.pdf", "Fig2.svg", "Fig2.eps")) {
  ok <- file.copy(file.path(stage_dir, fn), file.path(here, fn), overwrite = TRUE)
  stopifnot(ok)
  cat(fn, file.info(file.path(here, fn))$size, "bytes\n")
}
