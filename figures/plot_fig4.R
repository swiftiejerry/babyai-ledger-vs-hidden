#!/usr/bin/env Rscript
# Main Fig. 4: Terminal composition (rf-0131), success-only horizontal raincloud + separated 720-censoring bars (rf-0015B),
# and both-success paired trajectories (rf-0173). Zero vertical KDE smear at 720; EPS uses opaque RGB clone.

suppressPackageStartupMessages({
  library(grid)
})

args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
here <- if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg[1]), winslash = "/", mustWork = FALSE)) else getwd()
stage_dir <- Sys.getenv("V4_FIG_STAGE", unset = file.path(tempdir(), "v4_fig4"))
dir.create(stage_dir, recursive = TRUE, showWarnings = FALSE)

data_path <- normalizePath(file.path(here, "..", "data", "derived", "all_21k_episodes.csv"), winslash = "/", mustWork = TRUE)
ep_all <- read.csv(
  data_path,
  stringsAsFactors = FALSE,
  colClasses = c(
    controller = "character", opportunity_id = "character", seed = "integer",
    opportunity_step = "integer", mission = "character", door_order = "character",
    arm = "character", steps = "integer", reward = "numeric",
    terminated = "integer", truncated = "integer", success = "integer",
    termination_reason = "character"
  )
)

ep <- ep_all[ep_all$arm %in% c("11", "01"), ]
stopifnot(nrow(ep) == 6000L)
controllers <- c("C1", "C3", "C4")

# Cross-verify exact counts against frozen P0 facts
comp_df <- do.call(rbind, lapply(controllers, function(ctr) {
  do.call(rbind, lapply(c("11", "01"), function(a) {
    s <- ep[ep$controller == ctr & ep$arm == a, ]
    data.frame(
      controller = ctr, arm = a,
      n_succ = sum(s$success == 1L),
      n_term_no_rew = sum(s$terminated == 1L & s$success == 0L),
      n_cens = sum(s$truncated == 1L),
      stringsAsFactors = FALSE
    )
  }))
}))
stopifnot(all(comp_df$n_term_no_rew == 0L))
stopifnot(all(comp_df$n_succ + comp_df$n_cens == 1000L))
stopifnot(identical(comp_df$n_succ, c(940L, 71L, 883L, 117L, 833L, 3L)))

# Paired both-success subset
both_list <- list()
for (ctr in controllers) {
  p11 <- ep[ep$controller == ctr & ep$arm == "11", c("opportunity_id", "steps", "success")]
  p01 <- ep[ep$controller == ctr & ep$arm == "01", c("opportunity_id", "steps", "success")]
  m <- merge(p11, p01, by = "opportunity_id", suffixes = c("_11", "_01"))
  m <- m[m$success_11 == 1L & m$success_01 == 1L, ]
  both_list[[ctr]] <- m
}
stopifnot(nrow(both_list$C1) == 71L, nrow(both_list$C3) == 113L, nrow(both_list$C4) == 2L)

# Font & EPS-safe alpha helper
FONT <- "Arial"
if (requireNamespace("systemfonts", quietly = TRUE)) {
  avail <- unique(systemfonts::system_fonts()$family)
  if (!("Arial" %in% avail)) FONT <- "sans"
}
gp <- function(..., fontfamily = FONT) grid::gpar(..., fontfamily = fontfamily)

col_a <- function(hex, alpha = 1.0, use_alpha = TRUE, bg = "#FFFFFF") {
  if (use_alpha && alpha < 1.0) {
    return(grDevices::adjustcolor(hex, alpha.f = alpha))
  }
  c_fg <- grDevices::col2rgb(hex)[, 1]
  c_bg <- grDevices::col2rgb(bg)[, 1]
  mix <- round((1 - alpha) * c_bg + alpha * c_fg)
  grDevices::rgb(mix[1], mix[2], mix[3], maxColorValue = 255)
}

INK       <- "#17232C"
MUTED     <- "#46515C"
AXIS_COL  <- "#27313A"
GRID_LINE <- "#E5E8EB"
ZEBRA     <- "#F6F8F9"
COBALT    <- "#2C5F8A"
AMBER     <- "#C96A29"
CENSOR_BG <- "#D9DEE2"
CENSOR_TX <- "#46515C"
PAIR_LINE <- "#8D989D"

draw_fig4 <- function(use_alpha = TRUE) {
  grid.newpage()
  grid.rect(gp = gp(fill = "#FFFFFF", col = NA))

  # =========================================================================
  # PANEL a: Mirrored terminal-outcome composition (rf-0131 Panel B clone)
  # =========================================================================
  grid.text("a", x = 0.015, y = 0.988, just = c("left", "top"), gp = gp(fontsize = 11.0, fontface = "bold", col = INK))
  grid.text(
    "Mirrored terminal-outcome composition for arms 11 and 01 (6,000 paired runs)",
    x = 0.038, y = 0.986, just = c("left", "top"),
    gp = gp(fontsize = 9.0, fontface = "bold", col = INK)
  )
  grid.text(
    "Each bar totals 1,000 runs per controller; all zero-reward outcomes end at the 720-step right-censoring horizon",
    x = 0.038, y = 0.966, just = c("left", "top"),
    gp = gp(fontsize = 5.9, col = MUTED)
  )

  # Top legend row (crisp dark border around white 0-termination chip)
  ly <- 0.942
  grid.rect(x = 0.085, y = ly, width = 0.014, height = 0.010, just = c("left", "center"), gp = gp(fill = COBALT, col = INK, lwd = 0.4))
  grid.text("Success (arm 11)", x = 0.104, y = ly, just = c("left", "center"), gp = gp(fontsize = 5.6, col = INK))

  grid.rect(x = 0.238, y = ly, width = 0.014, height = 0.010, just = c("left", "center"), gp = gp(fill = AMBER, col = INK, lwd = 0.4))
  grid.text("Success (arm 01)", x = 0.257, y = ly, just = c("left", "center"), gp = gp(fontsize = 5.6, col = INK))

  grid.rect(x = 0.392, y = ly, width = 0.014, height = 0.010, just = c("left", "center"), gp = gp(fill = "#FFFFFF", col = "#35434A", lwd = 0.7))
  grid.text("Terminated without positive reward (0 in all bars)", x = 0.411, y = ly, just = c("left", "center"), gp = gp(fontsize = 5.6, col = INK))

  grid.rect(x = 0.742, y = ly, width = 0.014, height = 0.010, just = c("left", "center"), gp = gp(fill = CENSOR_BG, col = "#8D989D", lwd = 0.4))
  grid.text("Right-censored (720 steps)", x = 0.761, y = ly, just = c("left", "center"), gp = gp(fontsize = 5.6, col = INK))

  # Geometry for mirrored horizontal bars
  lx0 <- 0.115; lx1 <- 0.448   # left track: 100% -> 0%
  rx0 <- 0.512; rx1 <- 0.845   # right track: 0% -> 100%
  grid.text("Arm 11 (ledger repaired)", x = (lx0 + lx1) / 2, y = 0.916, just = c("center", "center"), gp = gp(fontsize = 6.6, fontface = "bold", col = COBALT))
  grid.text("Controller", x = (lx1 + rx0) / 2, y = 0.916, just = c("center", "center"), gp = gp(fontsize = 6.1, fontface = "bold", col = MUTED))
  grid.text("Arm 01 (ledger faulted)", x = (rx0 + rx1) / 2, y = 0.916, just = c("center", "center"), gp = gp(fontsize = 6.6, fontface = "bold", col = AMBER))

  ay_rows <- c(0.883, 0.848, 0.813)
  bar_h <- 0.022
  ay_bot <- 0.794

  for (i in seq_along(controllers)) {
    ctr <- controllers[i]
    yy <- ay_rows[i]
    r11 <- comp_df[comp_df$controller == ctr & comp_df$arm == "11", ]
    r01 <- comp_df[comp_df$controller == ctr & comp_df$arm == "01", ]

    # Left: 11 from spine lx1 leftward
    w11_succ <- (r11$n_succ / 1000.0) * (lx1 - lx0)
    w11_cens <- (r11$n_cens / 1000.0) * (lx1 - lx0)
    grid.rect(x = lx1 - w11_succ, y = yy, width = w11_succ, height = bar_h, just = c("left", "center"), gp = gp(fill = COBALT, col = "#FFFFFF", lwd = 0.55))
    grid.rect(x = lx0, y = yy, width = w11_cens, height = bar_h, just = c("left", "center"), gp = gp(fill = CENSOR_BG, col = "#FFFFFF", lwd = 0.55))
    grid.text(sprintf("%d / 0 / %d", r11$n_succ, r11$n_cens), x = lx0 - 0.008, y = yy, just = c("right", "center"), gp = gp(fontsize = 5.6, col = INK))

    # Center label channel (leaves 0% edge unobstructed)
    grid.text(ctr, x = (lx1 + rx0) / 2, y = yy, just = c("center", "center"), gp = gp(fontsize = 6.9, fontface = "bold", col = INK))

    # Right: 01 from spine rx0 rightward (guarantee minimum sliver width for 3/1,000 so visible cleanly)
    w01_succ <- max((r01$n_succ / 1000.0) * (rx1 - rx0), 0.0028)
    w01_cens <- (rx1 - rx0) - w01_succ
    grid.rect(x = rx0, y = yy, width = w01_succ, height = bar_h, just = c("left", "center"), gp = gp(fill = AMBER, col = NA))
    grid.rect(x = rx0 + w01_succ, y = yy, width = w01_cens, height = bar_h, just = c("left", "center"), gp = gp(fill = CENSOR_BG, col = "#FFFFFF", lwd = 0.55))
    # White seam between success and censored (only when w01_succ wide enough or subtle line)
    grid.segments(rx0 + w01_succ, yy - bar_h / 2, rx0 + w01_succ, yy + bar_h / 2, gp = gp(col = "#FFFFFF", lwd = 0.55))
    grid.text(sprintf("%d / 0 / %d", r01$n_succ, r01$n_cens), x = rx1 + 0.008, y = yy, just = c("left", "center"), gp = gp(fontsize = 5.6, col = INK))
  }

  # Center spines + bottom percentage ticks (rf-0131 open bottom line)
  grid.segments(lx1, ay_bot, lx1, 0.903, gp = gp(col = AXIS_COL, lwd = 0.75))
  grid.segments(rx0, ay_bot, rx0, 0.903, gp = gp(col = AXIS_COL, lwd = 0.75))
  grid.segments(lx0, ay_bot, lx1, ay_bot, gp = gp(col = AXIS_COL, lwd = 0.75))
  grid.segments(rx0, ay_bot, rx1, ay_bot, gp = gp(col = AXIS_COL, lwd = 0.75))

  for (pct in c(0, 25, 50, 75, 100)) {
    xl <- lx1 - (pct / 100) * (lx1 - lx0)
    xr <- rx0 + (pct / 100) * (rx1 - rx0)
    grid.segments(xl, ay_bot, xl, ay_bot - 0.004, gp = gp(col = AXIS_COL, lwd = 0.65))
    grid.segments(xr, ay_bot, xr, ay_bot - 0.004, gp = gp(col = AXIS_COL, lwd = 0.65))
    grid.text(paste0(pct, "%"), x = xl, y = ay_bot - 0.012, just = c("center", "center"), gp = gp(fontsize = 5.3, col = MUTED))
    grid.text(paste0(pct, "%"), x = xr, y = ay_bot - 0.012, just = c("center", "center"), gp = gp(fontsize = 5.3, col = MUTED))
  }

  # =========================================================================
  # PANEL b: Horizontal raincloud on successful runs + separated 720 censoring
  # =========================================================================
  grid.text("b", x = 0.015, y = 0.755, just = c("left", "top"), gp = gp(fontsize = 11.0, fontface = "bold", col = INK))
  grid.text(
    "Step distributions among successful episodes (horizontal raincloud) and separated 720-step censoring",
    x = 0.038, y = 0.753, just = c("left", "top"),
    gp = gp(fontsize = 8.9, fontface = "bold", col = INK)
  )
  grid.text(
    "Left: log-step rainclouds computed strictly on successful runs (no 720-step KDE smear); C4 arm 01 (n = 3) shows raw points & median tick only",
    x = 0.038, y = 0.732, just = c("left", "top"),
    gp = gp(fontsize = 5.8, col = MUTED)
  )

  bx0 <- 0.145; bx1 <- 0.665
  cx0 <- 0.720; cx1 <- 0.915
  by0 <- 0.422; by1 <- 0.692

  grid.text("Successful episode steps (log scale)", x = (bx0 + bx1) / 2, y = 0.706, just = c("center", "center"), gp = gp(fontsize = 6.3, fontface = "bold", col = AXIS_COL))
  grid.text("Right-censored at 720", x = (cx0 + cx1) / 2, y = 0.706, just = c("center", "center"), gp = gp(fontsize = 6.3, fontface = "bold", col = AXIS_COL))

  log_min <- log10(13.5); log_max <- log10(710)
  map_logx <- function(v) bx0 + (log10(v) - log_min) / (log_max - log_min) * (bx1 - bx0)
  map_censx <- function(pct) cx0 + (pct / 100.0) * (cx1 - cx0)

  # Subtle controller zebra bands behind rows (6 rows: C1-11, C1-01, C3-11, C3-01, C4-11, C4-01)
  row_spec <- list(
    list(ctr = "C1", arm = "11", col = COBALT, y = 0.666),
    list(ctr = "C1", arm = "01", col = AMBER,  y = 0.620),
    list(ctr = "C3", arm = "11", col = COBALT, y = 0.570),
    list(ctr = "C3", arm = "01", col = AMBER,  y = 0.524),
    list(ctr = "C4", arm = "11", col = COBALT, y = 0.474),
    list(ctr = "C4", arm = "01", col = AMBER,  y = 0.428)
  )

  # C1 and C4 get subtle light zebra band; C3 stays white (clear grouping)
  grid.rect(x = 0.015, y = 0.643, width = 0.970, height = 0.088, just = c("left", "center"), gp = gp(fill = ZEBRA, col = NA))
  grid.rect(x = 0.015, y = 0.451, width = 0.970, height = 0.088, just = c("left", "center"), gp = gp(fill = ZEBRA, col = NA))
  # Vertical white seam separating raincloud from censoring bars
  grid.rect(x = 0.692, y = 0.552, width = 0.015, height = 0.290, gp = gp(fill = "#FFFFFF", col = NA))

  # Vertical subtle gridlines for Panel b log steps
  b_ticks <- c(15, 25, 50, 100, 250, 664)
  for (vt in b_ticks) {
    xx <- map_logx(vt)
    grid.segments(xx, by0 - 0.016, xx, by1, gp = gp(col = GRID_LINE, lwd = 0.55))
  }
  for (cp in c(0, 50, 100)) {
    xx <- map_censx(cp)
    grid.segments(xx, by0 - 0.016, xx, by1, gp = gp(col = GRID_LINE, lwd = 0.55))
  }

  # Controller group labels at left
  grid.text("C1", x = 0.025, y = 0.643, just = c("left", "center"), gp = gp(fontsize = 7.0, fontface = "bold", col = INK))
  grid.text("C3", x = 0.025, y = 0.547, just = c("left", "center"), gp = gp(fontsize = 7.0, fontface = "bold", col = INK))
  grid.text("C4", x = 0.025, y = 0.451, just = c("left", "center"), gp = gp(fontsize = 7.0, fontface = "bold", col = INK))

  set.seed(20261124)
  for (idx in seq_along(row_spec)) {
    sp <- row_spec[[idx]]
    yy <- sp$y
    sub <- ep[ep$controller == sp$ctr & ep$arm == sp$arm, ]
    succ_steps <- sub$steps[sub$success == 1L]
    n_s <- length(succ_steps)
    n_c <- sum(sub$truncated == 1L)
    c_pct <- 100.0 * n_c / 1000.0

    # Row label: arm + n successful
    grid.text(
      sprintf("Arm %s (n=%d)", sp$arm, n_s),
      x = 0.138, y = yy, just = c("right", "center"),
      gp = gp(fontsize = 5.7, fontface = "bold", col = sp$col)
    )

    if (sp$ctr == "C4" && sp$arm == "01") {
      # STRICT GUARD: n = 3 only -> points + median tick, zero violin/box!
      lx_pts <- map_logx(succ_steps)
      grid.points(x = unit(lx_pts, "npc"), y = unit(rep(yy, 3), "npc"), pch = 21, size = unit(1.75, "mm"),
                  gp = gp(fill = sp$col, col = "#FFFFFF", lwd = 0.45))
      x_med <- map_logx(median(succ_steps))
      grid.segments(x_med, yy - 0.008, x_med, yy + 0.011, gp = gp(col = INK, lwd = 1.45))
      grid.text(
        "n = 3 (steps 26, 35, 37): individual points & median tick (summary box omitted)",
        x = map_logx(43), y = yy + 0.001, just = c("left", "center"),
        gp = gp(fontsize = 5.2, col = AMBER, fontface = "italic")
      )
    } else {
      # rf-0015 Panel B horizontal raincloud: upper half-violin + horizontal IQR box + jittered points below
      lvals <- log10(succ_steps)
      dens <- stats::density(lvals, bw = "nrd0", adjust = 1.15, from = min(lvals) - 0.04, to = max(lvals) + 0.04, n = 250)
      xs_v <- bx0 + (dens$x - log_min) / (log_max - log_min) * (bx1 - bx0)
      ys_h <- (dens$y / max(dens$y)) * 0.023
      y_base <- yy + 0.0015
      grid.polygon(
        x = c(xs_v, rev(xs_v)),
        y = c(y_base + ys_h, rep(y_base, length(xs_v))),
        gp = gp(fill = col_a(sp$col, 0.42, use_alpha), col = sp$col, lwd = 0.75)
      )

      # Horizontal IQR box + whiskers centered at y_base
      qs <- stats::quantile(succ_steps, probs = c(0.25, 0.50, 0.75))
      iqr_v <- qs[3] - qs[1]
      w_lo <- min(succ_steps[succ_steps >= qs[1] - 1.5 * iqr_v])
      w_hi <- max(succ_steps[succ_steps <= qs[3] + 1.5 * iqr_v])
      grid.segments(map_logx(w_lo), y_base - 0.001, map_logx(w_hi), y_base - 0.001, gp = gp(col = AXIS_COL, lwd = 0.75))
      grid.rect(
        x = map_logx(qs[1]), y = y_base - 0.001,
        width = max(map_logx(qs[3]) - map_logx(qs[1]), 0.002), height = 0.0075,
        just = c("left", "center"),
        gp = gp(fill = "#FFFFFF", col = sp$col, lwd = 0.9)
      )
      grid.segments(map_logx(qs[2]), y_base - 0.0048, map_logx(qs[2]), y_base + 0.0028, gp = gp(col = INK, lwd = 1.35))

      # Jittered rain points cleanly underneath baseline (downsample density visualization cleanly if > 300 or keep all crisp tiny alpha points)
      # Keep ALL points faithfully rendered in vector layer
      jy <- (yy - 0.0115) + stats::runif(n_s, -0.0038, 0.0038)
      jx <- map_logx(succ_steps) + stats::runif(n_s, -0.0015, 0.0015)
      grid.points(
        x = unit(jx, "npc"), y = unit(jy, "npc"),
        pch = 16, size = unit(0.65, "mm"),
        gp = gp(col = col_a(sp$col, 0.28, use_alpha))
      )
    }

    # Right censoring bar
    bar_w <- map_censx(c_pct) - cx0
    grid.rect(
      x = cx0, y = yy, width = bar_w, height = 0.018, just = c("left", "center"),
      gp = gp(fill = if (sp$arm == "01") "#9BA7B0" else "#CBD5E1", col = "#637381", lwd = 0.45)
    )
    grid.text(
      sprintf("%.1f%% (%d)", c_pct, n_c),
      x = cx1 + 0.006, y = yy, just = c("left", "center"),
      gp = gp(fontsize = 5.4, fontface = if (sp$arm == "01") "bold" else "plain", col = INK)
    )
  }

  # Panel b open L axes
  grid.segments(bx0, by0 - 0.016, bx0, by1, gp = gp(col = AXIS_COL, lwd = 0.75))
  grid.segments(bx0, by0 - 0.016, bx1, by0 - 0.016, gp = gp(col = AXIS_COL, lwd = 0.75))
  for (vt in b_ticks) {
    xx <- map_logx(vt)
    grid.segments(xx, by0 - 0.016, xx, by0 - 0.022, gp = gp(col = AXIS_COL, lwd = 0.7))
    grid.text(as.character(vt), x = xx, y = by0 - 0.031, just = c("center", "center"), gp = gp(fontsize = 5.5, col = MUTED))
  }

  grid.segments(cx0, by0 - 0.016, cx0, by1, gp = gp(col = AXIS_COL, lwd = 0.75))
  grid.segments(cx0, by0 - 0.016, cx1, by0 - 0.016, gp = gp(col = AXIS_COL, lwd = 0.75))
  for (cp in c(0, 50, 100)) {
    xx <- map_censx(cp)
    grid.segments(xx, by0 - 0.016, xx, by0 - 0.022, gp = gp(col = AXIS_COL, lwd = 0.7))
    grid.text(paste0(cp, "%"), x = xx, y = by0 - 0.031, just = c("center", "center"), gp = gp(fontsize = 5.5, col = MUTED))
  }

  # =========================================================================
  # PANEL c: Both-success paired step trajectories (rf-0173 clone)
  # =========================================================================
  grid.text("c", x = 0.015, y = 0.355, just = c("left", "top"), gp = gp(fontsize = 11.0, fontface = "bold", col = INK))
  grid.text(
    "Both-success paired step trajectories across matched paired opportunities",
    x = 0.038, y = 0.353, just = c("left", "top"),
    gp = gp(fontsize = 8.9, fontface = "bold", col = INK)
  )
  grid.text(
    "Descriptive only; conditioned on primary success in both arms (not a causal efficiency estimate).",
    x = 0.038, y = 0.332, just = c("left", "top"),
    gp = gp(fontsize = 5.8, fontface = "italic", col = MUTED)
  )

  pc_x0 <- c(0.115, 0.415, 0.715)
  pc_w  <- 0.250
  cy0 <- 0.092; cy1 <- 0.272
  cy_min <- log10(13.0); cy_max <- log10(820)
  map_cy <- function(v) cy0 + (log10(v) - cy_min) / (cy_max - cy_min) * (cy1 - cy0)
  c_yticks <- c(15, 25, 50, 100, 250, 664)

  c_panel_titles <- list(
    C1 = "C1  (n = 71 pairs; med 26 vs 31)",
    C3 = "C3  (n = 113 pairs; med 25 vs 28)",
    C4 = "C4  (n = 2 pairs; med 35 vs 36)"
  )
  c_panel_stats <- list(
    C1 = "50 faster / 20 tie / 1 slower",
    C3 = "37 faster / 73 tie / 3 slower",
    C4 = "1 faster / 1 tie / 0 slower\nindividual paired points only (n = 2; summary box omitted)"
  )

  set.seed(1124)
  for (c_idx in seq_along(controllers)) {
    ctr <- controllers[c_idx]
    px0 <- pc_x0[c_idx]
    px1 <- px0 + pc_w
    x_11 <- px0 + 0.32 * pc_w
    x_01 <- px0 + 0.68 * pc_w
    df_b <- both_list[[ctr]]

    grid.text(c_panel_titles[[ctr]], x = (px0 + px1) / 2, y = 0.305, just = c("center", "center"), gp = gp(fontsize = 6.4, fontface = "bold", col = INK))
    if (ctr != "C4") {
      grid.text(c_panel_stats[[ctr]], x = (px0 + px1) / 2, y = 0.289, just = c("center", "center"), gp = gp(fontsize = 5.4, col = MUTED))
    }

    for (yt in c_yticks) {
      yy <- map_cy(yt)
      grid.segments(px0, yy, px1, yy, gp = gp(col = GRID_LINE, lwd = 0.55))
      if (c_idx == 1) {
        grid.text(as.character(yt), x = px0 - 0.010, y = yy, just = c("right", "center"), gp = gp(fontsize = 5.6, col = MUTED))
      }
      grid.segments(px0, yy, px0 - 0.005, yy, gp = gp(col = AXIS_COL, lwd = 0.65))
    }
    if (c_idx == 1) {
      grid.text("Steps (log scale)", x = 0.032, y = (cy0 + cy1) / 2, rot = 90, just = c("center", "center"), gp = gp(fontsize = 6.7, fontface = "bold", col = AXIS_COL))
    }

    # Slight horizontal jitter shared/fixed for trajectories
    if (ctr == "C4") {
      # Strict guard: n = 2 -> only 4 points and 2 lines + short median horizontal tick (NO box/violin)
      for (r in seq_len(nrow(df_b))) {
        y11 <- map_cy(df_b$steps_11[r])
        y01 <- map_cy(df_b$steps_01[r])
        grid.segments(x_11, y11, x_01, y01, gp = gp(col = MUTED, lwd = 1.0))
      }
      grid.points(x = unit(rep(x_11, 2), "npc"), y = unit(map_cy(df_b$steps_11), "npc"), pch = 21, size = unit(2.1, "mm"), gp = gp(fill = COBALT, col = INK, lwd = 0.6))
      grid.points(x = unit(rep(x_01, 2), "npc"), y = unit(map_cy(df_b$steps_01), "npc"), pch = 21, size = unit(2.1, "mm"), gp = gp(fill = AMBER, col = INK, lwd = 0.6))
      # Subtle median horizontal tick marks
      grid.segments(x_11 - 0.018, map_cy(median(df_b$steps_11)), x_11 + 0.018, map_cy(median(df_b$steps_11)), gp = gp(col = INK, lwd = 1.3))
      grid.segments(x_01 - 0.018, map_cy(median(df_b$steps_01)), x_01 + 0.018, map_cy(median(df_b$steps_01)), gp = gp(col = INK, lwd = 1.3))
      grid.text("1 faster / 1 tie / 0 slower", x = (px0 + px1) / 2, y = 0.289, just = c("center", "center"), gp = gp(fontsize = 5.4, col = MUTED))
      grid.text("individual paired points only\n(n = 2; summary box omitted)", x = (px0 + px1) / 2, y = map_cy(220), just = c("center", "center"), gp = gp(fontsize = 5.3, col = MUTED, lineheight = 1.15))
    } else {
      dx11 <- stats::runif(nrow(df_b), -0.016, 0.016)
      dx01 <- stats::runif(nrow(df_b), -0.016, 0.016)
      for (r in seq_len(nrow(df_b))) {
        grid.segments(
          x_11 + dx11[r], map_cy(df_b$steps_11[r]),
          x_01 + dx01[r], map_cy(df_b$steps_01[r]),
          gp = gp(col = col_a(PAIR_LINE, 0.42, use_alpha), lwd = 0.6)
        )
      }
      # Clean IQR boxes (rf-0173 style)
      for (arm_idx in 1:2) {
        vals <- if (arm_idx == 1) df_b$steps_11 else df_b$steps_01
        xc <- if (arm_idx == 1) x_11 else x_01
        col_arm <- if (arm_idx == 1) COBALT else AMBER
        qs <- stats::quantile(vals, probs = c(0.25, 0.50, 0.75))
        iqr_v <- qs[3] - qs[1]
        w_lo <- min(vals[vals >= qs[1] - 1.5 * iqr_v])
        w_hi <- max(vals[vals <= qs[3] + 1.5 * iqr_v])
        grid.segments(xc, map_cy(w_lo), xc, map_cy(w_hi), gp = gp(col = MUTED, lwd = 0.8))
        grid.segments(xc - 0.014, map_cy(w_lo), xc + 0.014, map_cy(w_lo), gp = gp(col = MUTED, lwd = 0.8))
        grid.segments(xc - 0.014, map_cy(w_hi), xc + 0.014, map_cy(w_hi), gp = gp(col = MUTED, lwd = 0.8))
        grid.rect(
          x = xc, y = map_cy(qs[1]), width = 0.056, height = max(map_cy(qs[3]) - map_cy(qs[1]), 0.002),
          just = c("center", "bottom"),
          gp = gp(fill = col_a(col_arm, 0.20, use_alpha), col = AXIS_COL, lwd = 0.85)
        )
        grid.segments(xc - 0.028, map_cy(qs[2]), xc + 0.028, map_cy(qs[2]), gp = gp(col = INK, lwd = 1.45))
      }
      grid.points(x = unit(x_11 + dx11, "npc"), y = unit(map_cy(df_b$steps_11), "npc"), pch = 21, size = unit(1.15, "mm"),
                  gp = gp(fill = COBALT, col = "#FFFFFF", lwd = 0.35))
      grid.points(x = unit(x_01 + dx01, "npc"), y = unit(map_cy(df_b$steps_01), "npc"), pch = 21, size = unit(1.15, "mm"),
                  gp = gp(fill = AMBER, col = "#FFFFFF", lwd = 0.35))
    }

    # Open L axis
    grid.segments(px0, cy0, px0, cy1, gp = gp(col = AXIS_COL, lwd = 0.75))
    grid.segments(px0, cy0, px1, cy0, gp = gp(col = AXIS_COL, lwd = 0.75))
    grid.segments(x_11, cy0, x_11, cy0 - 0.005, gp = gp(col = AXIS_COL, lwd = 0.65))
    grid.segments(x_01, cy0, x_01, cy0 - 0.005, gp = gp(col = AXIS_COL, lwd = 0.65))
    grid.text("Arm 11", x = x_11, y = cy0 - 0.015, just = c("center", "center"), gp = gp(fontsize = 5.8, fontface = "bold", col = COBALT))
    grid.text("Arm 01", x = x_01, y = cy0 - 0.015, just = c("center", "center"), gp = gp(fontsize = 5.8, fontface = "bold", col = AMBER))
  }

  # Footer
  grid.segments(0.015, 0.052, 0.985, 0.052, gp = gp(col = GRID_LINE, lwd = 0.7))
  grid.text(
    paste0(
      "Panels a–c summarize the 6,000 paired runs from arms 11 and 01 (C1/C3/C4, 1,000 opportunities each); C2 and C0 have no completed roster and are excluded.\n",
      "Panel b displays successful episodes only (n = 940/71, 883/117, 833/3); Panel c connects matched paired opportunities where both arms resolved cleanly."
    ),
    x = 0.015, y = 0.041, just = c("left", "top"),
    gp = gp(fontsize = 5.3, col = MUTED, lineheight = 1.15)
  )
}

png_stage <- file.path(stage_dir, "Fig4.png")
pdf_stage <- file.path(stage_dir, "Fig4.pdf")
svg_stage <- file.path(stage_dir, "Fig4.svg")
eps_stage <- file.path(stage_dir, "Fig4.eps")

ragg::agg_png(png_stage, width = 6.85, height = 7.55, units = "in", res = 300, background = "#FFFFFF")
draw_fig4(use_alpha = TRUE); dev.off()

grDevices::cairo_pdf(pdf_stage, width = 6.85, height = 7.55, family = FONT, bg = "#FFFFFF")
draw_fig4(use_alpha = TRUE); dev.off()

grDevices::svg(svg_stage, width = 6.85, height = 7.55, family = FONT, bg = "#FFFFFF")
draw_fig4(use_alpha = TRUE); dev.off()

grDevices::cairo_ps(eps_stage, width = 6.85, height = 7.55, family = FONT, bg = "#FFFFFF", onefile = FALSE)
draw_fig4(use_alpha = FALSE); dev.off()

for (fn in c("Fig4.png", "Fig4.pdf", "Fig4.svg", "Fig4.eps")) {
  ok <- file.copy(file.path(stage_dir, fn), file.path(here, fn), overwrite = TRUE)
  stopifnot(ok)
  cat(fn, file.info(file.path(here, fn))$size, "bytes\n")
}
