#!/usr/bin/env Rscript
# Main Fig. 5: Event-step timing stratification (rf-0014), H-stratum diagnostic anatomy (rf-0015),
# and two frozen case studies showing logits & post-event action ribbons (rf-0034).

suppressPackageStartupMessages({
  library(grid)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
here <- if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg[1]), winslash = "/", mustWork = FALSE)) else getwd()
stage_dir <- Sys.getenv("V4_FIG_STAGE", unset = file.path(tempdir(), "v4_fig5"))
dir.create(stage_dir, recursive = TRUE, showWarnings = FALSE)

opp_path <- normalizePath(file.path(here, "..", "data", "derived", "opportunity_diagnostics_3k.csv"), winslash = "/", mustWork = TRUE)
cs_c3_path <- normalizePath(file.path(here, "..", "data", "derived", "case_study_c3_H_discordant.json"), winslash = "/", mustWork = TRUE)
cs_c1_path <- normalizePath(file.path(here, "..", "data", "derived", "case_study_640042_22.json"), winslash = "/", mustWork = TRUE)

opp <- read.csv(
  opp_path,
  stringsAsFactors = FALSE,
  colClasses = c(
    controller = "character", opportunity_id = "character", seed = "integer",
    opportunity_step = "integer", tertile = "character", mission = "character",
    door_order = "character", first_door_color = "character",
    stage_before = "integer", writes_before = "integer",
    norm_nav_hidden_after_fwd = "numeric", norm_task_hidden_after_fwd = "numeric",
    policy_entropy = "numeric", policy_logit_margin = "numeric",
    proposed_action_at_event = "integer", arm10_step1_action = "integer",
    arm11_step1_action = "integer", step1_action_diverged_11_vs_10 = "integer",
    L_cell = "character", H_cell = "character", S_cell = "character"
  )
)
stopifnot(nrow(opp) == 3000L)

cs_c3 <- jsonlite::fromJSON(cs_c3_path, simplifyVector = TRUE)
cs_c1 <- jsonlite::fromJSON(cs_c1_path, simplifyVector = TRUE)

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
COB_MID   <- "#6E9EC7"
COB_PALE  <- "#DCE8F2"
TEAL      <- "#167C80"
AMBER     <- "#C96A29"
ROSE      <- "#B84A5A"
SLATE     <- "#637381"
SLATE_LT  <- "#CBD5E1"

# Precompute Panel a strictly disjoint integer tertile table (9 rows)
controllers <- c("C1", "C3", "C4")
tertiles <- c("Early", "Mid", "Late")
t_rows <- list()
for (ctr in controllers) {
  ranges <- list()
  for (tt in tertiles) {
    s <- opp[opp$controller == ctr & opp$tertile == tt, ]
    L_pp <- (sum(s$L_cell == "a") - sum(s$L_cell == "b")) / nrow(s) * 100
    H_pp <- (sum(s$H_cell == "a") - sum(s$H_cell == "b")) / nrow(s) * 100
    r_item <- list(
      ctr = ctr, tt = tt, n = nrow(s),
      s_min = min(s$opportunity_step), s_max = max(s$opportunity_step),
      L_pp = L_pp, H_pp = H_pp
    )
    ranges[[tt]] <- r_item
    t_rows[[length(t_rows) + 1]] <- r_item
  }
  stopifnot(ranges$Early$s_max < ranges$Mid$s_min, ranges$Mid$s_max < ranges$Late$s_min)
  stopifnot(ranges$Early$n + ranges$Mid$n + ranges$Late$n == 1000L)
}

# Precompute Panel b H strata (10 non-empty rows: b=10-win, a=11-win, c=both-win, d=both-fail)
h_specs <- list(
  list(ctr = "C1", cell = "b", lbl = "10-only win (b)",    col = AMBER),
  list(ctr = "C1", cell = "c", lbl = "Both succeed (c)",   col = TEAL),
  list(ctr = "C1", cell = "d", lbl = "Both fail (d)",      col = SLATE),
  list(ctr = "C3", cell = "b", lbl = "10-only win (b)",    col = AMBER),
  list(ctr = "C3", cell = "c", lbl = "Both succeed (c)",   col = TEAL),
  list(ctr = "C3", cell = "d", lbl = "Both fail (d)",      col = SLATE),
  list(ctr = "C4", cell = "a", lbl = "11-only win (a)",    col = COBALT),
  list(ctr = "C4", cell = "b", lbl = "10-only win (b)",    col = AMBER),
  list(ctr = "C4", cell = "c", lbl = "Both succeed (c)",   col = TEAL),
  list(ctr = "C4", cell = "d", lbl = "Both fail (d)",      col = SLATE)
)

act_names <- c("Left", "Right", "Fwd", "Pick", "Drop", "Tog", "Done")
# Colors for 0..6 discrete actions
act_cols <- c(
  "0" = "#7FB3D5",  # Left
  "1" = "#2C5F8A",  # Right
  "2" = "#167C80",  # Forward
  "3" = "#D4AC0D",  # Pickup
  "4" = "#A6ACAF",  # Drop
  "5" = "#C96A29",  # Toggle (amber fault/action spotlight)
  "6" = "#9BA7B0"   # Done
)
act_short <- c("0" = "L", "1" = "R", "2" = "F", "3" = "P", "4" = "D", "5" = "T", "6" = "X")

draw_fig5 <- function(use_alpha = TRUE) {
  grid.newpage()
  grid.rect(gp = gp(fill = "#FFFFFF", col = NA))

  # =========================================================================
  # PANEL a: Event-step timing stratification (rf-0014 ridgeline + sidebars)
  # =========================================================================
  grid.text("a", x = 0.015, y = 0.988, just = c("left", "top"), gp = gp(fontsize = 11.0, fontface = "bold", col = INK))
  grid.text(
    "Intervention timing distributions and post-hoc tertile stratification across 3,000 paired opportunities",
    x = 0.038, y = 0.986, just = c("left", "top"),
    gp = gp(fontsize = 8.9, fontface = "bold", col = INK)
  )
  grid.text(
    "Left: log-step densities per controller shaded by within-controller tertile (Early/Mid/Late); Right: L (11 − 01) and H (11 − 10) effect stability",
    x = 0.038, y = 0.966, just = c("left", "top"),
    gp = gp(fontsize = 5.75, col = MUTED)
  )

  # Left ridgeline track: 3 controller heights matched to 3 rows each on right (clean gap for exact n labels)
  ax_r0 <- 0.112; ax_r1 <- 0.425
  ax_L0 <- 0.562; ax_L1 <- 0.725
  ax_H0 <- 0.785; ax_H1 <- 0.935

  y_rows_a <- seq(0.910, 0.725, length.out = 9)
  rh_a <- 0.019

  # Headers above Panel a columns
  grid.text("Event step distribution (log scale)", x = (ax_r0 + ax_r1) / 2, y = 0.935, just = c("center", "center"), gp = gp(fontsize = 6.1, fontface = "bold", col = AXIS_COL))
  grid.text("Tertile (step, n)", x = ax_L0 - 0.008, y = 0.935, just = c("right", "center"), gp = gp(fontsize = 5.7, fontface = "bold", col = MUTED))
  grid.text("L: 11 − 01 (pp)", x = (ax_L0 + ax_L1) / 2, y = 0.935, just = c("center", "center"), gp = gp(fontsize = 6.1, fontface = "bold", col = COBALT))
  grid.text("H: 11 − 10 (pp)", x = (ax_H0 + ax_H1) / 2, y = 0.935, just = c("center", "center"), gp = gp(fontsize = 6.1, fontface = "bold", col = AMBER))

  # Group background shading strips cleanly (rf-0014 left group card)
  grp_cols <- c(C1 = "#EFF4F8", C3 = "#F6F8F9", C4 = "#EEF5F4")
  for (g_idx in 1:3) {
    ctr <- controllers[g_idx]
    idx_rows <- ((g_idx - 1) * 3 + 1):(g_idx * 3)
    y_top <- max(y_rows_a[idx_rows]) + rh_a * 0.55
    y_bot <- min(y_rows_a[idx_rows]) - rh_a * 0.55
    grid.rect(x = 0.015, y = (y_top + y_bot) / 2, width = 0.088, height = y_top - y_bot, just = c("left", "center"), gp = gp(fill = grp_cols[[ctr]], col = NA))
    grid.text(ctr, x = 0.032, y = (y_top + y_bot) / 2, just = c("left", "center"), gp = gp(fontsize = 7.4, fontface = "bold", col = INK))
    grid.text("n=1,000", x = 0.062, y = (y_top + y_bot) / 2, just = c("left", "center"), gp = gp(fontsize = 5.3, col = MUTED))
  }

  # Ridgelines mapped onto log10(step) in [log10(2.8), log10(400)]
  rs_min <- log10(2.8); rs_max <- log10(420)
  map_rx <- function(v) ax_r0 + (log10(v) - rs_min) / (rs_max - rs_min) * (ax_r1 - ax_r0)
  r_ticks <- c(3, 5, 10, 20, 40, 100, 360)
  y_r_axis <- min(y_rows_a) - rh_a * 0.72
  for (vt in r_ticks) {
    xx <- map_rx(vt)
    grid.segments(xx, y_r_axis, xx, max(y_rows_a) + rh_a * 0.65, gp = gp(col = GRID_LINE, lwd = 0.45))
    grid.segments(xx, y_r_axis, xx, y_r_axis - 0.004, gp = gp(col = AXIS_COL, lwd = 0.65))
    grid.text(as.character(vt), x = xx, y = y_r_axis - 0.012, just = c("center", "center"), gp = gp(fontsize = 5.3, col = MUTED))
  }
  grid.segments(ax_r0, y_r_axis, ax_r1, y_r_axis, gp = gp(col = AXIS_COL, lwd = 0.7))

  tertile_fills <- c(Early = COB_PALE, Mid = COB_MID, Late = COBALT)
  for (g_idx in 1:3) {
    ctr <- controllers[g_idx]
    s <- opp[opp$controller == ctr, ]
    idx_rows <- ((g_idx - 1) * 3 + 1):(g_idx * 3)
    y_base <- min(y_rows_a[idx_rows]) - rh_a * 0.30
    y_span <- (max(y_rows_a[idx_rows]) - min(y_rows_a[idx_rows])) + rh_a * 0.75

    lx <- log10(s$opportunity_step)
    dens <- stats::density(lx, bw = 0.11, from = log10(min(s$opportunity_step)) - 0.03, to = log10(max(s$opportunity_step)) + 0.03, n = 300)
    xs_d <- ax_r0 + (dens$x - rs_min) / (rs_max - rs_min) * (ax_r1 - ax_r0)
    ys_d <- y_base + (dens$y / max(dens$y)) * (y_span * 0.90)

    # Cutpoints for tertiles in log10
    q_cuts <- c(
      max(s$opportunity_step[s$tertile == "Early"]),
      max(s$opportunity_step[s$tertile == "Mid"])
    )
    c1_log <- log10(q_cuts[1] + 0.5)
    c2_log <- log10(q_cuts[2] + 0.5)
    bins <- ifelse(dens$x <= c1_log, "Early", ifelse(dens$x <= c2_log, "Mid", "Late"))

    for (bname in tertiles) {
      sel <- which(bins == bname)
      if (length(sel) >= 2) {
        # Extend one point to neighbor boundary to avoid sub-pixel gaps
        i0 <- max(1, min(sel) - 1); i1 <- min(length(xs_d), max(sel) + 1)
        idx_s <- i0:i1
        grid.polygon(
          x = c(xs_d[idx_s], rev(xs_d[idx_s])),
          y = c(ys_d[idx_s], rep(y_base, length(idx_s))),
          gp = gp(fill = col_a(tertile_fills[[bname]], 0.88, use_alpha), col = NA)
        )
      }
    }
    grid.lines(x = xs_d, y = ys_d, gp = gp(col = AXIS_COL, lwd = 0.85))
    grid.segments(map_rx(min(s$opportunity_step)), y_base, map_rx(max(s$opportunity_step)), y_base, gp = gp(col = "#9BA7B0", lwd = 0.6))
  }

  # Ridgeline tertile legend neatly below x-axis
  lx_t <- c(0.145, 0.255, 0.365)
  for (ti in 1:3) {
    grid.rect(x = lx_t[ti], y = y_r_axis - 0.025, width = 0.012, height = 0.008, just = c("left", "center"), gp = gp(fill = tertile_fills[[ti]], col = INK, lwd = 0.35))
    grid.text(tertiles[ti], x = lx_t[ti] + 0.016, y = y_r_axis - 0.025, just = c("left", "center"), gp = gp(fontsize = 5.3, col = MUTED))
  }

  # Right bars: 9 rows (rf-0014 TMB/sidebar style)
  map_Lx <- function(v) ax_L0 + (v / 105.0) * (ax_L1 - ax_L0)
  map_Hx <- function(v) ax_H0 + ((v - (-8.0)) / (6.0 - (-8.0))) * (ax_H1 - ax_H0)

  for (vt in c(0, 50, 100)) {
    xx <- map_Lx(vt)
    grid.segments(xx, y_r_axis, xx, max(y_rows_a) + rh_a * 0.60, gp = gp(col = GRID_LINE, lwd = 0.5))
    grid.segments(xx, y_r_axis, xx, y_r_axis - 0.004, gp = gp(col = AXIS_COL, lwd = 0.65))
    grid.text(paste0("+", vt), x = xx, y = y_r_axis - 0.012, just = c("center", "center"), gp = gp(fontsize = 5.3, col = MUTED))
  }
  for (vt in c(-5, 0, 5)) {
    xx <- map_Hx(vt)
    grid.segments(xx, y_r_axis, xx, max(y_rows_a) + rh_a * 0.60, gp = gp(col = if (vt == 0) "#9BA7B0" else GRID_LINE, lwd = if (vt == 0) 0.7 else 0.5))
    grid.segments(xx, y_r_axis, xx, y_r_axis - 0.004, gp = gp(col = AXIS_COL, lwd = 0.65))
    grid.text(if (vt > 0) paste0("+", vt) else as.character(vt), x = xx, y = y_r_axis - 0.012, just = c("center", "center"), gp = gp(fontsize = 5.3, col = MUTED))
  }
  grid.segments(ax_L0, y_r_axis, ax_L1, y_r_axis, gp = gp(col = AXIS_COL, lwd = 0.7))
  grid.segments(ax_H0, y_r_axis, ax_H1, y_r_axis, gp = gp(col = AXIS_COL, lwd = 0.7))

  for (r_idx in seq_along(t_rows)) {
    rw <- t_rows[[r_idx]]
    yy <- y_rows_a[r_idx]
    grid.text(sprintf("%s (%d–%d, n=%d)", rw$tt, rw$s_min, rw$s_max, rw$n), x = ax_L0 - 0.008, y = yy, just = c("right", "center"), gp = gp(fontsize = 5.0, col = INK))

    # L bar
    wL <- map_Lx(rw$L_pp) - ax_L0
    grid.rect(x = ax_L0, y = yy, width = wL, height = rh_a * 0.62, just = c("left", "center"), gp = gp(fill = tertile_fills[[rw$tt]], col = NA))
    grid.text(sprintf("+%.1f", rw$L_pp), x = map_Lx(rw$L_pp) + 0.004, y = yy, just = c("left", "center"), gp = gp(fontsize = 5.15, fontface = "bold", col = COBALT))

    # H diverging bar from 0
    x0_H <- map_Hx(0)
    x1_H <- map_Hx(rw$H_pp)
    hcol <- if (rw$H_pp < 0) AMBER else if (rw$H_pp > 0) TEAL else SLATE
    grid.rect(x = min(x0_H, x1_H), y = yy, width = max(abs(x1_H - x0_H), 0.002), height = rh_a * 0.62, just = c("left", "center"), gp = gp(fill = col_a(hcol, 0.85, use_alpha), col = NA))
    h_txt <- if (abs(rw$H_pp) < 1e-9) "0.0" else sprintf("%+.1f", rw$H_pp)
    grid.text(
      h_txt,
      x = if (rw$H_pp < 0) x1_H - 0.004 else x1_H + 0.004,
      y = yy,
      just = if (rw$H_pp < 0) c("right", "center") else c("left", "center"),
      gp = gp(fontsize = 5.15, fontface = "bold", col = hcol)
    )
  }

  # =========================================================================
  # PANEL b: Internal-state norms & policy entropy on H strata (rf-0015 style)
  # =========================================================================
  grid.text("b", x = 0.015, y = 0.675, just = c("left", "top"), gp = gp(fontsize = 11.0, fontface = "bold", col = INK))
  grid.text(
    "Event-step recurrent norms, policy entropy and step-1 action divergence across H (11 vs 10) strata",
    x = 0.038, y = 0.673, just = c("left", "top"),
    gp = gp(fontsize = 8.9, fontface = "bold", col = INK)
  )
  grid.text(
    "Descriptive diagnostic anatomy only (not a causal claim); C3 10-only wins (b = 48) show 100% post-event step-1 divergence and elevated entropy",
    x = 0.038, y = 0.653, just = c("left", "top"),
    gp = gp(fontsize = 5.7, col = MUTED)
  )

  # 3 columns: ||T*||2, Entropy H(pi), Step-1 action divergence (%)
  bx1_0 <- 0.250; bx1_1 <- 0.445  # ||T*||2: [4.2, 6.8]
  bx2_0 <- 0.485; bx2_1 <- 0.680  # Entropy: [0, 1.8]
  bx3_0 <- 0.720; bx3_1 <- 0.890  # Step-1 divergence: [0, 100%]

  grid.text("Task-hidden ||T*||2", x = (bx1_0 + bx1_1) / 2, y = 0.628, just = c("center", "center"), gp = gp(fontsize = 6.0, fontface = "bold", col = AXIS_COL))
  grid.text("Policy entropy (nats)", x = (bx2_0 + bx2_1) / 2, y = 0.628, just = c("center", "center"), gp = gp(fontsize = 6.0, fontface = "bold", col = AXIS_COL))
  grid.text("Step-1 action div. (%)", x = (bx3_0 + bx3_1) / 2, y = 0.628, just = c("center", "center"), gp = gp(fontsize = 6.0, fontface = "bold", col = AXIS_COL))

  y_rows_b <- seq(0.600, 0.365, length.out = 10)
  rh_b <- 0.021
  yb_axis <- min(y_rows_b) - rh_b * 0.65

  map_t2 <- function(v) bx1_0 + (v - 4.2) / (6.8 - 4.2) * (bx1_1 - bx1_0)
  map_en <- function(v) bx2_0 + (v / 1.75) * (bx2_1 - bx2_0)
  map_dv <- function(v) bx3_0 + (v / 100.0) * (bx3_1 - bx3_0)

  # Controller group banners on left for Panel b
  b_ctr_idx <- list(C1 = 1:3, C3 = 4:6, C4 = 7:10)
  for (ctr in controllers) {
    ii <- b_ctr_idx[[ctr]]
    yt <- max(y_rows_b[ii]) + rh_b * 0.48
    yb <- min(y_rows_b[ii]) - rh_b * 0.48
    grid.rect(x = 0.015, y = (yt + yb) / 2, width = 0.970, height = yt - yb, just = c("left", "center"), gp = gp(fill = if (ctr == "C3") ZEBRA else "#FFFFFF", col = NA))
    grid.rect(x = 0.015, y = (yt + yb) / 2, width = 0.042, height = yt - yb, just = c("left", "center"), gp = gp(fill = grp_cols[[ctr]], col = NA))
    grid.text(ctr, x = 0.036, y = (yt + yb) / 2, just = c("center", "center"), gp = gp(fontsize = 6.9, fontface = "bold", col = INK))
  }
  # Crisp white column dividers
  for (sx in c(0.465, 0.700)) {
    grid.rect(x = sx, y = 0.482, width = 0.008, height = 0.270, gp = gp(fill = "#FFFFFF", col = NA))
  }

  # Vertical gridlines & axes
  for (vt in c(4.5, 5.5, 6.5)) {
    xx <- map_t2(vt)
    grid.segments(xx, yb_axis, xx, max(y_rows_b) + rh_b * 0.5, gp = gp(col = GRID_LINE, lwd = 0.45))
    grid.segments(xx, yb_axis, xx, yb_axis - 0.004, gp = gp(col = AXIS_COL, lwd = 0.65))
    grid.text(sprintf("%.1f", vt), x = xx, y = yb_axis - 0.012, just = c("center", "center"), gp = gp(fontsize = 5.2, col = MUTED))
  }
  for (vt in c(0, 0.5, 1.0, 1.5)) {
    xx <- map_en(vt)
    grid.segments(xx, yb_axis, xx, max(y_rows_b) + rh_b * 0.5, gp = gp(col = GRID_LINE, lwd = 0.45))
    grid.segments(xx, yb_axis, xx, yb_axis - 0.004, gp = gp(col = AXIS_COL, lwd = 0.65))
    grid.text(sprintf("%.1f", vt), x = xx, y = yb_axis - 0.012, just = c("center", "center"), gp = gp(fontsize = 5.2, col = MUTED))
  }
  for (vt in c(0, 50, 100)) {
    xx <- map_dv(vt)
    grid.segments(xx, yb_axis, xx, max(y_rows_b) + rh_b * 0.5, gp = gp(col = GRID_LINE, lwd = 0.45))
    grid.segments(xx, yb_axis, xx, yb_axis - 0.004, gp = gp(col = AXIS_COL, lwd = 0.65))
    grid.text(paste0(vt, "%"), x = xx, y = yb_axis - 0.012, just = c("center", "center"), gp = gp(fontsize = 5.2, col = MUTED))
  }
  grid.segments(bx1_0, yb_axis, bx1_1, yb_axis, gp = gp(col = AXIS_COL, lwd = 0.7))
  grid.segments(bx2_0, yb_axis, bx2_1, yb_axis, gp = gp(col = AXIS_COL, lwd = 0.7))
  grid.segments(bx3_0, yb_axis, bx3_1, yb_axis, gp = gp(col = AXIS_COL, lwd = 0.7))

  set.seed(2026)
  for (idx in seq_along(h_specs)) {
    sp <- h_specs[[idx]]
    yy <- y_rows_b[idx]
    sub <- opp[opp$controller == sp$ctr & opp$H_cell == sp$cell, ]
    n_s <- nrow(sub)
    is_hi <- (sp$ctr == "C3" && sp$cell == "b")

    grid.text(
      sprintf("%s  (n=%d)", sp$lbl, n_s),
      x = 0.247, y = yy, just = c("right", "center"),
      gp = gp(fontsize = 5.3, fontface = if (is_hi) "bold" else "plain", col = if (is_hi) AMBER else INK)
    )

    # Metric 1: ||T*||2 horizontal IQR box + median + subsample jittered points
    vals_t <- sub$norm_task_hidden_after_fwd
    qt <- stats::quantile(vals_t, c(0.25, 0.50, 0.75))
    w_lo <- max(4.2, min(vals_t[vals_t >= qt[1] - 1.5 * (qt[3] - qt[1])]))
    w_hi <- min(6.8, max(vals_t[vals_t <= qt[3] + 1.5 * (qt[3] - qt[1])]))
    grid.segments(map_t2(w_lo), yy, map_t2(w_hi), yy, gp = gp(col = AXIS_COL, lwd = 0.7))
    grid.rect(x = map_t2(qt[1]), y = yy, width = max(map_t2(qt[3]) - map_t2(qt[1]), 0.002), height = 0.011, just = c("left", "center"), gp = gp(fill = col_a(sp$col, 0.30, use_alpha), col = sp$col, lwd = 0.85))
    grid.segments(map_t2(qt[2]), yy - 0.0055, map_t2(qt[2]), yy + 0.0055, gp = gp(col = INK, lwd = 1.3))
    pts_t <- if (n_s > 60) sample(vals_t, 50) else vals_t
    pts_t <- pmin(pmax(pts_t, 4.25), 6.75)
    grid.points(x = unit(map_t2(pts_t), "npc"), y = unit(yy + stats::runif(length(pts_t), -0.003, 0.003), "npc"), pch = 16, size = unit(0.6, "mm"), gp = gp(col = col_a(sp$col, 0.45, use_alpha)))

    # Metric 2: Policy entropy horizontal IQR box + median + jittered points
    vals_e <- sub$policy_entropy
    qe <- stats::quantile(vals_e, c(0.25, 0.50, 0.75))
    we_lo <- min(vals_e[vals_e >= qe[1] - 1.5 * (qe[3] - qe[1])])
    we_hi <- min(1.72, max(vals_e[vals_e <= qe[3] + 1.5 * (qe[3] - qe[1])]))
    grid.segments(map_en(we_lo), yy, map_en(we_hi), yy, gp = gp(col = AXIS_COL, lwd = 0.7))
    grid.rect(x = map_en(qe[1]), y = yy, width = max(map_en(qe[3]) - map_en(qe[1]), 0.002), height = 0.011, just = c("left", "center"), gp = gp(fill = col_a(sp$col, 0.30, use_alpha), col = sp$col, lwd = 0.85))
    grid.segments(map_en(qe[2]), yy - 0.0055, map_en(qe[2]), yy + 0.0055, gp = gp(col = INK, lwd = 1.3))
    pts_e <- if (n_s > 60) sample(vals_e, 50) else vals_e
    pts_e <- pmin(pts_e, 1.72)
    grid.points(x = unit(map_en(pts_e), "npc"), y = unit(yy + stats::runif(length(pts_e), -0.003, 0.003), "npc"), pch = 16, size = unit(0.6, "mm"), gp = gp(col = col_a(sp$col, 0.45, use_alpha)))

    # Metric 3: Step-1 divergence bar
    div_pct <- 100.0 * mean(sub$step1_action_diverged_11_vs_10)
    div_n   <- sum(sub$step1_action_diverged_11_vs_10)
    bw <- max(map_dv(div_pct) - bx3_0, 0.002)
    grid.rect(x = bx3_0, y = yy, width = bw, height = 0.012, just = c("left", "center"), gp = gp(fill = col_a(sp$col, 0.85, use_alpha), col = NA))
    grid.text(
      sprintf("%.1f%% (%d/%d)", div_pct, div_n, n_s),
      x = map_dv(div_pct) + 0.005, y = yy, just = c("left", "center"),
      gp = gp(fontsize = 5.05, fontface = if (is_hi || div_pct > 90) "bold" else "plain", col = if (is_hi) AMBER else INK)
    )
  }

  # =========================================================================
  # PANEL c: Side-by-side frozen opportunity anatomy (rf-0034 + action ribbons)
  # =========================================================================
  grid.text("c", x = 0.015, y = 0.320, just = c("left", "top"), gp = gp(fontsize = 11.0, fontface = "bold", col = INK))
  grid.text(
    "Event-step policy logits and post-event executed action sequences on two frozen opportunities",
    x = 0.038, y = 0.318, just = c("left", "top"),
    gp = gp(fontsize = 8.9, fontface = "bold", col = INK)
  )
  grid.text(
    "Top: pre-force action logits at event step; Bottom: discrete action ribbons across arms from event (+0) to +15 post-event steps",
    x = 0.038, y = 0.298, just = c("left", "top"),
    gp = gp(fontsize = 5.7, col = MUTED)
  )

  # Discrete action color legend bar
  aleg_x <- seq(0.115, 0.805, length.out = 7)
  aleg_y <- 0.275
  grid.text("Action key:", x = 0.038, y = aleg_y, just = c("left", "center"), gp = gp(fontsize = 5.4, fontface = "bold", col = AXIS_COL))
  for (ai in 0:6) {
    ax <- aleg_x[ai + 1]
    ak <- as.character(ai)
    grid.rect(x = ax, y = aleg_y, width = 0.014, height = 0.010, just = c("left", "center"), gp = gp(fill = act_cols[[ak]], col = AXIS_COL, lwd = 0.35))
    grid.text(sprintf("%s (%d: %s)", act_short[[ak]], ai, act_names[ai + 1]), x = ax + 0.018, y = aleg_y, just = c("left", "center"), gp = gp(fontsize = 5.2, col = INK))
  }

  draw_case <- function(cs, x0, x1, title_str, subtitle_col) {
    grid.text(title_str, x = (x0 + x1) / 2, y = 0.251, just = c("center", "center"), gp = gp(fontsize = 6.2, fontface = "bold", col = subtitle_col))

    # Top sub-zone: 7-action event logits bar chart (rf-0034 style)
    ly0 <- 0.184; ly1 <- 0.236
    lg <- as.numeric(cs$event_logits)
    l_min <- -6.5; l_max <- max(max(lg) + 1.2, 5.0)
    map_ly <- function(v) ly0 + (v - l_min) / (l_max - l_min) * (ly1 - ly0)
    y_zero <- map_ly(0)

    lx_bars <- seq(x0 + 0.055, x1 - 0.030, length.out = 7)
    bw_l <- 0.036

    for (lt in c(-5, 0, 5)) {
      if (lt >= l_min && lt <= l_max) {
        yy <- map_ly(lt)
        grid.segments(x0 + 0.032, yy, x1 - 0.010, yy, gp = gp(col = if (lt == 0) AXIS_COL else GRID_LINE, lwd = if (lt == 0) 0.7 else 0.45))
        grid.text(as.character(lt), x = x0 + 0.027, y = yy, just = c("right", "center"), gp = gp(fontsize = 5.0, col = MUTED))
      }
    }
    grid.segments(x0 + 0.032, ly0, x0 + 0.032, ly1, gp = gp(col = AXIS_COL, lwd = 0.65))
    grid.text("Logits", x = x0 + 0.005, y = (ly0 + ly1) / 2, rot = 90, just = c("center", "center"), gp = gp(fontsize = 5.2, col = MUTED))

    for (ai in 1:7) {
      val <- lg[ai]
      yy_val <- map_ly(val)
      bar_b <- min(y_zero, yy_val)
      bar_h <- max(abs(yy_val - y_zero), 0.001)
      bcol <- if (ai == which.max(lg)) COBALT else if (ai == 6) AMBER else SLATE_LT
      grid.rect(x = lx_bars[ai], y = bar_b, width = bw_l, height = bar_h, just = c("center", "bottom"), gp = gp(fill = bcol, col = AXIS_COL, lwd = 0.4))
      if (ai == which.max(lg)) {
        grid.text(sprintf("%+.2f", val), x = lx_bars[ai], y = yy_val + 0.005, just = c("center", "bottom"), gp = gp(fontsize = 5.0, fontface = "bold", col = COBALT))
      }
      grid.text(act_names[ai], x = lx_bars[ai], y = ly0 - 0.008, just = c("center", "center"), gp = gp(fontsize = 5.0, col = INK))
    }

    # Bottom sub-zone: 7 arms x 16-step post-event action ribbons (0..+15)
    arms_k <- c("00", "01", "10", "11", "R", "N", "Nz")
    ry_list <- seq(0.157, 0.068, length.out = 7)
    tile_x0 <- x0 + 0.034
    tile_x1 <- x1 - 0.088
    n_steps_show <- 16L
    tw <- (tile_x1 - tile_x0) / n_steps_show

    for (ri in seq_along(arms_k)) {
      ak <- arms_k[ri]
      arm_obj <- cs$arms[[ak]]
      seq_act <- arm_obj$event_and_post_actions
      yy <- ry_list[ri]
      grid.text(ak, x = tile_x0 - 0.006, y = yy, just = c("right", "center"), gp = gp(fontsize = 5.2, fontface = if (ak %in% c("10", "11", "R")) "bold" else "plain", col = INK))

      for (si in seq_len(n_steps_show)) {
        tx <- tile_x0 + (si - 1) * tw
        if (si <= length(seq_act)) {
          acode <- as.character(seq_act[si])
          grid.rect(x = tx, y = yy, width = tw * 0.90, height = 0.011, just = c("left", "center"), gp = gp(fill = act_cols[[acode]], col = "#FFFFFF", lwd = 0.3))
          grid.text(act_short[[acode]], x = tx + tw * 0.45, y = yy, just = c("center", "center"), gp = gp(fontsize = 5.0, fontface = "bold", col = if (acode %in% c("1", "2", "5")) "#FFFFFF" else INK))
        }
      }
      # Outcome badge at right
      out_lbl <- if (isTRUE(arm_obj$success)) sprintf("%d win", arm_obj$steps) else "720* cens."
      out_col <- if (isTRUE(arm_obj$success)) TEAL else AMBER
      grid.text(out_lbl, x = tile_x1 + 0.005, y = yy, just = c("left", "center"), gp = gp(fontsize = 5.05, fontface = if (ak %in% c("10", "11")) "bold" else "plain", col = out_col))
    }
    # Step index footer under tiles
    grid.text("+0", x = tile_x0 + tw * 0.45, y = 0.056, just = c("center", "center"), gp = gp(fontsize = 5.0, col = MUTED))
    grid.text("+5", x = tile_x0 + 5.45 * tw, y = 0.056, just = c("center", "center"), gp = gp(fontsize = 5.0, col = MUTED))
    grid.text("+10", x = tile_x0 + 10.45 * tw, y = 0.056, just = c("center", "center"), gp = gp(fontsize = 5.0, col = MUTED))
    grid.text("+15 post-event", x = tile_x0 + 15.0 * tw, y = 0.056, just = c("center", "center"), gp = gp(fontsize = 5.0, col = MUTED))
  }

  draw_case(cs_c3, 0.018, 0.482, "C3, Seed 682130, step 5 (H discordant: 10 wins / 11 Toggle-loops)", AMBER)
  grid.segments(0.498, 0.055, 0.498, 0.258, gp = gp(col = GRID_LINE, lwd = 0.8))
  draw_case(cs_c1, 0.512, 0.982, "C1, Seed 640042, step 22 (L contrast: 11 wins / 01 Toggle-loops)", COBALT)

  # Footer
  grid.segments(0.015, 0.042, 0.985, 0.042, gp = gp(col = GRID_LINE, lwd = 0.7))
  grid.text(
    paste0(
      "Panels a–b summarize all 3,000 frozen opportunities (C1/C3/C4, 1,000 each) as post-hoc descriptive diagnostics without claiming causal mechanisms.\n",
      "Panel c shows exact pre-force policy logits and post-event executed actions (+0 forced Toggle in 00–11/R; autonomous steps in N/Nz) on two single runs."
    ),
    x = 0.015, y = 0.032, just = c("left", "top"),
    gp = gp(fontsize = 5.25, col = MUTED, lineheight = 1.15)
  )
}

png_stage <- file.path(stage_dir, "Fig5.png")
pdf_stage <- file.path(stage_dir, "Fig5.pdf")
svg_stage <- file.path(stage_dir, "Fig5.svg")
eps_stage <- file.path(stage_dir, "Fig5.eps")

ragg::agg_png(png_stage, width = 6.85, height = 7.95, units = "in", res = 300, background = "#FFFFFF")
draw_fig5(use_alpha = TRUE); dev.off()

grDevices::cairo_pdf(pdf_stage, width = 6.85, height = 7.95, family = FONT, bg = "#FFFFFF")
draw_fig5(use_alpha = TRUE); dev.off()

grDevices::svg(svg_stage, width = 6.85, height = 7.95, family = FONT, bg = "#FFFFFF")
draw_fig5(use_alpha = TRUE); dev.off()

grDevices::cairo_ps(eps_stage, width = 6.85, height = 7.95, family = FONT, bg = "#FFFFFF", onefile = FALSE)
draw_fig5(use_alpha = FALSE); dev.off()

for (fn in c("Fig5.png", "Fig5.pdf", "Fig5.svg", "Fig5.eps")) {
  ok <- file.copy(file.path(stage_dir, fn), file.path(here, fn), overwrite = TRUE)
  stopifnot(ok)
  cat(fn, file.info(file.path(here, fn))$size, "bytes\n")
}
