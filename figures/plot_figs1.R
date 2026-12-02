#!/usr/bin/env Rscript
# Online Resource Fig. S1 (journal-clean quantitative supplement):
# Panel a: Combinatorial 6 x 20 permutation atlas (360 cells) + 1-to-1 row-aligned
#          arm 01 -> arm 11 migration vectors with arm 10 ticks + 120-permutation
#          scatter/box capsules.
# Panel b: First-subgoal colour stability of H (11 - 10) and S (Nz - N) across all
#          six initial door colours, plus complementary event-step navigation-hidden
#          norm ||N*||_2 and pre-action policy logit margin by H paired outcome.
# No calendar dates, no retrieval/API logs, no internal ticket codes.

suppressPackageStartupMessages({
  library(grid)
})

args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
here <- if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg[1]), winslash = "/", mustWork = FALSE)) else getwd()
stage_dir <- Sys.getenv("V4_FIG_STAGE", unset = file.path(tempdir(), "v4_figs1"))
dir.create(stage_dir, recursive = TRUE, showWarnings = FALSE)

m_path <- normalizePath(file.path(here, "..", "data", "derived", "mission_120_summary.csv"), winslash = "/", mustWork = TRUE)
o_path <- normalizePath(file.path(here, "..", "data", "derived", "opportunity_diagnostics_3k.csv"), winslash = "/", mustWork = TRUE)

m <- read.csv(m_path, stringsAsFactors = FALSE)
fc <- m[m$scope == "per_controller_first_color", ]
pp <- m[m$scope == "per_controller_permutation", ]
stopifnot(nrow(fc) == 18L, nrow(pp) == 360L)

opp <- read.csv(
  o_path,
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
SUBTLE    <- "#64748B"
AXIS_COL  <- "#27313A"
GRID_LINE <- "#E5E8EB"
ROW_TINT  <- "#F7F9FB"
COBALT    <- "#2C5F8A"
TEAL      <- "#167C80"
AMBER     <- "#C96A29"
SLATE     <- "#637381"
SLATE_LT  <- "#CBD5E1"

door_hex <- c(blue = "#2563EB", green = "#10B981", grey = "#64748B",
              purple = "#7E57C2", red = "#DC2626", yellow = "#EAB308")
colors_ord <- c("blue", "green", "grey", "purple", "red", "yellow")
ctrs <- c("C1", "C3", "C4")

ramp_pal <- grDevices::colorRampPalette(c("#F2EFE9", "#C5E2DF", "#53A7A8", "#2B7791", "#164373"))
RAMP_N <- 101L
RAMP_HEX <- ramp_pal(RAMP_N)
val_to_ramp <- function(pct) {
  idx <- pmax(1L, pmin(RAMP_N, as.integer(round(pct)) + 1L))
  RAMP_HEX[idx]
}

splits <- strsplit(pp$group_key, ">", fixed = TRUE)
pp$d1 <- vapply(splits, `[`, character(1), 1L)
pp$d2 <- vapply(splits, `[`, character(1), 2L)
pp$d3 <- vapply(splits, `[`, character(1), 3L)
pp$L  <- 100.0 * (pp$arm11_succ - pp$arm01_succ) / pp$n_opp
pp$col_idx <- vapply(seq_len(nrow(pp)), function(i) {
  rem2 <- colors_ord[colors_ord != pp$d1[i]]
  r2 <- match(pp$d2[i], rem2) - 1L
  rem3 <- rem2[rem2 != pp$d2[i]]
  r3 <- match(pp$d3[i], rem3) - 1L
  r2 * 4L + r3 + 1L
}, integer(1))

fc$H <- 100.0 * (fc$arm11_succ - fc$arm10_succ) / fc$n_opp
fc$S <- 100.0 * (fc$armNz_succ - fc$armN_succ) / fc$n_opp

h_specs <- list(
  list(ctr = "C1", cell = "b", lbl = "10-only win (b)",  col = AMBER),
  list(ctr = "C1", cell = "c", lbl = "Both succeed (c)", col = TEAL),
  list(ctr = "C1", cell = "d", lbl = "Both fail (d)",    col = SLATE),
  list(ctr = "C3", cell = "b", lbl = "10-only win (b)",  col = AMBER),
  list(ctr = "C3", cell = "c", lbl = "Both succeed (c)", col = TEAL),
  list(ctr = "C3", cell = "d", lbl = "Both fail (d)",    col = SLATE),
  list(ctr = "C4", cell = "a", lbl = "11-only win (a)",  col = COBALT),
  list(ctr = "C4", cell = "b", lbl = "10-only win (b)",  col = AMBER),
  list(ctr = "C4", cell = "c", lbl = "Both succeed (c)", col = TEAL),
  list(ctr = "C4", cell = "d", lbl = "Both fail (d)",    col = SLATE)
)

draw_box_scatter <- function(vals, y, x0, x1, vmin, vmax, col, use_alpha, jitter_seed = NULL) {
  stopifnot(length(vals) >= 1L)
  map <- function(v) x0 + (v - vmin) / (vmax - vmin) * (x1 - x0)
  q <- as.numeric(stats::quantile(vals, c(0.25, 0.50, 0.75), names = FALSE))
  iqr <- q[3] - q[1]
  lo_cand <- vals[vals >= q[1] - 1.5 * iqr]
  hi_cand <- vals[vals <= q[3] + 1.5 * iqr]
  lo <- min(lo_cand)
  hi <- max(hi_cand)
  stopifnot(all(vals >= vmin), all(vals <= vmax))
  grid.segments(map(lo), y, map(hi), y, gp = gp(col = AXIS_COL, lwd = 0.65))
  grid.segments(map(lo), y - 0.0042, map(lo), y + 0.0042, gp = gp(col = AXIS_COL, lwd = 0.55))
  grid.segments(map(hi), y - 0.0042, map(hi), y + 0.0042, gp = gp(col = AXIS_COL, lwd = 0.55))
  grid.rect(
    x = map(q[1]), y = y, width = max(map(q[3]) - map(q[1]), 0.0022), height = 0.0105,
    just = c("left", "center"),
    gp = gp(fill = col_a(col, 0.30, use_alpha), col = col, lwd = 0.75)
  )
  grid.segments(map(q[2]), y - 0.0055, map(q[2]), y + 0.0055, gp = gp(col = INK, lwd = 1.20))
  if (!is.null(jitter_seed)) set.seed(jitter_seed)
  pts <- if (length(vals) > 40L) sample(vals, 40L) else vals
  grid.points(
    x = unit(map(pts), "npc"),
    y = unit(y + stats::runif(length(pts), -0.0025, 0.0025), "npc"),
    pch = 16, size = unit(0.58, "mm"),
    gp = gp(col = col_a(col, 0.45, use_alpha))
  )
}

draw_figs1 <- function(use_alpha = TRUE) {
  grid.newpage()
  grid.rect(gp = gp(fill = "#FFFFFF", col = NA))

  # =========================================================================
  # PANEL a: Combinatorial 6 x 20 permutation atlas + 01->11 migration + spread
  # =========================================================================
  grid.text("a", x = 0.015, y = 0.990, just = c("left", "top"), gp = gp(fontsize = 11.0, fontface = "bold", col = INK))
  grid.text(
    "Combinatorial arm 11 recovery atlas across all 120 ordered 3-door permutations",
    x = 0.036, y = 0.988, just = c("left", "top"),
    gp = gp(fontsize = 8.6, fontface = "bold", col = INK)
  )
  grid.text(
    "Each controller displays 6 first doors × 20 ordered 2-door suffixes (360 permutation cells total); rows align 1-to-1 to marginal 01 → 11 shifts",
    x = 0.036, y = 0.968, just = c("left", "top"),
    gp = gp(fontsize = 5.3, col = MUTED)
  )

  cb_x0 <- 0.745; cb_x1 <- 0.975; cb_y <- 0.946; cb_h <- 0.010
  grid.text("Perm L = 11 − 01 (pp):", x = cb_x0 - 0.008, y = cb_y, just = c("right", "center"), gp = gp(fontsize = 5.0, fontface = "bold", col = INK))
  sl_w <- (cb_x1 - cb_x0) / RAMP_N
  for (k in seq_len(RAMP_N)) {
    grid.rect(x = cb_x0 + (k - 1) * sl_w, y = cb_y, width = sl_w * 1.05, height = cb_h,
              just = c("left", "center"), gp = gp(fill = RAMP_HEX[k], col = NA))
  }
  grid.rect(x = cb_x0, y = cb_y, width = cb_x1 - cb_x0, height = cb_h, just = c("left", "center"), gp = gp(fill = NA, col = SUBTLE, lwd = 0.4))
  for (tk in c(0, 25, 50, 75, 100)) {
    xx <- cb_x0 + (tk / 100.0) * (cb_x1 - cb_x0)
    grid.segments(xx, cb_y - cb_h / 2, xx, cb_y - cb_h / 2 - 0.003, gp = gp(col = AXIS_COL, lwd = 0.5))
    grid.text(paste0(if (tk > 0) "+" else "", tk), x = xx, y = cb_y - cb_h / 2 - 0.008, just = c("center", "center"), gp = gp(fontsize = 4.6, col = MUTED))
  }

  hm_x0 <- 0.158; hm_x1 <- 0.590
  sh_x0 <- 0.614; sh_x1 <- 0.796
  qt_x0 <- 0.875; qt_x1 <- 0.985

  gap_w <- 0.0042
  cell_w <- (hm_x1 - hm_x0 - 4 * gap_w) / 20.0
  col_left <- numeric(20)
  for (c_i in 1:20) {
    blk <- (c_i - 1L) %/% 4L
    col_left[c_i] <- hm_x0 + (c_i - 1L) * cell_w + blk * gap_w
  }

  grid.text("First door (n)", x = 0.062, y = 0.910, just = c("left", "center"), gp = gp(fontsize = 5.3, fontface = "bold", col = AXIS_COL))
  grid.text("6 × 20 ordered 3-door permutations (5 second-door × 4 third-door suffixes)", x = (hm_x0 + hm_x1) / 2, y = 0.916, just = c("center", "center"), gp = gp(fontsize = 5.3, fontface = "bold", col = AXIS_COL))
  grid.text("Arm 01 → 11 rate", x = (sh_x0 + sh_x1) / 2, y = 0.910, just = c("center", "center"), gp = gp(fontsize = 5.3, fontface = "bold", col = AXIS_COL))
  grid.text("L (pp)", x = sh_x1 + 0.018, y = 0.910, just = c("center", "center"), gp = gp(fontsize = 4.9, fontface = "bold", col = INK))
  grid.text("120-perm spread", x = (qt_x0 + qt_x1) / 2, y = 0.910, just = c("center", "center"), gp = gp(fontsize = 5.3, fontface = "bold", col = AXIS_COL))

  for (b_i in 0:4) {
    bx0 <- col_left[b_i * 4L + 1L]
    bx1 <- col_left[b_i * 4L + 4L] + cell_w
    grid.segments(bx0 + 0.002, 0.892, bx1 - 0.002, 0.892, gp = gp(col = SLATE_LT, lwd = 0.75))
    grid.text(paste0("d2 group ", b_i + 1L), x = (bx0 + bx1) / 2, y = 0.896, just = c("center", "bottom"), gp = gp(fontsize = 4.2, col = SUBTLE))
  }

  blk_tops <- c(0.880, 0.763, 0.646)
  blk_h    <- 0.095
  row_h    <- blk_h / 6.0
  map_sh   <- function(p) sh_x0 + (p / 100.0) * (sh_x1 - sh_x0)

  for (vt in c(0, 25, 50, 75, 100)) {
    xx <- map_sh(vt)
    grid.segments(xx, blk_tops[3] - blk_h - 0.006, xx, blk_tops[1] + 0.004, gp = gp(col = GRID_LINE, lwd = 0.45))
    grid.segments(xx, blk_tops[3] - blk_h - 0.006, xx, blk_tops[3] - blk_h - 0.011, gp = gp(col = AXIS_COL, lwd = 0.6))
    grid.text(paste0(vt, "%"), x = xx, y = blk_tops[3] - blk_h - 0.020, just = c("center", "center"), gp = gp(fontsize = 4.7, col = MUTED))
  }
  grid.segments(sh_x0, blk_tops[3] - blk_h - 0.006, sh_x1, blk_tops[3] - blk_h - 0.006, gp = gp(col = AXIS_COL, lwd = 0.7))

  map_qy <- function(v, yb, yt) yb + (v / 105.0) * (yt - yb)

  set.seed(2026)
  for (ci in 1:3) {
    ctr <- ctrs[ci]
    yt <- blk_tops[ci]
    yb <- yt - blk_h
    y_rows <- yt - ((1:6) - 0.5) * row_h

    grid.text(ctr, x = 0.015, y = (yt + yb) / 2 + 0.006, just = c("left", "center"), gp = gp(fontsize = 7.4, fontface = "bold", col = INK))
    grid.text("n=1,000", x = 0.015, y = (yt + yb) / 2 - 0.009, just = c("left", "center"), gp = gp(fontsize = 4.2, col = SUBTLE))

    sub_p <- pp[pp$controller == ctr, ]
    stopifnot(nrow(sub_p) == 120L)

    for (ri in 1:6) {
      d1 <- colors_ord[ri]
      yy <- y_rows[ri]
      if (ri %% 2 == 1) {
        grid.rect(x = 0.060, y = yy, width = (sh_x1 + 0.036) - 0.060, height = row_h,
                  just = c("left", "center"), gp = gp(fill = "#FAFBFD", col = NA))
      }
      r_fc <- fc[fc$controller == ctr & fc$first_door_color == d1, ]
      stopifnot(nrow(r_fc) == 1L)
      grid.circle(x = 0.069, y = yy, r = unit(0.85, "mm"), gp = gp(fill = door_hex[[d1]], col = INK, lwd = 0.3))
      grid.text(sprintf("%s (%d)", d1, r_fc$n_opp), x = 0.080, y = yy, just = c("left", "center"), gp = gp(fontsize = 4.65, col = INK))

      row_p <- sub_p[sub_p$d1 == d1, ]
      stopifnot(nrow(row_p) == 20L)
      for (k in seq_len(nrow(row_p))) {
        c_idx <- row_p$col_idx[k]
        L_val <- row_p$L[k]
        cx_l <- col_left[c_idx]
        grid.rect(
          x = cx_l, y = yy, width = cell_w, height = row_h * 0.88,
          just = c("left", "center"),
          gp = gp(fill = val_to_ramp(L_val), col = "#FFFFFF", lwd = 0.35)
        )
        if (L_val == 0) {
          grid.circle(x = cx_l + cell_w / 2, y = yy, r = unit(0.55, "mm"), gp = gp(fill = AMBER, col = INK, lwd = 0.35))
        }
      }

      p01 <- 100.0 * r_fc$arm01_succ / r_fc$n_opp
      p11 <- 100.0 * r_fc$arm11_succ / r_fc$n_opp
      p10 <- 100.0 * r_fc$arm10_succ / r_fc$n_opp
      x01 <- map_sh(p01); x11 <- map_sh(p11); x10 <- map_sh(p10)

      grid.segments(x01, yy, x11, yy, gp = gp(col = col_a(COBALT, 0.38, use_alpha), lwd = 1.35))
      grid.points(x = unit(x01, "npc"), y = unit(yy, "npc"), pch = 16, size = unit(1.20, "mm"), gp = gp(col = AMBER))
      grid.points(x = unit(x11, "npc"), y = unit(yy, "npc"), pch = 16, size = unit(1.25, "mm"), gp = gp(col = COBALT))
      grid.segments(x10, yy - row_h * 0.25, x10, yy + row_h * 0.25, gp = gp(col = TEAL, lwd = 0.65))
      grid.text(sprintf("+%.1f", p11 - p01), x = sh_x1 + 0.004, y = yy, just = c("left", "center"), gp = gp(fontsize = 4.45, fontface = "bold", col = INK))
    }

    L_vec <- sub_p$L
    qs <- as.numeric(quantile(L_vec, probs = c(0.05, 0.25, 0.50, 0.75, 0.95)))
    for (vt in c(0, 50, 100)) {
      yy_q <- map_qy(vt, yb, yt)
      grid.segments(qt_x0, yy_q, qt_x1 - 0.004, yy_q, gp = gp(col = if (vt == 0) SLATE_LT else GRID_LINE, lwd = 0.4, lty = if (vt == 0) 2 else 1))
      if (ci == 1 || vt %in% c(0, 100)) {
        grid.text(as.character(vt), x = qt_x0 - 0.004, y = yy_q, just = c("right", "center"), gp = gp(fontsize = 4.1, col = SUBTLE))
      }
    }
    jx <- qt_x0 + 0.015 + runif(length(L_vec), -0.009, 0.009)
    jy <- map_qy(L_vec, yb, yt)
    grid.points(x = unit(jx, "npc"), y = unit(jy, "npc"), pch = 16, size = unit(0.62, "mm"),
                gp = gp(col = col_a(COBALT, 0.35, use_alpha)))
    bx_q <- qt_x0 + 0.036
    grid.segments(bx_q, map_qy(qs[1], yb, yt), bx_q, map_qy(qs[5], yb, yt), gp = gp(col = COBALT, lwd = 0.65))
    grid.rect(x = bx_q, y = map_qy((qs[2] + qs[4]) / 2, yb, yt),
              width = 0.015, height = max(map_qy(qs[4], yb, yt) - map_qy(qs[2], yb, yt), 0.003),
              just = c("center", "center"), gp = gp(fill = col_a(TEAL, 0.28, use_alpha), col = COBALT, lwd = 0.6))
    grid.segments(bx_q - 0.008, map_qy(qs[3], yb, yt), bx_q + 0.008, map_qy(qs[3], yb, yt), gp = gp(col = INK, lwd = 1.25))
    grid.text(sprintf("med\n+%.1f\n%s", qs[3], if (ci == 1) "119/120" else "120/120"),
              x = qt_x1 - 0.002, y = (yt + yb) / 2, just = c("right", "center"),
              gp = gp(fontsize = 4.35, fontface = "bold", col = COBALT, lineheight = 1.05))
  }

  leg_y <- blk_tops[3] - blk_h - 0.035
  grid.points(x = unit(0.616, "npc"), y = unit(leg_y, "npc"), pch = 16, size = unit(1.25, "mm"), gp = gp(col = AMBER))
  grid.text("Arm 01", x = 0.625, y = leg_y, just = c("left", "center"), gp = gp(fontsize = 4.7, fontface = "bold", col = AMBER))
  grid.points(x = unit(0.684, "npc"), y = unit(leg_y, "npc"), pch = 16, size = unit(1.25, "mm"), gp = gp(col = COBALT))
  grid.text("Arm 11", x = 0.693, y = leg_y, just = c("left", "center"), gp = gp(fontsize = 4.7, fontface = "bold", col = COBALT))
  grid.segments(0.752, leg_y - 0.005, 0.752, leg_y + 0.005, gp = gp(col = TEAL, lwd = 0.8))
  grid.text("Arm 10 tick", x = 0.760, y = leg_y, just = c("left", "center"), gp = gp(fontsize = 4.7, fontface = "bold", col = TEAL))

  grid.circle(x = 0.158, y = leg_y, r = unit(0.62, "mm"), gp = gp(fill = AMBER, col = INK, lwd = 0.35))
  grid.text("Single tie in C1: grey>yellow>green (1/3 vs 1/3, L = 0 pp); 0 negative permutations across all 360",
            x = 0.168, y = leg_y, just = c("left", "center"), gp = gp(fontsize = 4.65, col = MUTED))

  grid.segments(0.015, 0.492, 0.985, 0.492, gp = gp(col = SLATE_LT, lwd = 0.65))

  # =========================================================================
  # PANEL b: first-subgoal colour H/S lollipops + complementary state features
  # =========================================================================
  grid.text("b", x = 0.015, y = 0.480, just = c("left", "top"), gp = gp(fontsize = 11.0, fontface = "bold", col = INK))
  grid.text(
    "First-subgoal color stability of H / S and complementary event-step state features",
    x = 0.036, y = 0.478, just = c("left", "top"),
    gp = gp(fontsize = 8.6, fontface = "bold", col = INK)
  )
  grid.text(
    "Left: paired differences H = 100(arm 11 − arm 10)/n and S = 100(arm Nz − arm N)/n across six first-door colors per controller",
    x = 0.036, y = 0.460, just = c("left", "top"),
    gp = gp(fontsize = 5.0, col = MUTED)
  )
  grid.text(
    "Right: event-step navigation-hidden norm and pre-action policy logit margin by H paired outcome (complementary to Fig. 5b)",
    x = 0.036, y = 0.446, just = c("left", "top"),
    gp = gp(fontsize = 5.0, col = MUTED)
  )

  # ---- Left subpanel: H/S lollipops -------------------------------------
  l_x0 <- 0.150; l_x1 <- 0.405
  map_l <- function(v) l_x0 + (v - (-9.0)) / (9.0 - (-9.0)) * (l_x1 - l_x0)
  y_rows_l <- seq(0.398, 0.128, length.out = 18L)
  y_axis_b <- 0.108

  grp_fill <- c(C1 = "#EFF4F8", C3 = "#F6F8F9", C4 = "#EEF5F4")
  l_groups <- list(C1 = 1:6, C3 = 7:12, C4 = 13:18)
  for (ctr in ctrs) {
    ii <- l_groups[[ctr]]
    yt <- max(y_rows_l[ii]) + 0.008
    yb <- min(y_rows_l[ii]) - 0.008
    grid.rect(x = 0.020, y = (yt + yb) / 2, width = 0.418, height = yt - yb,
              just = c("left", "center"), gp = gp(fill = grp_fill[[ctr]], col = NA))
    grid.text(ctr, x = 0.029, y = (yt + yb) / 2, just = c("left", "center"),
              gp = gp(fontsize = 7.0, fontface = "bold", col = INK))
  }
  grid.text("H (pp)", x = 0.146, y = 0.430, just = c("right", "center"),
            gp = gp(fontsize = 4.8, fontface = "bold", col = AMBER))
  grid.text("S (pp)", x = 0.409, y = 0.430, just = c("left", "center"),
            gp = gp(fontsize = 4.8, fontface = "bold", col = TEAL))

  for (vt in c(-8, -4, 0, 4, 8)) {
    xx <- map_l(vt)
    grid.segments(xx, y_axis_b, xx, max(y_rows_l) + 0.008,
                  gp = gp(col = if (vt == 0) AXIS_COL else GRID_LINE, lwd = if (vt == 0) 0.7 else 0.45))
    grid.segments(xx, y_axis_b, xx, y_axis_b - 0.004, gp = gp(col = AXIS_COL, lwd = 0.6))
    grid.text(if (vt > 0) paste0("+", vt) else as.character(vt), x = xx, y = y_axis_b - 0.013,
              just = c("center", "center"), gp = gp(fontsize = 4.6, col = MUTED))
  }
  grid.segments(l_x0, y_axis_b, l_x1, y_axis_b, gp = gp(col = AXIS_COL, lwd = 0.7))

  for (ci in seq_along(ctrs)) {
    ctr <- ctrs[ci]
    for (ri in 1:6) {
      d1 <- colors_ord[ri]
      idx <- (ci - 1L) * 6L + ri
      yy <- y_rows_l[idx]
      r_fc <- fc[fc$controller == ctr & fc$first_door_color == d1, ]
      stopifnot(nrow(r_fc) == 1L)
      Hv <- r_fc$H
      Sv <- r_fc$S

      grid.circle(x = 0.057, y = yy, r = unit(0.72, "mm"), gp = gp(fill = door_hex[[d1]], col = INK, lwd = 0.3))
      grid.text(d1, x = 0.064, y = yy, just = c("left", "center"), gp = gp(fontsize = 4.75, col = INK))
      grid.text(sprintf("n=%d", r_fc$n_opp), x = 0.101, y = yy, just = c("left", "center"), gp = gp(fontsize = 4.05, col = SUBTLE))

      yH <- yy + 0.0022
      yS <- yy - 0.0022
      hcol <- if (Hv < 0) AMBER else if (Hv > 0) COBALT else SLATE
      scol <- if (Sv > 0) TEAL else SLATE
      if (Hv != 0) {
        grid.segments(map_l(0), yH, map_l(Hv), yH, gp = gp(col = col_a(hcol, 0.40, use_alpha), lwd = 0.95))
      }
      if (Sv != 0) {
        grid.segments(map_l(0), yS, map_l(Sv), yS, gp = gp(col = col_a(TEAL, 0.40, use_alpha), lwd = 0.95))
      }
      grid.points(x = unit(map_l(Sv), "npc"), y = unit(yS, "npc"), pch = 23, size = unit(1.25, "mm"),
                  gp = gp(fill = if (Sv == 0) "#FFFFFF" else col_a(TEAL, 0.55, use_alpha), col = scol, lwd = 0.8))
      grid.points(x = unit(map_l(Hv), "npc"), y = unit(yH, "npc"), pch = 21, size = unit(1.15, "mm"),
                  gp = gp(fill = hcol, col = INK, lwd = 0.45))

      grid.text(sprintf("%+.1f", Hv), x = 0.146, y = yy, just = c("right", "center"),
                gp = gp(fontsize = 4.10, fontface = "bold", col = hcol))
      grid.text(sprintf("%+.1f", Sv), x = 0.409, y = yy, just = c("left", "center"),
                gp = gp(fontsize = 4.10, fontface = "bold", col = scol))
    }
  }

  # Left legend
  grid.points(x = unit(0.030, "npc"), y = unit(0.066, "npc"), pch = 21, size = unit(1.15, "mm"),
              gp = gp(fill = AMBER, col = INK, lwd = 0.45))
  grid.text("H = 11 − 10 (post-fault)", x = 0.039, y = 0.066, just = c("left", "center"),
            gp = gp(fontsize = 4.7, fontface = "bold", col = AMBER))
  grid.points(x = unit(0.171, "npc"), y = unit(0.066, "npc"), pch = 23, size = unit(1.25, "mm"),
              gp = gp(fill = col_a(TEAL, 0.55, use_alpha), col = TEAL, lwd = 0.8))
  grid.text("S = Nz − N (no-fault)", x = 0.180, y = 0.066, just = c("left", "center"),
            gp = gp(fontsize = 4.7, fontface = "bold", col = TEAL))
  grid.text("H and S markers offset vertically within each row; values are exact",
            x = 0.300, y = 0.066, just = c("left", "center"),
            gp = gp(fontsize = 4.25, col = SUBTLE))

  # ---- Right subpanel: state features by H paired outcome ----------------
  grid.segments(0.440, 0.100, 0.440, 0.420, gp = gp(col = GRID_LINE, lwd = 0.7))

  r_nav0 <- 0.596; r_nav1 <- 0.722
  r_mar0 <- 0.774; r_mar1 <- 0.900
  nav_min <- 8.4; nav_max <- 10.4
  mar_min <- 0.0
  mar_max <- max(15.0, ceiling(max(opp$policy_logit_margin) + 0.5))
  map_nav <- function(v) r_nav0 + (v - nav_min) / (nav_max - nav_min) * (r_nav1 - r_nav0)
  map_mar <- function(v) r_mar0 + (v - mar_min) / (mar_max - mar_min) * (r_mar1 - r_mar0)

  grid.text("Navigation-hidden ||N*||2", x = (r_nav0 + r_nav1) / 2, y = 0.430,
            just = c("center", "center"), gp = gp(fontsize = 5.9, fontface = "bold", col = AXIS_COL))
  grid.text("Pre-action policy logit margin", x = (r_mar0 + r_mar1) / 2, y = 0.430,
            just = c("center", "center"), gp = gp(fontsize = 5.9, fontface = "bold", col = AXIS_COL))

  y_rows_r <- seq(0.398, 0.140, length.out = 10L)
  r_groups <- list(C1 = 1:3, C3 = 4:6, C4 = 7:10)
  for (ctr in ctrs) {
    ii <- r_groups[[ctr]]
    yt <- max(y_rows_r[ii]) + 0.010
    yb <- min(y_rows_r[ii]) - 0.010
    grid.rect(x = 0.455, y = (yt + yb) / 2, width = 0.530, height = yt - yb,
              just = c("left", "center"), gp = gp(fill = grp_fill[[ctr]], col = NA))
    grid.text(ctr, x = 0.462, y = (yt + yb) / 2, just = c("left", "center"),
              gp = gp(fontsize = 6.8, fontface = "bold", col = INK))
  }

  for (vt in c(8.5, 9.0, 9.5, 10.0)) {
    xx <- map_nav(vt)
    grid.segments(xx, y_axis_b, xx, max(y_rows_r) + 0.012, gp = gp(col = GRID_LINE, lwd = 0.45))
    grid.segments(xx, y_axis_b, xx, y_axis_b - 0.004, gp = gp(col = AXIS_COL, lwd = 0.6))
    grid.text(sprintf("%.1f", vt), x = xx, y = y_axis_b - 0.013, just = c("center", "center"),
              gp = gp(fontsize = 4.6, col = MUTED))
  }
  for (vt in c(0, 5, 10, 15)) {
    xx <- map_mar(vt)
    grid.segments(xx, y_axis_b, xx, max(y_rows_r) + 0.012, gp = gp(col = GRID_LINE, lwd = 0.45))
    grid.segments(xx, y_axis_b, xx, y_axis_b - 0.004, gp = gp(col = AXIS_COL, lwd = 0.6))
    grid.text(as.character(vt), x = xx, y = y_axis_b - 0.013, just = c("center", "center"),
              gp = gp(fontsize = 4.6, col = MUTED))
  }
  grid.segments(r_nav0, y_axis_b, r_nav1, y_axis_b, gp = gp(col = AXIS_COL, lwd = 0.7))
  grid.segments(r_mar0, y_axis_b, r_mar1, y_axis_b, gp = gp(col = AXIS_COL, lwd = 0.7))

  set.seed(2027)
  for (idx in seq_along(h_specs)) {
    sp <- h_specs[[idx]]
    yy <- y_rows_r[idx]
    sub <- opp[opp$controller == sp$ctr & opp$H_cell == sp$cell, ]
    n_s <- nrow(sub)
    is_hi <- (sp$ctr == "C3" && sp$cell == "b")

    grid.text(sp$lbl, x = 0.488, y = yy, just = c("left", "center"),
              gp = gp(fontsize = 4.7, fontface = if (is_hi) "bold" else "plain",
                      col = if (is_hi) AMBER else INK))
    grid.text(sprintf("n=%d", n_s), x = 0.980, y = yy, just = c("right", "center"),
              gp = gp(fontsize = 4.2, col = SUBTLE))

    draw_box_scatter(sub$norm_nav_hidden_after_fwd, yy, r_nav0, r_nav1,
                     nav_min, nav_max, sp$col, use_alpha, jitter_seed = 3000 + idx)
    draw_box_scatter(sub$policy_logit_margin, yy, r_mar0, r_mar1,
                     mar_min, mar_max, sp$col, use_alpha, jitter_seed = 4000 + idx)
  }

  # Footer
  grid.segments(0.015, 0.050, 0.985, 0.050, gp = gp(col = GRID_LINE, lwd = 0.7))
  grid.text(
    paste0(
      "Panel a: n = 1,000 paired opportunities per valid controller (C1/C3/C4), with 2–18 opportunities per ordered permutation; C2 and C0 excluded.\n",
      "Panel b: color marginals use n = 128–191 opportunities per cell; state features are descriptive event-step summaries, not causal probes."
    ),
    x = 0.015, y = 0.037, just = c("left", "top"),
    gp = gp(fontsize = 4.75, col = MUTED, lineheight = 1.15)
  )
}

png_stage <- file.path(stage_dir, "FigS1.png")
pdf_stage <- file.path(stage_dir, "FigS1.pdf")
svg_stage <- file.path(stage_dir, "FigS1.svg")
eps_stage <- file.path(stage_dir, "FigS1.eps")

H_IN <- 7.45
ragg::agg_png(png_stage, width = 6.85, height = H_IN, units = "in", res = 300, background = "#FFFFFF")
draw_figs1(use_alpha = TRUE); dev.off()

grDevices::cairo_pdf(pdf_stage, width = 6.85, height = H_IN, family = FONT, bg = "#FFFFFF")
draw_figs1(use_alpha = TRUE); dev.off()

grDevices::svg(svg_stage, width = 6.85, height = H_IN, family = FONT, bg = "#FFFFFF")
draw_figs1(use_alpha = TRUE); dev.off()

grDevices::cairo_ps(eps_stage, width = 6.85, height = H_IN, family = FONT, bg = "#FFFFFF", onefile = FALSE)
draw_figs1(use_alpha = FALSE); dev.off()

for (fn in c("FigS1.png", "FigS1.pdf", "FigS1.svg", "FigS1.eps")) {
  ok <- file.copy(file.path(stage_dir, fn), file.path(here, fn), overwrite = TRUE)
  stopifnot(ok)
  cat(fn, file.info(file.path(here, fn))$size, "bytes\n")
}
