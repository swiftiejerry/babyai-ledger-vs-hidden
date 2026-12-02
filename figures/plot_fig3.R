#!/usr/bin/env Rscript
# Main Fig. 3: Seven-arm Kaplan-Meier unresolved fraction (21,000 episodes) + risk table
# Cloned visually from paper-redraw rf-0018 (open L axes, horizontal gridlines, censored ticks, aligned risk table)

suppressPackageStartupMessages({
  library(grid)
})

args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
here <- if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg[1]), winslash = "/", mustWork = FALSE)) else getwd()
stage_dir <- Sys.getenv("V4_FIG_STAGE", unset = file.path(tempdir(), "v4_fig3"))
dir.create(stage_dir, recursive = TRUE, showWarnings = FALSE)

data_path <- normalizePath(file.path(here, "..", "data", "derived", "all_21k_episodes.csv"), winslash = "/", mustWork = TRUE)
ep <- read.csv(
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

stopifnot(nrow(ep) == 21000L)
controllers <- c("C1", "C3", "C4")
arms_order <- c("00", "01", "10", "11", "R", "N", "Nz")

# Strict verification of expected counts before plotting
expected_succ <- list(
  C1 = c("00" = 38L, "01" = 71L, "10" = 953L, "11" = 940L, "R" = 940L, "N" = 970L, "Nz" = 977L),
  C3 = c("00" = 165L, "01" = 117L, "10" = 931L, "11" = 883L, "R" = 883L, "N" = 921L, "Nz" = 927L),
  C4 = c("00" = 4L, "01" = 3L, "10" = 836L, "11" = 833L, "R" = 833L, "N" = 839L, "Nz" = 878L)
)
for (ctr in controllers) {
  for (a in arms_order) {
    sub <- ep[ep$controller == ctr & ep$arm == a, ]
    stopifnot(nrow(sub) == 1000L)
    stopifnot(sum(sub$success == 1L) == expected_succ[[ctr]][[a]])
    stopifnot(sum(sub$truncated == 1L) == (1000L - expected_succ[[ctr]][[a]]))
  }
}

# Font choice
FONT <- "Arial"
if (requireNamespace("systemfonts", quietly = TRUE)) {
  avail <- unique(systemfonts::system_fonts()$family)
  if (!("Arial" %in% avail)) FONT <- "sans"
}
gp <- function(..., fontfamily = FONT) grid::gpar(..., fontfamily = fontfamily)

# EPS-safe alpha blending helper
col_a <- function(hex, alpha = 1.0, use_alpha = TRUE, bg = "#FFFFFF") {
  if (use_alpha && alpha < 1.0) {
    return(grDevices::adjustcolor(hex, alpha.f = alpha))
  }
  c_fg <- grDevices::col2rgb(hex)[, 1]
  c_bg <- grDevices::col2rgb(bg)[, 1]
  mix <- round((1 - alpha) * c_bg + alpha * c_fg)
  grDevices::rgb(mix[1], mix[2], mix[3], maxColorValue = 255)
}

# Palette & arm styling (restrained, colorblind-safe)
INK       <- "#17232C"
MUTED     <- "#46515C"
AXIS_COL  <- "#27313A"
GRID_LINE <- "#E5E8EB"
ZEBRA     <- "#F6F8F9"
CENSOR_CL <- "#637381"

arm_meta <- list(
  "00" = list(col = "#B84A5A", lty = 1, lwd = 1.55, label = "00  (2,2; 0)"),
  "01" = list(col = "#C96A29", lty = 1, lwd = 1.55, label = "01  (2,2; T*)"),
  "10" = list(col = "#4E88B8", lty = 1, lwd = 1.55, label = "10  (1,1; 0)"),
  "11" = list(col = "#2C5F8A", lty = 1, lwd = 2.00, label = "11  (1,1; T*)"),
  "R"  = list(col = "#167C80", lty = "22", lwd = 1.45, label = "R   (forced ref)"),
  "N"  = list(col = "#637381", lty = "42", lwd = 1.35, label = "N   (no-fault)"),
  "Nz" = list(col = "#9BA7B0", lty = "12", lwd = 1.35, label = "Nz  (no-fault 0)")
)

# Compute exact Kaplan-Meier step curve S(t) = unresolved fraction over t in [0, 720]
compute_km_steps <- function(sub_df, t_max = 720L) {
  ev_times <- sort(unique(sub_df$steps[sub_df$success == 1L]))
  # Since all failures are right-censored at horizon t=720 and all successes have steps < 720,
  # S(t) drops cleanly at each exact success step.
  xs <- c(0)
  ys <- c(1.0)
  s_curr <- 1.0
  for (tt in ev_times) {
    at_risk <- sum(sub_df$steps >= tt)
    deaths  <- sum(sub_df$steps == tt & sub_df$success == 1L)
    if (deaths > 0 && at_risk > 0) {
      s_next <- s_curr * (1 - deaths / at_risk)
      xs <- c(xs, tt, tt)
      ys <- c(ys, s_curr, s_next)
      s_curr <- s_next
    }
  }
  xs <- c(xs, t_max)
  ys <- c(ys, s_curr)
  list(x = xs, y = ys, y_end = s_curr)
}

# Precompute KM curves and risk counts
km_cache <- list()
risk_times <- c(0L, 30L, 60L, 120L, 360L, 720L)
risk_cache <- list()

for (ctr in controllers) {
  km_cache[[ctr]] <- list()
  rc <- matrix(0L, nrow = length(arms_order), ncol = length(risk_times))
  rownames(rc) <- arms_order
  for (i in seq_along(arms_order)) {
    a <- arms_order[i]
    sub <- ep[ep$controller == ctr & ep$arm == a, ]
    km_cache[[ctr]][[a]] <- compute_km_steps(sub, 720L)
    for (j in seq_along(risk_times)) {
      t_cut <- risk_times[j]
      if (t_cut == 720L) {
        rc[i, j] <- sum(sub$truncated == 1L)
      } else {
        rc[i, j] <- sum(sub$steps > t_cut)
      }
    }
  }
  risk_cache[[ctr]] <- rc
}

ctrl_subtitles <- c(
  C1 = "C1 (seed 270001)  ·  11=R: 940/1,000",
  C3 = "C3 (seed 270021)  ·  11=R: 883/1,000",
  C4 = "C4 (seed 270031)  ·  11=R: 833/1,000"
)

draw_fig3 <- function(use_alpha = TRUE) {
  grid.newpage()
  grid.rect(gp = gp(fill = "#FFFFFF", col = NA))

  # Top Header: Panel a
  grid.text("a", x = 0.015, y = 0.985, just = c("left", "top"), gp = gp(fontsize = 11.0, fontface = "bold", col = INK))
  grid.text(
    "Seven-arm cumulative unresolved episode fraction across 21,000 frozen episodes",
    x = 0.038, y = 0.983, just = c("left", "top"),
    gp = gp(fontsize = 9.2, fontface = "bold", col = INK)
  )
  grid.text(
    "Kaplan–Meier step curves per controller (n = 1,000 opportunities × 7 arms each; no cross-controller pooling); insets magnify steps 0–80",
    x = 0.038, y = 0.958, just = c("left", "top"),
    gp = gp(fontsize = 6.0, col = MUTED)
  )

  # Unified horizontal 7-arm legend strip below subtitle
  leg_x <- seq(0.055, 0.855, length.out = 7)
  leg_y <- 0.922
  for (i in seq_along(arms_order)) {
    a <- arms_order[i]
    m <- arm_meta[[a]]
    lx <- leg_x[i]
    grid.segments(lx, leg_y, lx + 0.025, leg_y, gp = gp(col = m$col, lwd = m$lwd, lty = m$lty))
    grid.text(m$label, x = lx + 0.030, y = leg_y, just = c("left", "center"), gp = gp(fontsize = 5.6, col = INK, fontface = if (a %in% c("11", "R")) "bold" else "plain"))
  }

  # Controller 3-column coordinates (leaving space on left for y-axis label & Panel b arm labels)
  col_x0 <- c(0.115, 0.415, 0.715)
  col_w  <- 0.258
  y_km0  <- 0.440
  y_km1  <- 0.855

  # Draw 3 KM panels
  for (c_idx in seq_along(controllers)) {
    ctr <- controllers[c_idx]
    px0 <- col_x0[c_idx]
    px1 <- px0 + col_w
    map_x <- function(t) px0 + (t / 720.0) * col_w
    map_y <- function(s) y_km0 + s * (y_km1 - y_km0)

    # Column header title above KM panel
    grid.text(ctrl_subtitles[[ctr]], x = (px0 + px1) / 2, y = 0.882, just = c("center", "center"), gp = gp(fontsize = 6.8, fontface = "bold", col = INK))

    # Subtle horizontal gridlines (rf-0018 style)
    for (p in seq(0, 1, by = 0.25)) {
      yy <- map_y(p)
      grid.segments(px0, yy, px1, yy, gp = gp(col = if (p == 0.5) "#CBD5E1" else GRID_LINE, lwd = if (p == 0.5) 0.7 else 0.55, lty = if (p == 0.5) 3 else 1))
    }

    # Vertical dashed right-censoring horizon line at t = 720
    x_cens <- map_x(720)
    grid.segments(x_cens, map_y(0), x_cens, map_y(1.01), gp = gp(col = "#C8D1D9", lwd = 0.7, lty = 2))

    # Draw step curves in drawing order (draw R on top of 11 so both dashed/solid stay visible)
    draw_ord <- c("Nz", "N", "10", "00", "01", "11", "R")
    for (a in draw_ord) {
      m <- arm_meta[[a]]
      cur <- km_cache[[ctr]][[a]]
      grid.lines(x = map_x(cur$x), y = map_y(cur$y), gp = gp(col = m$col, lwd = m$lwd, lty = m$lty, lineend = "butt", linejoin = "mitre"))
      # Right-censoring tick '|' at t = 720
      y_tick <- map_y(cur$y_end)
      grid.segments(x_cens, y_tick - 0.008, x_cens, y_tick + 0.008, gp = gp(col = m$col, lwd = 1.0))
    }

    # Open L-axis (rf-0018 signature)
    grid.segments(px0, map_y(0), px0, map_y(1.01), gp = gp(col = AXIS_COL, lwd = 0.85))
    grid.segments(px0, map_y(0), px1, map_y(0), gp = gp(col = AXIS_COL, lwd = 0.85))

    # Y ticks on every panel; labels only on leftmost panel for uncluttered visual hierarchy
    for (p in seq(0, 1, by = 0.25)) {
      yy <- map_y(p)
      grid.segments(px0, yy, px0 - 0.006, yy, gp = gp(col = AXIS_COL, lwd = 0.75))
      if (c_idx == 1) {
        grid.text(paste0(round(p * 100), "%"), x = px0 - 0.011, y = yy, just = c("right", "center"), gp = gp(fontsize = 5.9, col = MUTED))
      }
    }
    if (c_idx == 1) {
      grid.text("Unresolved episode fraction", x = 0.025, y = (y_km0 + y_km1) / 2, rot = 90, just = c("center", "center"), gp = gp(fontsize = 7.2, fontface = "bold", col = AXIS_COL))
    }

    # X ticks
    for (xt in c(0, 180, 360, 540, 720)) {
      xx <- map_x(xt)
      grid.segments(xx, map_y(0), xx, map_y(0) - 0.008, gp = gp(col = AXIS_COL, lwd = 0.75))
      lbl <- if (xt == 720) "720*" else as.character(xt)
      grid.text(lbl, x = xx, y = map_y(0) - 0.021, just = c("center", "center"), gp = gp(fontsize = 5.8, col = MUTED))
    }
    grid.text("Episode step", x = (px0 + px1) / 2, y = map_y(0) - 0.044, just = c("center", "center"), gp = gp(fontsize = 6.3, fontface = "bold", col = AXIS_COL))

    # Clean 0-80 step zoom inset inside open center band [150, 700] x [0.22, 0.78]
    iz_x0 <- map_x(165); iz_x1 <- map_x(705)
    iz_y0 <- map_y(0.24); iz_y1 <- map_y(0.76)
    grid.rect(x = iz_x0, y = iz_y0, width = iz_x1 - iz_x0, height = iz_y1 - iz_y0, just = c("left", "bottom"), gp = gp(fill = "#FFFFFF", col = "#CBD5E1", lwd = 0.65))

    # Inner plotting box inside inset
    ip_x0 <- iz_x0 + 0.032; ip_x1 <- iz_x1 - 0.008
    ip_y0 <- iz_y0 + 0.036; ip_y1 <- iz_y1 - 0.030
    map_ix <- function(t) ip_x0 + (pmin(t, 80) / 80.0) * (ip_x1 - ip_x0)
    map_iy <- function(s) ip_y0 + s * (ip_y1 - ip_y0)

    grid.text("Steps 0–80 zoom", x = ip_x0 + 0.003, y = iz_y1 - 0.013, just = c("left", "center"), gp = gp(fontsize = 5.3, fontface = "bold", col = MUTED))
    for (p in c(0, 0.25, 0.5, 0.75, 1.0)) {
      grid.segments(ip_x0, map_iy(p), ip_x1, map_iy(p), gp = gp(col = GRID_LINE, lwd = 0.4))
    }
    for (a in draw_ord) {
      m <- arm_meta[[a]]
      cur <- km_cache[[ctr]][[a]]
      # Clip curve strictly to t in [0, 80]
      idx_le <- which(cur$x <= 80)
      xs_z <- c(cur$x[idx_le], 80)
      ys_z <- c(cur$y[idx_le], cur$y[max(idx_le)])
      grid.lines(x = map_ix(xs_z), y = map_iy(ys_z), gp = gp(col = m$col, lwd = m$lwd * 0.85, lty = m$lty, lineend = "butt", linejoin = "mitre"))
    }
    # Inset open L axis
    grid.segments(ip_x0, ip_y0, ip_x0, ip_y1, gp = gp(col = AXIS_COL, lwd = 0.6))
    grid.segments(ip_x0, ip_y0, ip_x1, ip_y0, gp = gp(col = AXIS_COL, lwd = 0.6))
    for (p in c(0, 0.5, 1.0)) {
      grid.text(paste0(p * 100, "%"), x = ip_x0 - 0.004, y = map_iy(p), just = c("right", "center"), gp = gp(fontsize = 5.0, col = MUTED))
    }
    for (xt in c(0, 20, 40, 60, 80)) {
      xx <- map_ix(xt)
      grid.segments(xx, ip_y0, xx, ip_y0 - 0.004, gp = gp(col = AXIS_COL, lwd = 0.55))
      grid.text(as.character(xt), x = xx, y = ip_y0 - 0.015, just = c("center", "center"), gp = gp(fontsize = 5.0, col = MUTED))
    }

    # Subtle zoom bracket link from t=80 on bottom axis to left of inset
    x_80_main <- map_x(80)
    grid.segments(x_80_main, map_y(0.0), x_80_main, iz_y0, gp = gp(col = col_a(CENSOR_CL, 0.45, use_alpha), lwd = 0.5, lty = 3))
    grid.segments(x_80_main, iz_y0, iz_x0, iz_y0, gp = gp(col = col_a(CENSOR_CL, 0.45, use_alpha), lwd = 0.5, lty = 3))
  }

  # =========================================================================
  # PANEL b: Aligned Unresolved Episodes at Risk Table (rf-0018 clone)
  # =========================================================================
  grid.text("b", x = 0.015, y = 0.371, just = c("left", "top"), gp = gp(fontsize = 11.0, fontface = "bold", col = INK))
  grid.text(
    "Unresolved episodes at risk at exact step cutoffs (out of 1,000 paired opportunities per arm)",
    x = 0.038, y = 0.369, just = c("left", "top"),
    gp = gp(fontsize = 8.6, fontface = "bold", col = INK)
  )
  grid.text(
    "Step 720* reports unresolved right-censored episodes at truncation horizon; all remaining 1,000 − censored episodes terminated with positive reward",
    x = 0.038, y = 0.345, just = c("left", "top"),
    gp = gp(fontsize = 5.8, col = MUTED)
  )

  # Subtle controller subheaders cleanly above each 6-column cutoff block
  y_ctrl_hdr <- 0.321
  y_tbl_hdr <- 0.296
  row_ys <- seq(0.266, 0.090, length.out = 7)
  row_h <- 0.027

  for (c_idx in seq_along(controllers)) {
    ctr <- controllers[c_idx]
    px0 <- col_x0[c_idx]; px1 <- px0 + col_w
    grid.text(ctr, x = (px0 + px1) / 2, y = y_ctrl_hdr, just = c("center", "center"),
              gp = gp(fontsize = 6.0, fontface = "bold", col = INK))
    grid.segments(px0 + 0.005, y_ctrl_hdr - 0.010, px1 - 0.005, y_ctrl_hdr - 0.010,
                  gp = gp(col = "#CBD5E1", lwd = 0.65))
  }

  grid.text("Arm", x = 0.020, y = y_tbl_hdr, just = c("left", "center"), gp = gp(fontsize = 6.0, fontface = "bold", col = AXIS_COL))
  grid.text("Step:", x = 0.096, y = y_tbl_hdr, just = c("right", "center"), gp = gp(fontsize = 5.7, fontface = "bold", col = MUTED))

  # Zebra stripes across full width
  for (i in seq_along(arms_order)) {
    yy <- row_ys[i]
    if (i %% 2 == 1) {
      grid.rect(x = 0.015, y = yy, width = 0.970, height = row_h, just = c("left", "center"), gp = gp(fill = ZEBRA, col = NA))
    }
    # White separator gaps between controller blocks (rf-0111/0109 precision style)
    for (gx in c(0.394, 0.694)) {
      grid.rect(x = gx, y = yy, width = 0.012, height = row_h * 1.05, gp = gp(fill = "#FFFFFF", col = NA))
    }
    a <- arms_order[i]
    m <- arm_meta[[a]]
    # Colored dot swatch (rf-0018 signature)
    grid.circle(x = 0.025, y = yy, r = unit(1.0, "mm"), gp = gp(fill = m$col, col = NA))
    lbl <- if (a == "11") "11  (≡ R)" else if (a == "R") "R   (≡ 11)" else a
    grid.text(lbl, x = 0.036, y = yy, just = c("left", "center"), gp = gp(fontsize = 5.9, fontface = if (a %in% c("11", "R")) "bold" else "plain", col = INK))
  }

  # Thin divider under column headers
  grid.segments(0.015, y_tbl_hdr - 0.014, 0.985, y_tbl_hdr - 0.014, gp = gp(col = GRID_LINE, lwd = 0.8))

  col_lbls <- c("0", "30", "60", "120", "360", "720*")
  for (c_idx in seq_along(controllers)) {
    ctr <- controllers[c_idx]
    px0 <- col_x0[c_idx]
    xs_col <- seq(px0 + 0.015, px0 + col_w - 0.012, length.out = 6)
    for (j in seq_along(col_lbls)) {
      grid.text(col_lbls[j], x = xs_col[j], y = y_tbl_hdr, just = c("center", "center"), gp = gp(fontsize = 5.8, fontface = "bold", col = if (j == 6) CENSOR_CL else AXIS_COL))
    }
    rc <- risk_cache[[ctr]]
    for (i in seq_along(arms_order)) {
      yy <- row_ys[i]
      a <- arms_order[i]
      for (j in seq_along(col_lbls)) {
        val <- rc[i, j]
        grid.text(
          as.character(val),
          x = xs_col[j], y = yy, just = c("center", "center"),
          gp = gp(
            fontsize = 5.7,
            fontface = if (j == 6 && a %in% c("00", "01")) "bold" else "plain",
            col = if (a %in% c("11", "R") && j == 6) arm_meta[[a]]$col else INK
          )
        )
      }
    }
  }

  # Footer rule & note (>= 5.3 pt, safely within margins)
  grid.segments(0.015, 0.060, 0.985, 0.060, gp = gp(col = GRID_LINE, lwd = 0.7))
  grid.text(
    paste0(
      "Zero episodes terminated without positive reward across 21,000 runs; every unresolved episode hit 720-step censoring. Arm 11 matches R (0/3,000 mismatches).\n",
      "C2 (428/1,000, STOP_BUDGET_ESTIMATE) and C0 (0 eligible in 2,122 seeds, effect UNKNOWN) have incomplete seven-arm rosters and are excluded rather than pooled."
    ),
    x = 0.015, y = 0.048, just = c("left", "top"),
    gp = gp(fontsize = 5.3, col = MUTED, lineheight = 1.18)
  )
}

# Export via ASCII stage directory cleanly (PNG/PDF/SVG first with alpha, EPS last without alpha)
png_stage <- file.path(stage_dir, "Fig3.png")
pdf_stage <- file.path(stage_dir, "Fig3.pdf")
svg_stage <- file.path(stage_dir, "Fig3.svg")
eps_stage <- file.path(stage_dir, "Fig3.eps")

ragg::agg_png(png_stage, width = 6.85, height = 5.95, units = "in", res = 300, background = "#FFFFFF")
draw_fig3(use_alpha = TRUE); dev.off()

grDevices::cairo_pdf(pdf_stage, width = 6.85, height = 5.95, family = FONT, bg = "#FFFFFF")
draw_fig3(use_alpha = TRUE); dev.off()

grDevices::svg(svg_stage, width = 6.85, height = 5.95, family = FONT, bg = "#FFFFFF")
draw_fig3(use_alpha = TRUE); dev.off()

grDevices::cairo_ps(eps_stage, width = 6.85, height = 5.95, family = FONT, bg = "#FFFFFF", onefile = FALSE)
draw_fig3(use_alpha = FALSE); dev.off()

for (fn in c("Fig3.png", "Fig3.pdf", "Fig3.svg", "Fig3.eps")) {
  ok <- file.copy(file.path(stage_dir, fn), file.path(here, fn), overwrite = TRUE)
  stopifnot(ok)
  cat(fn, file.info(file.path(here, fn))$size, "bytes\n")
}
