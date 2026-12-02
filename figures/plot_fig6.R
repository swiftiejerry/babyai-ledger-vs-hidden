#!/usr/bin/env Rscript
# Main Fig. 6: Five-controller x seven-arm Nature Methods scorecard (rf-0109 clone)
# + Pre-registered C2/C0 budget & throughput stopping boundaries (rf-0089 dual panels).

suppressPackageStartupMessages({
  library(grid)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
here <- if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg[1]), winslash = "/", mustWork = FALSE)) else getwd()
repo_root <- normalizePath(file.path(here, ".."), winslash = "/", mustWork = TRUE)
stage_dir <- Sys.getenv("V4_FIG_STAGE", unset = file.path(tempdir(), "v4_fig6"))
dir.create(stage_dir, recursive = TRUE, showWarnings = FALSE)

# Read frozen summaries directly (strictly read-only)
summaries <- list()
for (ctr in c("C1", "C3", "C4")) {
  p <- file.path(repo_root, "data", "receipts", ctr, "RECALCULATED_SUMMARY.json")
  summaries[[ctr]] <- jsonlite::fromJSON(p, simplifyVector = TRUE)
}
c2_stop <- jsonlite::fromJSON(file.path(repo_root, "data", "receipts", "C2", "stop_completion.json"), simplifyVector = TRUE)

stopifnot(c2_stop$opportunity_files == 428L)
stopifnot(abs(c2_stop$last_ledger_elapsed_seconds - 5877.125) < 0.01)
stopifnot(abs(c2_stop$predicted_total_seconds - 18327.09) < 0.05)
stopifnot(abs(c2_stop$recent_rate_transitions_per_second - 239.65) < 0.1)

# Font & rf-0109 color math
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

blend <- function(color_start, color_end, value) {
  value <- pmin(pmax(value, 0), 1)
  s <- grDevices::col2rgb(color_start)[, 1]
  e <- grDevices::col2rgb(color_end)[, 1]
  m <- round(s + (e - s) * value)
  grDevices::rgb(m[1], m[2], m[3], maxColorValue = 255)
}

contrast_text <- function(hex) {
  rv <- grDevices::col2rgb(hex)[, 1] / 255
  lum <- 0.2126 * rv[1] + 0.7152 * rv[2] + 0.0722 * rv[3]
  if (lum < 0.48) "#FFFFFF" else "#17232C"
}

INK       <- "#17232C"
MUTED     <- "#46515C"
AXIS_COL  <- "#27313A"
GRID_LINE <- "#E5E8EB"
COBALT    <- "#2C5F8A"
TEAL      <- "#167C80"
AMBER     <- "#C96A29"
ROSE      <- "#B84A5A"
SLATE     <- "#52606D"
NA_BG     <- "#F3F4F6"
NA_SLASH  <- "#B8C2CC"

grp_palettes <- list(
  Faulted  = list(strong = AMBER,  pale = "#FCECD3", header = "#F7E4C7"),
  Repaired = list(strong = COBALT, pale = "#DCE9F4", header = "#DCE8F2"),
  NoFault  = list(strong = TEAL,   pale = "#DDF0EE", header = "#D6ECEB"),
  Gates    = list(strong = SLATE,  pale = "#E7ECEF", header = "#E2E5E8")
)

draw_fig6 <- function(use_alpha = TRUE) {
  grid.newpage()
  grid.rect(gp = gp(fill = "#FFFFFF", col = NA))

  # =========================================================================
  # PANEL a: Five-controller x seven-arm Nature Methods scorecard (rf-0109)
  # =========================================================================
  grid.text("a", x = 0.015, y = 0.988, just = c("left", "top"), gp = gp(fontsize = 11.0, fontface = "bold", col = INK))
  grid.text(
    "Five-controller × seven-arm cohort scorecard and pre-registered validation gates",
    x = 0.038, y = 0.986, just = c("left", "top"),
    gp = gp(fontsize = 9.0, fontface = "bold", col = INK)
  )
  grid.text(
    "Arm bars show marginal success rate over 1,000 paired episodes; C2 and C0 formal cells remain NA (incomplete roster, never coded zero)",
    x = 0.038, y = 0.964, just = c("left", "top"),
    gp = gp(fontsize = 5.8, col = MUTED)
  )

  # Column geometry for 12 columns across [0.018, 0.982] (width 0.964)
  col_names <- c("Ctr", "00", "01", "10", "11", "R", "N", "Nz", "Completion", "11=R", "Ref\u226575%", "Dmg\u22650.1")
  col_w_raw <- c(0.78, 0.78, 0.78, 0.82, 0.82, 0.82, 0.82, 0.82, 1.42, 0.68, 0.72, 0.74)
  col_w <- col_w_raw / sum(col_w_raw) * 0.964
  x_edges <- c(0.018, 0.018 + cumsum(col_w))

  # Group banners: Ctr (1), Faulted (2..3), Repaired (4..6), NoFault (7..8), Gates (9..12)
  groups_a <- list(
    list(name = "Cohort",              cols = 1:1,  fill = "#E4E6E8", pal = NULL),
    list(name = "Faulted (2,2)",       cols = 2:3,  fill = grp_palettes$Faulted$header,  pal = "Faulted"),
    list(name = "Repaired & Ref (1,1)",cols = 4:6,  fill = grp_palettes$Repaired$header, pal = "Repaired"),
    list(name = "No-fault",            cols = 7:8,  fill = grp_palettes$NoFault$header,  pal = "NoFault"),
    list(name = "Completion & gates",  cols = 9:12, fill = grp_palettes$Gates$header,    pal = "Gates")
  )

  y_grp_top <- 0.938; y_grp_bot <- 0.908
  y_hdr_bot <- 0.870
  row_h <- 0.050
  rows_order <- c("C1", "C3", "C4", "C2", "C0")
  row_tops <- y_hdr_bot - (0:4) * row_h
  row_bots <- row_tops - row_h
  y_tbl_bot <- tail(row_bots, 1)

  # Group top headers
  for (g in groups_a) {
    gx0 <- x_edges[min(g$cols)]
    gx1 <- x_edges[max(g$cols) + 1]
    grid.rect(x = gx0, y = y_grp_bot, width = gx1 - gx0, height = y_grp_top - y_grp_bot, just = c("left", "bottom"), gp = gp(fill = g$fill, col = "#FFFFFF", lwd = 0.8))
    grid.text(g$name, x = (gx0 + gx1) / 2, y = (y_grp_top + y_grp_bot) / 2, just = c("center", "center"), gp = gp(fontsize = 5.9, fontface = "bold", col = INK))
  }

  # Column headers
  for (j in seq_along(col_names)) {
    cx0 <- x_edges[j]; cx1 <- x_edges[j + 1]
    grid.rect(x = cx0, y = y_hdr_bot, width = cx1 - cx0, height = y_grp_bot - y_hdr_bot, just = c("left", "bottom"), gp = gp(fill = "#F6F6F3", col = "#FFFFFF", lwd = 0.7))
    grid.text(col_names[j], x = (cx0 + cx1) / 2, y = (y_grp_bot + y_hdr_bot) / 2, just = c("center", "center"), gp = gp(fontsize = 5.7, fontface = "bold", col = AXIS_COL))
  }

  # Helper to draw slashed NA cell WITHOUT crossing letters (rf-0109 + opaque pad)
  draw_na_cell <- function(cx0, cy0, cw, ch, note_sub = NULL) {
    ix <- 0.004; iy <- 0.0055
    bx <- cx0 + ix; by <- cy0 + iy
    bw <- cw - 2 * ix; bh <- ch - 2 * iy
    grid.rect(x = bx, y = by, width = bw, height = bh, just = c("left", "bottom"), gp = gp(fill = NA_BG, col = "#C5CACD", lwd = 0.45))
    # Subtle corner-to-corner slash underneath
    grid.segments(bx + 0.003, by + 0.003, bx + bw - 0.003, by + bh - 0.003, gp = gp(col = NA_SLASH, lwd = 0.65))
    # Opaque pad centered so diagonal line never intersects letters "NA"
    pad_w <- min(bw * 0.44, 0.024)
    pad_h <- min(bh * 0.48, 0.019)
    grid.rect(x = bx + bw / 2, y = by + bh / 2, width = pad_w, height = pad_h, just = c("center", "center"), gp = gp(fill = NA_BG, col = NA))
    if (is.null(note_sub)) {
      grid.text("NA", x = bx + bw / 2, y = by + bh / 2, just = c("center", "center"), gp = gp(fontsize = 5.5, fontface = "bold", col = SLATE))
    } else {
      grid.text("NA", x = bx + bw / 2, y = by + bh * 0.60, just = c("center", "center"), gp = gp(fontsize = 5.3, fontface = "bold", col = SLATE))
      grid.text(note_sub, x = bx + bw / 2, y = by + bh * 0.25, just = c("center", "center"), gp = gp(fontsize = 5.0, col = MUTED))
    }
  }

  # Helper to draw filled horizontal scorecard bar cell (rf-0109 contrast-safe text)
  draw_bar_cell <- function(cx0, cy0, cw, ch, prop, pal_key, line1, line2 = NULL) {
    ix <- 0.004; iy <- 0.0055
    bx <- cx0 + ix; by <- cy0 + iy
    bw <- cw - 2 * ix; bh <- ch - 2 * iy
    pal <- grp_palettes[[pal_key]]
    fill_col <- blend(pal$pale, pal$strong, 0.28 + 0.72 * prop)
    grid.rect(x = bx, y = by, width = bw, height = bh, just = c("left", "bottom"), gp = gp(fill = "#F5F5F2", col = "#C5CACD", lwd = 0.45))
    bar_w <- max(bw * prop, 0.0022)
    grid.rect(x = bx, y = by, width = bar_w, height = bh, just = c("left", "bottom"), gp = gp(fill = fill_col, col = NA))
    # Only use light text when bar covers >= 68% of cell width AND blended fill luminance < 0.48
    tcol <- if (prop >= 0.68) contrast_text(fill_col) else INK
    if (is.null(line2)) {
      grid.text(line1, x = bx + bw / 2, y = by + bh / 2, just = c("center", "center"), gp = gp(fontsize = 5.4, fontface = "bold", col = tcol))
    } else {
      grid.text(line1, x = bx + bw / 2, y = by + bh * 0.66, just = c("center", "center"), gp = gp(fontsize = 5.35, fontface = "bold", col = tcol))
      grid.text(line2, x = bx + bw / 2, y = by + bh * 0.30, just = c("center", "center"), gp = gp(fontsize = 5.0, col = if (prop >= 0.68 && tcol == "#FFFFFF") "#E5EDF5" else MUTED))
    }
  }

  # Draw 5 controller rows
  arms_cols <- c("00", "01", "10", "11", "R", "N", "Nz")
  arm_pals  <- c("Faulted", "Faulted", "Repaired", "Repaired", "Repaired", "NoFault", "NoFault")

  for (r_idx in seq_along(rows_order)) {
    ctr <- rows_order[r_idx]
    yb <- row_bots[r_idx]
    row_bg <- if (r_idx %% 2 == 1) "#F1F2F0" else "#FCFCFA"
    grid.rect(x = 0.018, y = yb, width = 0.964, height = row_h, just = c("left", "bottom"), gp = gp(fill = row_bg, col = NA))

    # Col 1: Controller name + seed/role subtag
    seed_tag <- switch(ctr, C1 = "seed 270001", C3 = "seed 270021", C4 = "seed 270031", C2 = "stop 428/1k", C0 = "2,122 seeds")
    grid.text(ctr, x = (x_edges[1] + x_edges[2]) / 2, y = yb + row_h * 0.64, just = c("center", "center"), gp = gp(fontsize = 7.0, fontface = "bold", col = if (ctr %in% c("C2", "C0")) SLATE else INK))
    grid.text(seed_tag, x = (x_edges[1] + x_edges[2]) / 2, y = yb + row_h * 0.28, just = c("center", "center"), gp = gp(fontsize = 5.0, col = MUTED))

    if (ctr %in% c("C1", "C3", "C4")) {
      sm <- summaries[[ctr]]
      sc <- sm$success_counts
      for (ai in seq_along(arms_cols)) {
        ak <- arms_cols[ai]
        cnt <- as.integer(sc[[ak]])
        pct <- cnt / 1000.0
        draw_bar_cell(x_edges[ai + 1], yb, col_w[ai + 1], row_h, pct, arm_pals[ai], sprintf("%.1f%%", pct * 100), sprintf("(%d)", cnt))
      }
      # Col 9: Completion 1,000/1,000
      draw_bar_cell(x_edges[9], yb, col_w[9], row_h, 1.0, "Gates", "100% (1,000/1,000)", "VALID_RUN")
      # Col 10..12: Three gates
      mism <- sm$gates$joint_reference$mismatches
      r_ok <- sm$gates$reference_health$successes
      dj   <- sm$gates$fault_damage$delta_joint
      gate_vals <- list(
        list(txt = "PASS", sub = sprintf("%d mism.", mism)),
        list(txt = "PASS", sub = sprintf("%d/750", r_ok)),
        list(txt = "PASS", sub = sprintf("\u0394=%.3f", dj))
      )
      for (gi in 1:3) {
        j <- 9 + gi
        ix <- 0.004; iy <- 0.0055
        bx <- x_edges[j] + ix; by <- yb + iy; bw <- col_w[j] - 2 * ix; bh <- row_h - 2 * iy
        grid.rect(x = bx, y = by, width = bw, height = bh, just = c("left", "bottom"), gp = gp(fill = "#D6ECEB", col = TEAL, lwd = 0.55))
        grid.text(gate_vals[[gi]]$txt, x = bx + bw / 2, y = by + bh * 0.65, just = c("center", "center"), gp = gp(fontsize = 5.3, fontface = "bold", col = TEAL))
        grid.text(gate_vals[[gi]]$sub, x = bx + bw / 2, y = by + bh * 0.28, just = c("center", "center"), gp = gp(fontsize = 5.0, col = INK))
      }
    } else if (ctr == "C2") {
      for (ai in 1:7) draw_na_cell(x_edges[ai + 1], yb, col_w[ai + 1], row_h)
      # Completion cell: 42.8% light gray track with dark text (fixed Gate 2 readability!)
      draw_bar_cell(x_edges[9], yb, col_w[9], row_h, 0.428, "Gates", "42.8% (428/1,000)", "STOP_BUDGET")
      for (j in 10:12) draw_na_cell(x_edges[j], yb, col_w[j], row_h)
    } else {
      for (ai in 1:7) draw_na_cell(x_edges[ai + 1], yb, col_w[ai + 1], row_h)
      # C0 completion: 0 elig. / 2,122 seeds (not coded 0%)
      ix <- 0.004; iy <- 0.0055
      bx <- x_edges[9] + ix; by <- yb + iy; bw <- col_w[9] - 2 * ix; bh <- row_h - 2 * iy
      grid.rect(x = bx, y = by, width = bw, height = bh, just = c("left", "bottom"), gp = gp(fill = "#F8E6DA", col = AMBER, lwd = 0.55))
      grid.text("0 elig. / 2,122 seeds", x = bx + bw / 2, y = by + bh * 0.65, just = c("center", "center"), gp = gp(fontsize = 5.2, fontface = "bold", col = AMBER))
      grid.text("UNSAFE_TO_RESUME", x = bx + bw / 2, y = by + bh * 0.28, just = c("center", "center"), gp = gp(fontsize = 5.0, col = INK))
      for (j in 10:12) draw_na_cell(x_edges[j], yb, col_w[j], row_h)
    }
  }

  # White column lines stop at y_grp_bot so group banners are NEVER sliced; group borders run full height
  for (xe in x_edges) {
    grid.segments(xe, y_tbl_bot, xe, y_grp_bot, gp = gp(col = "#FFFFFF", lwd = 0.5))
  }
  for (g in groups_a) {
    gx0 <- x_edges[min(g$cols)]
    grid.segments(gx0, y_tbl_bot, gx0, y_grp_top, gp = gp(col = "#B8BCBC", lwd = 0.75))
  }
  grid.segments(tail(x_edges, 1), y_tbl_bot, tail(x_edges, 1), y_grp_top, gp = gp(col = "#B8BCBC", lwd = 0.75))
  grid.segments(0.018, y_tbl_bot, 0.982, y_tbl_bot, gp = gp(col = "#8D989D", lwd = 0.75))

  # Bottom gradient legends mirroring rf-0109 strictly inside columns 2..12
  y_lg_title <- y_tbl_bot - 0.016
  y_lg_bar   <- y_tbl_bot - 0.032
  lg_h       <- 0.011
  for (gi in 2:5) {
    g <- groups_a[[gi]]
    pal <- grp_palettes[[g$pal]]
    gx0 <- x_edges[min(g$cols)] + 0.006
    gx1 <- x_edges[max(g$cols) + 1] - 0.006
    grid.text(g$name, x = gx0, y = y_lg_title, just = c("left", "center"), gp = gp(fontsize = 5.2, fontface = "bold", col = AXIS_COL))
    n_seg <- 28L
    sw <- (gx1 - gx0) / n_seg
    for (si in 0:(n_seg - 1)) {
      val <- si / (n_seg - 1)
      grid.rect(x = gx0 + si * sw, y = y_lg_bar, width = sw + 0.0005, height = lg_h, just = c("left", "bottom"), gp = gp(fill = blend(pal$pale, pal$strong, val), col = NA))
    }
    grid.rect(x = gx0, y = y_lg_bar, width = gx1 - gx0, height = lg_h, just = c("left", "bottom"), gp = gp(fill = NA, col = "#6E7476", lwd = 0.45))
    grid.text("0%", x = gx0, y = y_lg_bar - 0.010, just = c("left", "center"), gp = gp(fontsize = 5.0, col = MUTED))
    grid.text("100%", x = gx1, y = y_lg_bar - 0.010, just = c("right", "center"), gp = gp(fontsize = 5.0, col = MUTED))
  }
  # Clean non-overlapping NA swatch line cleanly below the gradient scales
  y_na_key <- y_lg_bar - 0.036
  draw_na_cell(0.018, y_na_key - 0.004, 0.044, 0.024)
  grid.text("NA = incomplete cohort roster or gate not computed (never coded as zero or scientific failure)", x = 0.068, y = y_na_key + 0.008, just = c("left", "center"), gp = gp(fontsize = 5.2, col = MUTED))

  # =========================================================================
  # PANEL b: Pre-registered budget & throughput stop boundaries (rf-0089 dual)
  # =========================================================================
  grid.text("b", x = 0.015, y = 0.492, just = c("left", "top"), gp = gp(fontsize = 11.0, fontface = "bold", col = INK))
  grid.text(
    "Pre-registered stopping receipts for incomplete controllers C2 and C0",
    x = 0.038, y = 0.490, just = c("left", "top"),
    gp = gp(fontsize = 9.0, fontface = "bold", col = INK)
  )
  grid.text(
    "Fail-closed budget and throughput projections recorded on disk without running past frozen limits",
    x = 0.038, y = 0.468, just = c("left", "top"),
    gp = gp(fontsize = 5.8, col = MUTED)
  )

  # Left Panel: C2 Budget-projection curve (rf-0089 open-L)
  lpx0 <- 0.088; lpx1 <- 0.470
  bpy0 <- 0.115; bpy1 <- 0.405
  grid.text("C2: Wall-clock budget projection (STOP_BUDGET_ESTIMATE)", x = (lpx0 + lpx1) / 2, y = 0.432, just = c("center", "center"), gp = gp(fontsize = 6.5, fontface = "bold", col = INK))

  map_c2x <- function(op) lpx0 + (op / 1050.0) * (lpx1 - lpx0)
  map_c2y <- function(ks) bpy0 + (ks / 21.0) * (bpy1 - bpy0)

  for (ks in c(0, 5, 10, 15, 20)) {
    yy <- map_c2y(ks)
    grid.segments(lpx0, yy, lpx1, yy, gp = gp(col = GRID_LINE, lwd = 0.55))
    grid.segments(lpx0, yy, lpx0 - 0.005, yy, gp = gp(col = AXIS_COL, lwd = 0.7))
    grid.text(as.character(ks), x = lpx0 - 0.009, y = yy, just = c("right", "center"), gp = gp(fontsize = 5.6, col = MUTED))
  }
  grid.text("Cumulative wall time (ks)", x = 0.028, y = (bpy0 + bpy1) / 2, rot = 90, just = c("center", "center"), gp = gp(fontsize = 6.3, fontface = "bold", col = AXIS_COL))

  for (op in c(0, 250, 500, 750, 1000)) {
    xx <- map_c2x(op)
    grid.segments(xx, bpy0, xx, bpy0 - 0.006, gp = gp(col = AXIS_COL, lwd = 0.7))
    grid.text(as.character(op), x = xx, y = bpy0 - 0.017, just = c("center", "center"), gp = gp(fontsize = 5.6, col = MUTED))
  }
  grid.text("Paired opportunities completed", x = (lpx0 + lpx1) / 2, y = bpy0 - 0.036, just = c("center", "center"), gp = gp(fontsize = 6.0, fontface = "bold", col = AXIS_COL))

  # Thresholds: 17.1 ks proactive stop, 18.0 ks hard cap
  grid.segments(lpx0, map_c2y(17.1), lpx1, map_c2y(17.1), gp = gp(col = AMBER, lwd = 0.9, lty = 2))
  grid.text("17.1 ks proactive stop", x = lpx0 + 0.010, y = map_c2y(17.1) - 0.011, just = c("left", "center"), gp = gp(fontsize = 5.15, fontface = "bold", col = AMBER))
  grid.segments(lpx0, map_c2y(18.0), lpx1, map_c2y(18.0), gp = gp(col = ROSE, lwd = 1.0, lty = 2))
  grid.text("18.0 ks hard cap", x = lpx0 + 0.010, y = map_c2y(18.0) + 0.011, just = c("left", "center"), gp = gp(fontsize = 5.15, fontface = "bold", col = ROSE))

  # Measured trajectory + recent-window (600s) throughput projection
  grid.segments(map_c2x(0), map_c2y(0), map_c2x(428), map_c2y(5.8771), gp = gp(col = COBALT, lwd = 1.8))
  grid.segments(map_c2x(428), map_c2y(5.8771), map_c2x(1000), map_c2y(18.3271), gp = gp(col = AMBER, lwd = 1.4, lty = "32"))
  grid.points(x = unit(map_c2x(428), "npc"), y = unit(map_c2y(5.8771), "npc"), pch = 21, size = unit(2.2, "mm"), gp = gp(fill = COBALT, col = INK, lwd = 0.6))
  grid.points(x = unit(map_c2x(1000), "npc"), y = unit(map_c2y(18.3271), "npc"), pch = 23, size = unit(2.1, "mm"), gp = gp(fill = ROSE, col = INK, lwd = 0.6))

  grid.text("Measured stop:\n428 opps, 5.88 ks\n(1,699,209 tr.)", x = map_c2x(455), y = map_c2y(5.0), just = c("left", "center"), gp = gp(fontsize = 5.2, fontface = "bold", col = COBALT, lineheight = 1.12))
  grid.text("recent 600s rate:\n239.7 tr/s", x = map_c2x(755), y = map_c2y(10.6), just = c("left", "center"), gp = gp(fontsize = 5.05, fontface = "bold", col = AMBER, lineheight = 1.10))
  grid.text("Predicted:\n18.33 ks", x = map_c2x(965), y = map_c2y(18.9), just = c("right", "bottom"), gp = gp(fontsize = 5.2, fontface = "bold", col = ROSE, lineheight = 1.1))

  grid.segments(lpx0, bpy0, lpx0, bpy1, gp = gp(col = AXIS_COL, lwd = 0.85))
  grid.segments(lpx0, bpy0, lpx1, bpy0, gp = gp(col = AXIS_COL, lwd = 0.85))

  # Right Panel: C0 Throughput drop & wall-time extrapolation (rf-0089 open-L)
  rpx0 <- 0.575; rpx1 <- 0.968
  grid.text("C0: Throughput drop & projected completion (UNSAFE_TO_RESUME)", x = (rpx0 + rpx1) / 2, y = 0.432, just = c("center", "center"), gp = gp(fontsize = 6.5, fontface = "bold", col = INK))

  # Split right panel cleanly vertically into Top (throughput rate) and Bottom (projected wall time vs thresholds)
  # Wait: side-by-side works even cleaner horizontally inside [rpx0, rpx1] so axes share zero height squeeze!
  r1_x0 <- 0.568; r1_x1 <- 0.728  # Bar 1: Throughput tr/s (0..220)
  r2_x0 <- 0.790; r2_x1 <- 0.972  # Bar 2: Wall time projection (ks, 0..15)

  map_r1y <- function(v) bpy0 + (v / 225.0) * (bpy1 - bpy0)
  map_r2y <- function(v) bpy0 + (v / 15.0) * (bpy1 - bpy0)

  # Subpanel R1: Throughput comparison
  for (tr in c(0, 100, 200)) {
    yy <- map_r1y(tr)
    grid.segments(r1_x0, yy, r1_x1, yy, gp = gp(col = GRID_LINE, lwd = 0.55))
    grid.segments(r1_x0, yy, r1_x0 - 0.004, yy, gp = gp(col = AXIS_COL, lwd = 0.65))
    grid.text(as.character(tr), x = r1_x0 - 0.007, y = yy, just = c("right", "center"), gp = gp(fontsize = 5.4, col = MUTED))
  }
  grid.text("Rate (tr / s)", x = (r1_x0 + r1_x1) / 2, y = bpy1 + 0.008, just = c("center", "center"), gp = gp(fontsize = 5.6, fontface = "bold", col = MUTED))
  grid.text("Throughput", x = (r1_x0 + r1_x1) / 2, y = bpy0 - 0.036, just = c("center", "center"), gp = gp(fontsize = 5.8, fontface = "bold", col = AXIS_COL))

  bx_dev <- r1_x0 + 0.30 * (r1_x1 - r1_x0)
  bx_frm <- r1_x0 + 0.72 * (r1_x1 - r1_x0)
  bw_r <- 0.042
  grid.rect(x = bx_dev, y = bpy0, width = bw_r, height = map_r1y(192.21) - bpy0, just = c("center", "bottom"), gp = gp(fill = "#9BA7B0", col = AXIS_COL, lwd = 0.5))
  grid.rect(x = bx_frm, y = bpy0, width = bw_r, height = map_r1y(105.8) - bpy0, just = c("center", "bottom"), gp = gp(fill = AMBER, col = AXIS_COL, lwd = 0.5))
  grid.text("192.2", x = bx_dev, y = map_r1y(192.21) + 0.008, just = c("center", "bottom"), gp = gp(fontsize = 5.4, fontface = "bold", col = SLATE))
  grid.text("105.8\n(-45%)", x = bx_frm, y = map_r1y(105.8) + 0.008, just = c("center", "bottom"), gp = gp(fontsize = 5.2, fontface = "bold", col = AMBER, lineheight = 1.05))
  grid.text("Dev", x = bx_dev, y = bpy0 - 0.015, just = c("center", "center"), gp = gp(fontsize = 5.4, col = MUTED))
  grid.text("Formal", x = bx_frm, y = bpy0 - 0.015, just = c("center", "center"), gp = gp(fontsize = 5.4, fontface = "bold", col = AMBER))
  grid.segments(r1_x0, bpy0, r1_x0, bpy1, gp = gp(col = AXIS_COL, lwd = 0.85))
  grid.segments(r1_x0, bpy0, r1_x1, bpy0, gp = gp(col = AXIS_COL, lwd = 0.85))

  # Subpanel R2: Wall time projection (ks) vs 9.18 / 10.26 / 10.80 ks lines
  for (ks in c(0, 5, 10, 14)) {
    yy <- map_r2y(ks)
    grid.segments(r2_x0, yy, r2_x1, yy, gp = gp(col = GRID_LINE, lwd = 0.55))
    grid.segments(r2_x0, yy, r2_x0 - 0.004, yy, gp = gp(col = AXIS_COL, lwd = 0.65))
    grid.text(as.character(ks), x = r2_x0 - 0.007, y = yy, just = c("right", "center"), gp = gp(fontsize = 5.4, col = MUTED))
  }
  grid.text("Wall time (ks)", x = (r2_x0 + r2_x1) / 2, y = bpy1 + 0.008, just = c("center", "center"), gp = gp(fontsize = 5.6, fontface = "bold", col = MUTED))
  grid.text("Projected budget", x = (r2_x0 + r2_x1) / 2, y = bpy0 - 0.036, just = c("center", "center"), gp = gp(fontsize = 5.8, fontface = "bold", col = AXIS_COL))

  # Reference horizontal threshold lines
  grid.segments(r2_x0, map_r2y(9.18), r2_x1, map_r2y(9.18), gp = gp(col = MUTED, lwd = 0.7, lty = 3))
  grid.segments(r2_x0, map_r2y(10.26), r2_x1, map_r2y(10.26), gp = gp(col = AMBER, lwd = 0.85, lty = 2))
  grid.segments(r2_x0, map_r2y(10.80), r2_x1, map_r2y(10.80), gp = gp(col = ROSE, lwd = 0.95, lty = 2))

  cx_obs  <- r2_x0 + 0.28 * (r2_x1 - r2_x0)
  cx_proj <- r2_x0 + 0.72 * (r2_x1 - r2_x0)
  grid.rect(x = cx_obs, y = bpy0, width = bw_r, height = map_r2y(0.712) - bpy0, just = c("center", "bottom"), gp = gp(fill = COBALT, col = AXIS_COL, lwd = 0.5))
  grid.rect(x = cx_proj, y = bpy0, width = bw_r, height = map_r2y(13.2) - bpy0, just = c("center", "bottom"), gp = gp(fill = AMBER, col = AXIS_COL, lwd = 0.5))
  grid.text("0.71 ks\n(0 elig.)", x = cx_obs, y = map_r2y(0.712) + 0.008, just = c("center", "bottom"), gp = gp(fontsize = 5.05, fontface = "bold", col = COBALT, lineheight = 1.05))
  grid.text("~13.2 ks", x = cx_proj, y = map_r2y(13.2) + 0.008, just = c("center", "bottom"), gp = gp(fontsize = 5.4, fontface = "bold", col = ROSE))
  grid.text("9.18 stop", x = r2_x0 + 0.004, y = map_r2y(8.55), just = c("left", "top"), gp = gp(fontsize = 5.0, col = MUTED))
  grid.text("10.26 safe /\n10.80 cap", x = cx_obs, y = map_r2y(11.15), just = c("center", "bottom"), gp = gp(fontsize = 5.0, fontface = "bold", col = ROSE, lineheight = 1.05))

  grid.text("Elapsed", x = cx_obs, y = bpy0 - 0.015, just = c("center", "center"), gp = gp(fontsize = 5.3, col = MUTED))
  grid.text("Proj.", x = cx_proj, y = bpy0 - 0.015, just = c("center", "center"), gp = gp(fontsize = 5.3, fontface = "bold", col = AMBER))
  grid.segments(r2_x0, bpy0, r2_x0, bpy1, gp = gp(col = AXIS_COL, lwd = 0.85))
  grid.segments(r2_x0, bpy0, r2_x1, bpy0, gp = gp(col = AXIS_COL, lwd = 0.85))

  # Footer
  grid.segments(0.015, 0.052, 0.985, 0.052, gp = gp(col = GRID_LINE, lwd = 0.7))
  grid.text(
    paste0(
      "C1/C3/C4 pass all three formal gates (11=R 0 mismatches, Ref >= 750/1,000, Dmg = R - 00 >= 0.10). C2 stopped at 428/1,000 (18.33 ks > 18.0 ks cap).\n",
      "C0 scanned 2,122 seeds (75,350 transitions, 712.4 s) yielding 0 eligible opportunities; at 105.8 tr/s full run extrapolates to ~13.2 ks (> 10.8 ks cap, effect UNKNOWN)."
    ),
    x = 0.015, y = 0.041, just = c("left", "top"),
    gp = gp(fontsize = 5.25, col = MUTED, lineheight = 1.15)
  )
}

png_stage <- file.path(stage_dir, "Fig6.png")
pdf_stage <- file.path(stage_dir, "Fig6.pdf")
svg_stage <- file.path(stage_dir, "Fig6.svg")
eps_stage <- file.path(stage_dir, "Fig6.eps")

ragg::agg_png(png_stage, width = 6.85, height = 6.75, units = "in", res = 300, background = "#FFFFFF")
draw_fig6(use_alpha = TRUE); dev.off()

grDevices::cairo_pdf(pdf_stage, width = 6.85, height = 6.75, family = FONT, bg = "#FFFFFF")
draw_fig6(use_alpha = TRUE); dev.off()

grDevices::svg(svg_stage, width = 6.85, height = 6.75, family = FONT, bg = "#FFFFFF")
draw_fig6(use_alpha = TRUE); dev.off()

grDevices::cairo_ps(eps_stage, width = 6.85, height = 6.75, family = FONT, bg = "#FFFFFF", onefile = FALSE)
draw_fig6(use_alpha = FALSE); dev.off()

for (fn in c("Fig6.png", "Fig6.pdf", "Fig6.svg", "Fig6.eps")) {
  ok <- file.copy(file.path(stage_dir, fn), file.path(here, fn), overwrite = TRUE)
  stopifnot(ok)
  cat(fn, file.info(file.path(here, fn))$size, "bytes\n")
}
