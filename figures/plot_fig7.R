#!/usr/bin/env Rscript
# Main Fig. 7: Natural-Toggle observability Sankey flow (rf-0017 clone),
# per-controller non-target Toggle heterogeneity (rf-0089),
# and geometric 8-row second-carrier admission matrix (rf-0109 icon grammar).

suppressPackageStartupMessages({
  library(grid)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
here <- if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg[1]), winslash = "/", mustWork = FALSE)) else getwd()
repo_root <- normalizePath(file.path(here, ".."), winslash = "/", mustWork = TRUE)
stage_dir <- Sys.getenv("V4_FIG_STAGE", unset = file.path(tempdir(), "v4_fig7"))
dir.create(stage_dir, recursive = TRUE, showWarnings = FALSE)

p1_path <- normalizePath(file.path(repo_root, "data", "derived", "figure_inputs", "diagnostics", "P1", "NATURAL_EVENT_OBSERVABILITY.json"), winslash = "/", mustWork = TRUE)
p3_path <- normalizePath(file.path(repo_root, "data", "derived", "figure_inputs", "diagnostics", "P3", "AGENT_STATE_MAPPING_MATRIX_REVISED.csv"), winslash = "/", mustWork = TRUE)

p1 <- jsonlite::fromJSON(p1_path, simplifyVector = TRUE)
p3 <- read.csv(p3_path, stringsAsFactors = FALSE, check.names = FALSE)

# Hard assertions on P1 totals (zero 1,406; exact 1,413 reconciliation)
cs <- p1$cross_controller_sums
stopifnot(cs$trace_rows == 266602L)
stopifnot(cs$executed_toggle_rows == 173904L)
stopifnot(cs$neither_action == 92698L)
obs_tot <- p1$controllers$C1$reconciliation$executed_with_obs +
           p1$controllers$C3$reconciliation$executed_with_obs +
           p1$controllers$C4$reconciliation$executed_with_obs
noobs_tot <- p1$controllers$C1$reconciliation$executed_without_obs +
             p1$controllers$C3$reconciliation$executed_without_obs +
             p1$controllers$C4$reconciliation$executed_without_obs
stopifnot(obs_tot == 5142L, noobs_tot == 168762L)
fc <- cs$executed_toggle_front_class
non_curr <- fc$front_is_completed_stage_door + fc$front_is_future_stage_door +
            fc$front_is_task_distractor_door + fc$front_is_not_a_closed_door
stopifnot(fc$front_is_current_target_door == 3729L, non_curr == 1413L)
stopifnot(fc$front_is_completed_stage_door == 50L, fc$front_is_future_stage_door == 119L,
          fc$front_is_task_distractor_door == 537L, fc$front_is_not_a_closed_door == 707L)

# Hard assertions on P3 matrix (8 rows in exact top-to-bottom order)
stopifnot(nrow(p3) == 8L)
stopifnot(p3$candidate_id[1] == "ThreeStageOpenDoors_current_V4")
stopifnot(p3$candidate_id[8] == "recurrent_rl_family_pobax_craftax_memorygym")
stopifnot(p3$verdict[1] == "REFERENCE_CARRIER", p3$verdict[8] == "OUT_OF_SCOPE_NOT_AUDITED")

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
TEAL      <- "#167C80"
AMBER     <- "#C96A29"
ROSE      <- "#B84A5A"
SLATE     <- "#637381"
SLATE_LT  <- "#CBD5E1"
SLATE_MD  <- "#9BA7B0"

bezier <- function(p0, p1, p2, p3, t) {
  (1 - t)^3 * p0 + 3 * (1 - t)^2 * t * p1 + 3 * (1 - t) * t^2 * p2 + t^3 * p3
}

draw_ribbon_sankey <- function(x0, x1, y0_pair, y1_pair, fill_col, use_alpha = TRUE) {
  t <- seq(0, 1, length.out = 40)
  cx <- (x1 - x0) * 0.44
  xb <- bezier(x0, x0 + cx, x1 - cx, x1, t)
  yb_lo <- bezier(y0_pair[1], y0_pair[1], y1_pair[1], y1_pair[1], t)
  yb_hi <- bezier(y0_pair[2], y0_pair[2], y1_pair[2], y1_pair[2], t)
  grid.polygon(x = c(xb, rev(xb)), y = c(yb_lo, rev(yb_hi)), gp = gp(fill = col_a(fill_col, 0.30, use_alpha), col = NA))
}

draw_fig7 <- function(use_alpha = TRUE) {
  grid.newpage()
  grid.rect(gp = gp(fill = "#FFFFFF", col = NA))

  # =========================================================================
  # PANEL a: Natural-Toggle observability Sankey flow (rf-0017 clone)
  # =========================================================================
  grid.text("a", x = 0.015, y = 0.990, just = c("left", "top"), gp = gp(fontsize = 11.0, fontface = "bold", col = INK))
  grid.text(
    "Natural-Toggle observability flow across 266,602 no-fault N-arm steps",
    x = 0.038, y = 0.988, just = c("left", "top"),
    gp = gp(fontsize = 8.9, fontface = "bold", col = INK)
  )
  grid.text(
    "Accounting flow summing C1, C3 and C4 (not a pooled natural rate); 3.0% observed stream expanded vertically for legibility",
    x = 0.038, y = 0.968, just = c("left", "top"),
    gp = gp(fontsize = 5.7, col = MUTED)
  )

  # 5 Sankey columns inside [0.080, 0.855] x [0.648, 0.922]
  sx <- c(0.082, 0.278, 0.478, 0.678, 0.855)
  nw <- 0.018
  y_s0 <- 0.652; y_s1 <- 0.916
  H <- y_s1 - y_s0

  # Stage titles
  st_titles <- c("All N steps\n(n=266,602)", "Executed action\n(Toggle vs other)", "Pre-action obs.\n(missing vs retained)", "Front-cell class\n(5,142 observed)", "Ledger miswrites\n& status")
  for (i in 1:5) {
    grid.text(st_titles[i], x = sx[i], y = 0.941, just = c("center", "center"), gp = gp(fontsize = 5.4, fontface = "bold", col = AXIS_COL, lineheight = 1.05))
  }

  # Compute exact display heights (applying clean visibility floor so 3.0% sub-flows fan out clearly!)
  # Col 1: Total 266,602 [y_s0 .. y_s1]
  c1_tot <- c(y_s0, y_s1)

  # Col 2: Non-Toggle (34.8% = top? Or bottom so active Toggle sits together neatly? Top Non-Toggle keeps active stream continuous below, or bottom Non-Toggle -> let's put Executed Toggle TOP so Missing obs goes top & Retained obs steps cleanly down into Subclasses!)
  # Actually putting Missing/Non-Toggle at TOP and active observed path stepping cleanly at BOTTOM mirrors rf-0017! Let's check:
  # Col 2: Non-Toggle bottom (0.348 * (H-0.016)), Toggle top (0.652 * (H-0.016))
  gap2 <- 0.018; av2 <- H - gap2
  h2_non <- 0.348 * av2; h2_tog <- 0.652 * av2
  c2_non <- c(y_s0, y_s0 + h2_non)
  c2_tog <- c(y_s0 + h2_non + gap2, y_s1)

  # Col 3: From c2_tog -> Top = Missing obs (97.0%, visual share ~66%), Bottom = Retained obs (3.0%, visual floor ~34% so Col 4-5 spread nicely!)
  gap3 <- 0.022
  # Place Col 3 anchored neatly across [y_s0 + 0.015, y_s1]
  y3_top <- y_s1; y3_bot <- y_s0 + 0.032
  h3_av <- (y3_top - y3_bot) - gap3
  h3_obs <- 0.36 * h3_av   # expanded visibility floor for 5,142
  h3_mis <- 0.64 * h3_av   # 168,762 (97.0%)
  c3_obs <- c(y3_bot, y3_bot + h3_obs)
  c3_mis <- c(y3_bot + h3_obs + gap3, y3_top)

  # Col 4: From c3_obs (5,142) -> Current target (3,729 = 72.5%) vs Non-current target (1,413 = 27.5%)
  y4_top <- y3_bot + h3_obs + 0.045; y4_bot <- y_s0 + 0.005
  gap4 <- 0.020; h4_av <- (y4_top - y4_bot) - gap4
  h4_cur <- 0.62 * h4_av   # 3,729 (72.5%)
  h4_non <- 0.38 * h4_av   # 1,413 (27.5%)
  c4_non <- c(y4_bot, y4_bot + h4_non)
  c4_cur <- c(y4_bot + h4_non + gap4, y4_top)

  # Col 5: Terminal Ledger effects -> Valid advances (3,729) vs Ledger miswrites (0)
  c5_mis <- c(y4_bot + 0.010, y4_bot + 0.020) # minimal visible hairline for exact 0 count
  c5_val <- c(c4_cur[1] + 0.005, c4_cur[2])

  # Draw ribbons (rf-0017 smooth Bezier)
  # Col 1 -> Col 2
  h1_non <- (c1_tot[2] - c1_tot[1]) * 0.348
  draw_ribbon_sankey(sx[1] + nw/2, sx[2] - nw/2, c(c1_tot[1], c1_tot[1] + h1_non), c2_non, SLATE_MD, use_alpha)
  draw_ribbon_sankey(sx[1] + nw/2, sx[2] - nw/2, c(c1_tot[1] + h1_non, c1_tot[2]), c2_tog, TEAL, use_alpha)

  # Col 2 (Toggle) -> Col 3 (Missing & Retained)
  draw_ribbon_sankey(sx[2] + nw/2, sx[3] - nw/2, c(c2_tog[1], c2_tog[1] + 0.014), c3_obs, COBALT, use_alpha)
  draw_ribbon_sankey(sx[2] + nw/2, sx[3] - nw/2, c(c2_tog[1] + 0.014, c2_tog[2]), c3_mis, SLATE_LT, use_alpha)

  # Col 3 (Retained 5,142) -> Col 4 (Current 3,729 & Non-current 1,413)
  h3_non_split <- (c3_obs[2] - c3_obs[1]) * 0.275
  draw_ribbon_sankey(sx[3] + nw/2, sx[4] - nw/2, c(c3_obs[1], c3_obs[1] + h3_non_split), c4_non, AMBER, use_alpha)
  draw_ribbon_sankey(sx[3] + nw/2, sx[4] - nw/2, c(c3_obs[1] + h3_non_split, c3_obs[2]), c4_cur, TEAL, use_alpha)

  # Col 4 -> Col 5
  draw_ribbon_sankey(sx[4] + nw/2, sx[5] - nw/2, c4_cur, c5_val, TEAL, use_alpha)
  # Non-current 1,413 -> 0 miswrites (subtle thin connector showing ZERO error transition)
  grid.segments(sx[4] + nw/2, mean(c4_non), sx[5] - nw/2, mean(c5_mis), gp = gp(col = ROSE, lwd = 0.9, lty = 2))

  # Draw vertical node bars
  nodes <- list(
    list(x = sx[1], y = c1_tot, col = COBALT, lbl = "266,602\ntrace steps\n(C1+C3+C4)", side = "left"),
    list(x = sx[2], y = c2_tog, col = TEAL,   lbl = "173,904 (65.2%)\nExecuted Toggle", side = "right"),
    list(x = sx[2], y = c2_non, col = SLATE_MD,lbl = "92,698 (34.8%)\nNon-Toggle actions", side = "right"),
    list(x = sx[3], y = c3_mis, col = SLATE_LT,lbl = "168,762 (97.0%)\nMissing pre-action\nobservation", side = "right"),
    list(x = sx[3], y = c3_obs, col = COBALT, lbl = "5,142 (3.0%)\nRetained pre-action obs.", side = "right_top"),
    list(x = sx[4], y = c4_cur, col = TEAL,   lbl = "3,729 (72.5%)\nCurrent-target door", side = "right_hi"),
    list(x = sx[4], y = c4_non, col = AMBER,  lbl = "1,413 (27.5%)\nNon-current-target\n(707 not-closed, 537 distr.,\n119 future, 50 compl.)", side = "right_lo"),
    list(x = sx[5], y = c5_val, col = TEAL,   lbl = "3,729\nValid stage\nadvances\n(100%)", side = "right"),
    list(x = sx[5], y = c5_mis, col = ROSE,   lbl = "0 miswrites\nNO_GO:\nnatural rate\nUNKNOWN", side = "right_alert")
  )
  for (nd in nodes) {
    is_zero <- identical(nd$y, c5_mis)
    grid.rect(
      x = nd$x - nw/2, y = nd$y[1], width = nw, height = nd$y[2] - nd$y[1],
      just = c("left", "bottom"),
      gp = gp(fill = if (is_zero) "#FFFFFF" else nd$col, col = if (is_zero) ROSE else "#FFFFFF", lwd = if (is_zero) 1.0 else 0.7)
    )
  }

  # Carefully place collision-free leader labels (rf-0017 style, never colliding with ribbons!)
  grid.text("266,602\ntotal\nN-arm\nsteps", x = sx[1] - nw/2 - 0.006, y = mean(c1_tot), just = c("right", "center"), gp = gp(fontsize = 5.3, fontface = "bold", col = INK, lineheight = 1.1))
  grid.text("173,904 (65.2%)\nExecuted Toggle", x = sx[2] + nw/2 + 0.006, y = c2_tog[2] - 0.025, just = c("left", "center"), gp = gp(fontsize = 5.2, fontface = "bold", col = TEAL, lineheight = 1.08))
  grid.text("92,698 (34.8%)\nNon-Toggle", x = sx[2] + nw/2 + 0.006, y = mean(c2_non), just = c("left", "center"), gp = gp(fontsize = 5.15, col = MUTED, lineheight = 1.08))

  grid.text("168,762 (97.0%)\nMissing pre-action\nobservation", x = sx[3] + nw/2 + 0.006, y = mean(c3_mis) + 0.025, just = c("left", "center"), gp = gp(fontsize = 5.2, fontface = "bold", col = MUTED, lineheight = 1.08))
  grid.text("5,142 (3.0%)\nRetained obs.", x = sx[3] - nw/2 - 0.006, y = mean(c3_obs) - 0.005, just = c("right", "center"), gp = gp(fontsize = 5.2, fontface = "bold", col = COBALT, lineheight = 1.08))

  grid.text("3,729 (72.5%)\nCurrent-target door", x = sx[4] - nw/2 - 0.006, y = mean(c4_cur) + 0.015, just = c("right", "center"), gp = gp(fontsize = 5.15, fontface = "bold", col = TEAL, lineheight = 1.08))
  grid.text("1,413 (27.5%)\nNon-current-target\n707 not-closed | 537 distractor\n119 future | 50 completed", x = sx[4] - nw/2 - 0.006, y = mean(c4_non) - 0.008, just = c("right", "center"), gp = gp(fontsize = 5.05, fontface = "bold", col = AMBER, lineheight = 1.08))

  grid.text("3,729\nValid stage\nadvances\n(100%)", x = sx[5] + nw/2 + 0.006, y = mean(c5_val), just = c("left", "center"), gp = gp(fontsize = 5.2, fontface = "bold", col = TEAL, lineheight = 1.08))
  # Highlight terminal NO_GO callout box cleanly at bottom right of Sankey
  grid.rect(x = sx[5] + nw/2 + 0.006, y = c5_mis[1] - 0.002, width = 0.115, height = 0.068, just = c("left", "bottom"), gp = gp(fill = "#F7E2E5", col = ROSE, lwd = 0.65))
  grid.text("0 ledger miswrites\nNO_GO:\nnatural fault rate\nUNKNOWN", x = sx[5] + nw/2 + 0.063, y = c5_mis[1] + 0.032, just = c("center", "center"), gp = gp(fontsize = 5.05, fontface = "bold", col = ROSE, lineheight = 1.08))

  # =========================================================================
  # PANEL b: Per-controller non-current Toggle heterogeneity (rf-0089)
  # =========================================================================
  grid.text("b", x = 0.015, y = 0.618, just = c("left", "top"), gp = gp(fontsize = 11.0, fontface = "bold", col = INK))
  grid.text(
    "Per-controller heterogeneity in non-current-target Toggles (N arm, n = 1,413 classified events)",
    x = 0.038, y = 0.616, just = c("left", "top"),
    gp = gp(fontsize = 8.9, fontface = "bold", col = INK)
  )
  grid.text(
    "Controllers diverge sharply in total non-current count, observation retention (11.2% / 2.7% / 1.4%) and subtype mix",
    x = 0.038, y = 0.596, just = c("left", "top"),
    gp = gp(fontsize = 5.7, col = MUTED)
  )

  ctrs <- c("C1", "C3", "C4")
  b_rows_y <- c(0.542, 0.502, 0.462)
  b_h <- 0.024
  yb_ax <- 0.440

  # Left subpanel: Total non-current counts (horizontal bar, 0..1,250)
  bl0 <- 0.125; bl1 <- 0.445
  grid.text("Non-current count (obs. % of Toggles)", x = (bl0 + bl1) / 2, y = 0.570, just = c("center", "center"), gp = gp(fontsize = 5.9, fontface = "bold", col = AXIS_COL))
  map_bl <- function(v) bl0 + (v / 1280.0) * (bl1 - bl0)
  for (vt in c(0, 400, 800, 1200)) {
    xx <- map_bl(vt)
    grid.segments(xx, yb_ax, xx, 0.560, gp = gp(col = GRID_LINE, lwd = 0.5))
    grid.segments(xx, yb_ax, xx, yb_ax - 0.004, gp = gp(col = AXIS_COL, lwd = 0.65))
    grid.text(as.character(vt), x = xx, y = yb_ax - 0.012, just = c("center", "center"), gp = gp(fontsize = 5.2, col = MUTED))
  }
  grid.segments(bl0, yb_ax, bl0, 0.560, gp = gp(col = AXIS_COL, lwd = 0.75))
  grid.segments(bl0, yb_ax, bl1, yb_ax, gp = gp(col = AXIS_COL, lwd = 0.75))

  # Right subpanel: 100% subtype composition within non-current events
  br0 <- 0.510; br1 <- 0.875
  grid.text("Subtype share within controller non-current events", x = (br0 + br1) / 2, y = 0.570, just = c("center", "center"), gp = gp(fontsize = 5.9, fontface = "bold", col = AXIS_COL))
  map_br <- function(p) br0 + (p / 100.0) * (br1 - br0)
  for (vt in c(0, 25, 50, 75, 100)) {
    xx <- map_br(vt)
    grid.segments(xx, yb_ax, xx, 0.560, gp = gp(col = GRID_LINE, lwd = 0.5))
    grid.segments(xx, yb_ax, xx, yb_ax - 0.004, gp = gp(col = AXIS_COL, lwd = 0.65))
    grid.text(paste0(vt, "%"), x = xx, y = yb_ax - 0.012, just = c("center", "center"), gp = gp(fontsize = 5.2, col = MUTED))
  }
  grid.segments(br0, yb_ax, br0, 0.560, gp = gp(col = AXIS_COL, lwd = 0.75))
  grid.segments(br0, yb_ax, br1, yb_ax, gp = gp(col = AXIS_COL, lwd = 0.75))

  # Subtype colors
  sub_cols <- c(not_closed = "#7B8794", distractor = AMBER, future = COBALT, completed = ROSE)
  sub_lbls <- c(not_closed = "Not closed", distractor = "Distractor", future = "Future stage", completed = "Completed stage")

  b_data <- list(
    C1 = list(tot = 1104L, obs_pct = "11.2%", vals = c(not_closed = 543L, distractor = 537L, future = 24L, completed = 0L),  note = "543 / 537 / 24 / 0"),
    C3 = list(tot = 37L,   obs_pct = "2.7%",  vals = c(not_closed = 2L,   distractor = 0L,   future = 35L, completed = 0L),  note = "2 / 0 / 35 / 0"),
    C4 = list(tot = 272L,  obs_pct = "1.4%",  vals = c(not_closed = 162L, distractor = 0L,   future = 60L, completed = 50L), note = "162 / 0 / 60 / 50")
  )

  for (i in 1:3) {
    ctr <- ctrs[i]
    yy <- b_rows_y[i]
    bd <- b_data[[ctr]]
    grid.text(ctr, x = 0.025, y = yy, just = c("left", "center"), gp = gp(fontsize = 6.8, fontface = "bold", col = INK))
    grid.text(sprintf("(%s obs)", bd$obs_pct), x = 0.118, y = yy, just = c("right", "center"), gp = gp(fontsize = 5.2, col = MUTED))

    # Left bar
    bw <- max(map_bl(bd$tot) - bl0, 0.004)
    grid.rect(x = bl0, y = yy, width = bw, height = b_h, just = c("left", "center"), gp = gp(fill = COBALT, col = "#FFFFFF", lwd = 0.5))
    if (bd$tot > 500) {
      grid.text(format(bd$tot, big.mark = ","), x = bl0 + bw - 0.006, y = yy, just = c("right", "center"), gp = gp(fontsize = 5.4, fontface = "bold", col = "#FFFFFF"))
    } else {
      grid.text(as.character(bd$tot), x = bl0 + bw + 0.006, y = yy, just = c("left", "center"), gp = gp(fontsize = 5.4, fontface = "bold", col = INK))
    }

    # Right 100% stacked bar
    cur_x <- br0
    for (sk in names(sub_cols)) {
      v <- bd$vals[[sk]]
      if (v > 0) {
        sw <- (v / bd$tot) * (br1 - br0)
        grid.rect(x = cur_x, y = yy, width = sw, height = b_h, just = c("left", "center"), gp = gp(fill = sub_cols[[sk]], col = "#FFFFFF", lwd = 0.6))
        if (sw >= 0.042) {
          grid.text(as.character(v), x = cur_x + sw / 2, y = yy, just = c("center", "center"), gp = gp(fontsize = 5.2, fontface = "bold", col = "#FFFFFF"))
        }
        cur_x <- cur_x + sw
      }
    }
    grid.text(bd$note, x = br1 + 0.008, y = yy, just = c("left", "center"), gp = gp(fontsize = 5.05, col = MUTED))
  }
  grid.text("(NC / Dist / Fut / Comp)", x = 0.985, y = 0.570, just = c("right", "center"), gp = gp(fontsize = 5.0, col = MUTED))

  # Subtype legend directly below Panel b axis
  sleg_x <- seq(0.495, 0.840, length.out = 4)
  sleg_y <- yb_ax - 0.025
  for (si in 1:4) {
    sk <- names(sub_cols)[si]
    grid.rect(x = sleg_x[si], y = sleg_y, width = 0.013, height = 0.009, just = c("left", "center"), gp = gp(fill = sub_cols[[sk]], col = INK, lwd = 0.35))
    grid.text(sub_lbls[[sk]], x = sleg_x[si] + 0.017, y = sleg_y, just = c("left", "center"), gp = gp(fontsize = 5.15, col = INK))
  }

  # =========================================================================
  # PANEL c: Second-carrier static admission matrix (rf-0109 geometric icons)
  # =========================================================================
  grid.text("c", x = 0.015, y = 0.396, just = c("left", "top"), gp = gp(fontsize = 11.0, fontface = "bold", col = INK))
  grid.text(
    "Second-carrier static admission matrix across eight candidate task families",
    x = 0.038, y = 0.394, just = c("left", "top"),
    gp = gp(fontsize = 8.9, fontface = "bold", col = INK)
  )
  grid.text(
    "Derived from source inspection and project contracts: 0 of 6 external candidates meet all criteria; row 8 was not audited",
    x = 0.038, y = 0.374, just = c("left", "top"),
    gp = gp(fontsize = 5.7, col = MUTED)
  )

  # 6 columns across 0.964 width: Candidate | Explicit ledger | 3-stage order | Pinned ctr | Non-oracle | Verdict
  cw_c <- c(0.312, 0.132, 0.132, 0.134, 0.134, 0.120)
  cx_c <- c(0.018, 0.018 + cumsum(cw_c))
  y_chdr <- 0.344; row_hc <- 0.0265
  y_crows <- seq(0.318, 0.132, length.out = 8)
  y_crows[8] <- y_crows[7] - row_hc - 0.010

  c_hdrs <- c("Candidate family / task", "Explicit ledger", "3-stage order", "Pinned ctr", "Non-oracle", "Verdict")
  grid.rect(x = 0.018, y = y_chdr, width = 0.964, height = 0.022, just = c("left", "center"), gp = gp(fill = "#EAEEF2", col = NA))
  for (j in 1:6) {
    grid.text(
      c_hdrs[j],
      x = if (j == 1) cx_c[j] + 0.008 else (cx_c[j] + cx_c[j + 1]) / 2,
      y = y_chdr,
      just = if (j == 1) c("left", "center") else c("center", "center"),
      gp = gp(fontsize = 5.3, fontface = "bold", col = AXIS_COL)
    )
  }

  # Vector icon + text cell helper aligned from column left edge cleanly without crossing borders
  draw_status_icon <- function(ix, yc, code, lbl, txt_sz = 4.95) {
    if (code == "YES" || code == "PASS") {
      grid.circle(x = ix, y = yc, r = unit(1.25, "mm"), gp = gp(fill = TEAL, col = TEAL))
      grid.text(lbl, x = ix + 0.010, y = yc, just = c("left", "center"), gp = gp(fontsize = txt_sz, fontface = "bold", col = TEAL))
    } else if (code == "NO") {
      grid.circle(x = ix, y = yc, r = unit(1.25, "mm"), gp = gp(fill = "#FFFFFF", col = AMBER, lwd = 0.95))
      grid.text(lbl, x = ix + 0.010, y = yc, just = c("left", "center"), gp = gp(fontsize = txt_sz, col = AMBER))
    } else if (code == "GAP" || code == "AT_RISK") {
      r_t <- 0.0048
      grid.polygon(x = c(ix, ix + r_t, ix - r_t), y = c(yc + r_t * 1.15, yc - r_t * 0.85, yc - r_t * 0.85), gp = gp(fill = AMBER, col = INK, lwd = 0.35))
      grid.text(lbl, x = ix + 0.010, y = yc, just = c("left", "center"), gp = gp(fontsize = txt_sz, fontface = "bold", col = AMBER))
    } else if (code == "NA_COND") {
      grid.segments(ix - 0.0045, yc, ix + 0.0045, yc, gp = gp(col = SLATE_MD, lwd = 1.2))
      grid.text(lbl, x = ix + 0.010, y = yc, just = c("left", "center"), gp = gp(fontsize = txt_sz, col = MUTED))
    } else if (code == "UNKNOWN") {
      d_x <- 0.0044; d_y <- 0.0058
      grid.polygon(x = c(ix, ix + d_x, ix, ix - d_x), y = c(yc + d_y, yc, yc - d_y, yc), gp = gp(fill = "#FFFFFF", col = SLATE, lwd = 0.85))
      grid.text(lbl, x = ix + 0.010, y = yc, just = c("left", "center"), gp = gp(fontsize = txt_sz - 0.25, col = SLATE))
    } else {
      grid.rect(x = ix, y = yc, width = unit(2.3, "mm"), height = unit(2.3, "mm"), gp = gp(fill = "#FFFFFF", col = SLATE, lwd = 0.8, lty = 2))
      grid.text(lbl, x = ix + 0.010, y = yc, just = c("left", "center"), gp = gp(fontsize = txt_sz - 0.35, col = SLATE))
    }
  }

  # Programmatic mapping directly from AGENT_STATE_MAPPING_MATRIX_REVISED.csv (zero hardcoding of verdicts!)
  name_map <- c(
    ThreeStageOpenDoors_current_V4               = "1. ThreeStageOpenDoors (V4 reference carrier)",
    "BabyAI-OpenDoorsOrderN4-v0"                 = "2. BabyAI OpenDoorsOrderN4",
    "BabyAI-UnlockToUnlock-v0"                   = "3. BabyAI UnlockToUnlock",
    "BabyAI-MoveTwoAcrossS8N9-v0"                = "4. BabyAI MoveTwoAcrossS8N9",
    "BabyAI-BlockedUnlockPickup-v0"              = "5. BabyAI BlockedUnlockPickup",
    ScienceWorld_e8216d6                         = "6. ScienceWorld (commit e8216d6)",
    ALFWorld_text_only                           = "7. ALFWorld (text-only contract)",
    recurrent_rl_family_pobax_craftax_memorygym  = "8. Recurrent RL family (pobax / Craftax / MemoryGym)"
  )
  map_crit_A <- function(cA, v) {
    if (v == "OUT_OF_SCOPE_NOT_AUDITED") return(c("NOT_AUDITED", "NOT_AUDITED"))
    if (cA == "MET") return(c("YES", "YES"))
    if (cA == "NOT_MET") return(c("NO", "NO"))
    if (grepl("^NOT_OBSERVED", cA)) return(c("UNKNOWN", "NOT_OBS."))
    c("UNKNOWN", "UNKNOWN")
  }
  map_crit_3stage <- function(ts, cC, v) {
    if (v == "OUT_OF_SCOPE_NOT_AUDITED") return(c("NOT_AUDITED", "NOT_AUDITED"))
    if (grepl("^YES", ts) && cC == "MET") return(c("YES", "YES"))
    if (grepl("^NO", ts) || grepl("^NOT_MET", cC)) return(c("NO", "NO"))
    c("UNKNOWN", "UNKNOWN")
  }
  map_crit_pin <- function(cD, v) {
    if (v == "OUT_OF_SCOPE_NOT_AUDITED") return(c("NOT_AUDITED", "NOT_AUDITED"))
    if (cD == "MET") return(c("YES", "YES"))
    if (cD == "NOT_MET") return(c("NO", "NO"))
    if (grepl("^DECLARED", cD)) return(c("UNKNOWN", "DECLARED"))
    c("UNKNOWN", "UNKNOWN")
  }
  map_crit_non_oracle <- function(cE, v) {
    if (v == "OUT_OF_SCOPE_NOT_AUDITED") return(c("NOT_AUDITED", "NOT_AUDITED"))
    if (cE == "MET") return(c("YES", "YES"))
    if (grepl("^NOT_APPLICABLE", cE)) return(c("NA_COND", "N/A"))
    if (grepl("^AT_RISK", cE)) return(c("GAP", "AT_RISK"))
    if (grepl("^NOT_MET", cE)) return(c("NO", "NO"))
    c("UNKNOWN", "UNKNOWN")
  }
  map_verdict <- function(v) {
    if (v == "REFERENCE_CARRIER") return(c("PASS", "PASS (ref)"))
    if (v == "OUT_OF_SCOPE_NOT_AUDITED") return(c("NOT_AUDITED", "NOT_AUDITED"))
    c("GAP", "GAP")
  }

  for (r_idx in 1:8) {
    cid <- p3$candidate_id[r_idx]
    stopifnot(cid %in% names(name_map))
    v_str <- p3$verdict[r_idx]
    bg_col <- if (r_idx == 1) "#EBF5F4" else if (r_idx == 8) "#F9FAFB" else if (r_idx %% 2 == 1) ZEBRA else "#FFFFFF"
    yy <- y_crows[r_idx]
    grid.rect(x = 0.018, y = yy, width = 0.964, height = row_hc * 0.92, just = c("left", "center"), gp = gp(fill = bg_col, col = NA))
    if (r_idx == 8) {
      grid.rect(x = 0.018, y = yy, width = 0.964, height = row_hc * 0.96, just = c("left", "center"), gp = gp(fill = NA, col = SLATE, lwd = 0.7, lty = 2))
    }
    grid.text(name_map[[cid]], x = cx_c[1] + 0.008, y = yy, just = c("left", "center"), gp = gp(fontsize = 5.05, fontface = if (r_idx == 1) "bold" else "plain", col = if (r_idx == 1) TEAL else if (r_idx == 8) SLATE else INK))

    cols_eval <- list(
      map_crit_A(p3$criterion_A_agent_ledger[r_idx], v_str),
      map_crit_3stage(p3$three_stage_ordered_progress[r_idx], p3$criterion_C_env_ordered_verifier[r_idx], v_str),
      map_crit_pin(p3$criterion_D_pinned_controller[r_idx], v_str),
      map_crit_non_oracle(p3$criterion_E_non_oracle[r_idx], v_str),
      map_verdict(v_str)
    )
    for (k in 1:5) {
      x_left <- cx_c[k + 1]
      ix <- x_left + if (r_idx == 8) 0.014 else 0.022
      draw_status_icon(ix, yy, cols_eval[[k]][1], cols_eval[[k]][2])
    }
  }

  # Dashed separator line above row 8
  y_sep8 <- (y_crows[7] + y_crows[8]) / 2
  grid.segments(0.018, y_sep8, 0.982, y_sep8, gp = gp(col = SLATE, lwd = 0.85, lty = 2))

  # Compact geometric legend bar cleanly under Panel c
  y_cleg <- 0.088
  cleg_items <- list(
    list(x = 0.025, code = "YES",         lbl = "Met / PASS (reference)"),
    list(x = 0.215, code = "NO",          lbl = "Not met"),
    list(x = 0.335, code = "GAP",         lbl = "Admissibility gap / at risk"),
    list(x = 0.545, code = "NA_COND",     lbl = "N/A (no agent ledger)"),
    list(x = 0.715, code = "UNKNOWN",     lbl = "Unverified / unknown"),
    list(x = 0.875, code = "NOT_AUDITED", lbl = "Not audited")
  )
  for (it in cleg_items) {
    draw_status_icon(it$x, y_cleg, it$code, it$lbl, txt_sz = 5.05)
  }

  # Footer
  grid.segments(0.015, 0.062, 0.985, 0.062, gp = gp(col = GRID_LINE, lwd = 0.7))
  grid.text(
    paste0(
      "Panels a–b: 97.0% (168,762/173,904) of executed Toggles lack retained pre-action observations; 0 miswrites occurred across 1,413 non-current events (natural fault rate UNKNOWN).\n",
      "Panel c: row 1 is the installed V4 reference carrier; 0/6 audited external families qualify; row 8 (NOT_AUDITED) was excluded from source reading and is never an exclusion basis."
    ),
    x = 0.015, y = 0.052, just = c("left", "top"),
    gp = gp(fontsize = 5.10, col = MUTED, lineheight = 1.15)
  )
}

png_stage <- file.path(stage_dir, "Fig7.png")
pdf_stage <- file.path(stage_dir, "Fig7.pdf")
svg_stage <- file.path(stage_dir, "Fig7.svg")
eps_stage <- file.path(stage_dir, "Fig7.eps")

ragg::agg_png(png_stage, width = 6.85, height = 8.20, units = "in", res = 300, background = "#FFFFFF")
draw_fig7(use_alpha = TRUE); dev.off()

grDevices::cairo_pdf(pdf_stage, width = 6.85, height = 8.20, family = FONT, bg = "#FFFFFF")
draw_fig7(use_alpha = TRUE); dev.off()

grDevices::svg(svg_stage, width = 6.85, height = 8.20, family = FONT, bg = "#FFFFFF")
draw_fig7(use_alpha = TRUE); dev.off()

grDevices::cairo_ps(eps_stage, width = 6.85, height = 8.20, family = FONT, bg = "#FFFFFF", onefile = FALSE)
draw_fig7(use_alpha = FALSE); dev.off()

for (fn in c("Fig7.png", "Fig7.pdf", "Fig7.svg", "Fig7.eps")) {
  ok <- file.copy(file.path(stage_dir, fn), file.path(here, fn), overwrite = TRUE)
  stopifnot(ok)
  cat(fn, file.info(file.path(here, fn))$size, "bytes\n")
}
