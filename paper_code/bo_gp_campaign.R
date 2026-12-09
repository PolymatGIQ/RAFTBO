
# Multi-objective Bayesian optimization with Gaussian process surrogates (GP-BO)
# Thompson-sampling style selection: sample the surrogate at random candidates, keep each sample's
# Pareto set, and pick the next experiments by greedy hypervolume improvement.
#
# The GPs model log F and log Rate directly (not X, Mn and D).
# Input: a CSV with columns T (min), R1 (= [RAFT]/[I]), R2 (= [M]/[RAFT]), Mn, D, Rate, X
#        (see data/data_gp_campaign_R.csv; run from the folder that contains data/).
# Note: the search bounds and the number of suggested experiments (n_suggest) were set
# per iteration during the campaign; the conditions actually run are in the tables of
# the Supporting Information and in data/data_gp_campaign.xlsx.

# packages 
library(GauPro)
library(dplyr)
library(emoa)   

# Parameters
data_points <- read.csv("data/data_gp_campaign_R.csv")
Mn_target    <- 2000                      # g/mol
D_target     <- 1                         
n_candidates <- 2000                      # number of random candidates per iteration
n_post_samp  <- 20                        # # of GP posterior samples 
n_suggest    <- 3                         # how many next runs to propose
kernel       <- "Matern52"                # GauPro kernel
Fnormal      <- 10

#Boundary inputs 
bounds <- list(
  t = c(1, 20),      # Time in minutes
  R1 = c(1, 10),      # RAFT:I ratio range
  R2 = c(15, 25)    # M:RAFT ratio range
)

# helper functions
normalize <- function(x) (x - min(x)) / (max(x) - min(x))
normalize_log   <- function(x, lo, hi) (log(x) - log(lo)) / (log(hi) - log(lo))
unnormalize_log <- function(z, lo, hi) exp(log(lo) + z * (log(hi) - log(lo)))

F_MnD <- function(Mn, D, Mn0 = Mn_target, D0 = D_target) {
  sqrt( (Mn / Mn0 - 1)^2 + (D / D0 - 1)^2 )
}

# Filters the points that are Pareto optimal 
pareto_filter <- function(Y) {
  Y <- as.matrix(Y)
  !emoa::is_dominated(t(Y))  # points in columns for emoa
}

# 2D minimize hypervolume 
hv2d_min <- function(Y, ref) {
  Y <- as.matrix(Y)
  if (nrow(Y) == 0) return(0)
  emoa::dominated_hypervolume(t(Y), ref = ref)  # emoa uses points in columns
}


# Hypervolume improvement selection, removing dominated points 
hv_pick <- function(current_Y, cand_Y, ref, k) {
  picked_idx <- integer(0)
  base_set   <- current_Y
  
  for (i in seq_len(min(k, nrow(cand_Y)))) {
    best_gain <- -Inf
    best_j    <- NA_integer_
    for (j in seq_len(nrow(cand_Y))) {
      if (j %in% picked_idx) next
      Y_try <- rbind(base_set, cand_Y[j, , drop = FALSE])
      Y_try <- Y_try[pareto_filter(Y_try), , drop = FALSE]
      gain  <- hv2d_min(Y_try, ref) - hv2d_min(base_set[pareto_filter(base_set), , drop=FALSE], ref)
      if (gain > best_gain) {
        best_gain <- gain
        best_j    <- j
      }
    }
    if (!is.na(best_j)) {
      picked_idx <- c(picked_idx, best_j)
      base_set   <- rbind(base_set, cand_Y[best_j, , drop = FALSE])
    } else break
  }
  picked_idx
}

# Build training set 
df_train <- data_points %>%
  select(T, R1, R2, Mn, D, Rate, X) %>%
  filter(!is.na(Mn), !is.na(D), !is.na(T), !is.na(R1), !is.na(R2), !is.na(Rate))

# Normalize inputs, find F
Xn <- cbind(
  x1 = normalize_log(df_train$T,  bounds$t[1], bounds$t[2]),
  x2 = normalize_log(df_train$R1, bounds$R1[1], bounds$R1[2]),
  x3 = normalize_log(df_train$R2, bounds$R2[1], bounds$R2[2])
)

# Avoid taking the log of zero with log 0 
eps <- 1e-6

# Use log to force positivity
F_obs <- F_MnD(df_train$Mn, df_train$D)   
Flog_obs <- log(pmax(F_obs, eps))
Rate_obs    <- df_train$Rate
Ratelog_obs <- log(pmax(Rate_obs, eps))   

rate_min <- min(Rate_obs)
rate_max <- max(Rate_obs)
normalize_rate <- function(x) {
  denom <- (rate_max - rate_min)
  if (denom <= 0) return(x * 0)       
  (x - rate_min) / denom              
}

# Fit GP for F. Also for Mn and D so we can predict those separately 
gpFlog <- GauPro_kernel_model$new(X = Xn, Z = Flog_obs, kernel = kernel)
gpRateLog <- GauPro_kernel_model$new(X = Xn, Z = Ratelog_obs, kernel = kernel)
gp_Mn <- GauPro_kernel_model$new(X = Xn, Z = df_train$Mn, kernel = kernel)
gp_D  <- GauPro_kernel_model$new(X = Xn, Z = df_train$D,  kernel = kernel)

# Random candidates  
candN <- matrix(runif(n_candidates * 3), ncol = 3)
colnames(candN) <- c("x1","x2","x3")

# Map normalized candidates to min  
T_cand  <- unnormalize_log(candN[,1], bounds$t[1], bounds$t[2])

# GP predictive mean & sd for F at candidates
pred <- gpFlog$pred(candN, se.fit = TRUE)
mFlog   <- as.numeric(pred$mean)
sFlog   <- as.numeric(pred$se)
predRate <- gpRateLog$pred(candN, se.fit = TRUE)
mRlog    <- as.numeric(predRate$mean)
sRlog    <- as.numeric(predRate$se)

# Build Pareto front. Also, minimize negative rate to maximize rate 
R_obs_norm  <- -normalize_rate(Rate_obs)
Y_base <- cbind(F = F_obs, R = R_obs_norm)
Y_base <- Y_base[pareto_filter(Y_base), , drop = FALSE]

# Reference point for hypervolume (a bit worse than worst)
ref_F <- max(F_obs * 1.05)
ref_R <- max(R_obs_norm) * 1.05
ref   <- c(ref_F, ref_R)

# Thompson sampling: add Gaussian noise scaled by the predictive standard deviation 
FLogsamp_mat <- replicate(n_post_samp, mFlog + sFlog * rnorm(length(mFlog)))
Fsamp_mat    <- pmax(exp(FLogsamp_mat), eps)

RLogsamp_mat <- replicate(n_post_samp, mRlog + sRlog * rnorm(length(mRlog)))
Rsamp_mat    <- pmax(exp(RLogsamp_mat), eps)   

# For each sample, extract the sample-Pareto set in (F, R). Stores these + normalized inputs
PF_list <- vector("list", n_post_samp)
for (s in seq_len(n_post_samp)) {
  Y_s <- cbind(
    F = Fsamp_mat[, s],
    R = -normalize_rate(Rsamp_mat[, s])
  )
  filtered <- pareto_filter(Y_s)
  PF_list[[s]] <- cbind(candN[filtered, , drop = FALSE], Y_s[filtered, , drop = FALSE])
  colnames(PF_list[[s]]) <- c("x1","x2","x3","F","R")
}

# Union of all sample-based Pareto candidates. These are promising candidates 
PF_all  <- unique(round(do.call(rbind, PF_list), 6)) 

# Greedy hypervolume improvement selection of next points. Greedy since it chooses candidates that give largest HV gain beyond predicted front 
cand_Y <- as.matrix(PF_all[, c("F","R")])
pick_idx <- hv_pick(current_Y = Y_base, cand_Y = cand_Y, ref = ref, k = n_suggest)
MatN    <- as.matrix(PF_all[pick_idx, c("x1","x2","x3")])
MatY    <- as.matrix(PF_all[pick_idx, c("F","R")])

# Convert selected points back into numbers with actual units  
to_phys <- function(rowN) {
  c(
    T  = unnormalize_log(rowN[1], bounds$t[1],  bounds$t[2]),
    R1 = unnormalize_log(rowN[2], bounds$R1[1],  bounds$R1[2]),
    R2 = unnormalize_log(rowN[3], bounds$R2[1],  bounds$R2[2])
  )
}

suggestions <- t(apply(MatN, 1, to_phys)) %>% as.data.frame()
colnames(suggestions) <- c("T_min","R1_RAFT_to_I","R2_M_to_RAFT")

# Predict Mn and D at the selected conditions
pred_Mn <- as.numeric(gp_Mn$pred(MatN, se.fit = FALSE))
pred_D  <- as.numeric(gp_D$pred(MatN, se.fit = FALSE))
pred_Rlog <- as.numeric(gpRateLog$pred(MatN, se.fit = FALSE))
pred_Rate <- pmax(exp(pred_Rlog), eps) 

# Table 
out <- cbind(
  suggestions,
  data.frame(
    Mn_pred = round(pred_Mn, 1),
    D_pred  = round(pred_D, 3),
    F_pred  = round(MatY[,1], 4),
    Rate_pred = signif(pred_Rate, 4)
  )
)

print(out)


library(ggplot2)

Y_obs_plot <- data.frame(F = F_obs, Rate = Rate_obs)
mask_nd    <- !emoa::is_dominated(t(cbind(F_obs, -Rate_obs)))
pf_obs     <- Y_obs_plot[mask_nd, , drop = FALSE]

p_pf <- ggplot(Y_obs_plot, aes(x = F, y = Rate)) +
  geom_point(alpha = 0.7) +
  geom_point(data = pf_obs, color = "red", size = 3) +
  expand_limits(x = 0, y = 0) +
  labs(title = "Pareto (min F, max Rate)", x = "F (Lower is better)", y = "Rate (Higher is better)") +
  theme_minimal()
print(p_pf)






# Contours for Mn, D, Rate, and F 
library(dplyr)
library(tidyr)
library(ggplot2)
library(purrr)
library(viridisLite)

# normalized GP inputs 
to_Xn <- function(t, R1, R2, bounds) {
  normalize_log <- function(x, lo, hi) (log(x) - log(lo)) / (log(hi) - log(lo))
  cbind(
    x1 = normalize_log(t,  bounds$t[1],  bounds$t[2]),
    x2 = normalize_log(R1, bounds$R1[1], bounds$R1[2]),
    x3 = normalize_log(R2, bounds$R2[1], bounds$R2[2])
  )
}

# prediction wrappers 
eps <- 1e-9
pred_Mn   <- function(t, R1, R2) { as.numeric(gp_Mn$pred(to_Xn(t,R1,R2,bounds), se.fit = FALSE)) }
pred_D    <- function(t, R1, R2) { as.numeric(gp_D$pred(to_Xn(t,R1,R2,bounds),  se.fit = FALSE)) }
pred_Rate <- function(t, R1, R2) { rlog <- as.numeric(gpRateLog$pred(to_Xn(t,R1,R2,bounds), se.fit = FALSE)); pmax(exp(rlog), eps) }
pred_F    <- function(t, R1, R2) { flog <- as.numeric(gpFlog$pred(to_Xn(t,R1,R2,bounds),  se.fit = FALSE)); pmax(exp(flog),  eps) }

# slice label helper 
slice_label <- function(name, val) {
  pretty_name <- dplyr::recode(name,
                               t  = "Time (min)",
                               R1 = "RAFT/I",
                               R2 = "M/RAFT")
  paste0(pretty_name, " = ", signif(val, 4))
}

# make a grid 
make_grid <- function(x_axis = c("t","R1","R2"),
                      y_axis = c("t","R1","R2"),
                      fixed_axis_value,
                      n = 140) {
  x_axis <- match.arg(x_axis); y_axis <- match.arg(y_axis); stopifnot(x_axis != y_axis)
  rng <- list(t = bounds$t, R1 = bounds$R1, R2 = bounds$R2)
  xs <- seq(rng[[x_axis]][1], rng[[x_axis]][2], length.out = n)
  ys <- seq(rng[[y_axis]][1], rng[[y_axis]][2], length.out = n)
  fixed_vals <- as.numeric(fixed_axis_value)
  fixed_name <- setdiff(c("t","R1","R2"), c(x_axis, y_axis))
  slice_labels <- slice_label(fixed_name, fixed_vals)
  
  purrr::map_df(seq_along(fixed_vals), function(i) {
    fv <- fixed_vals[i]
    expand.grid(x = xs, y = ys) %>%
      mutate(
        !!x_axis := x, !!y_axis := y, !!fixed_name := fv,
        .slice_val = fv,
        .slice = factor(slice_labels[i], levels = slice_labels, ordered = TRUE)
      ) %>%
      select(t, R1, R2, .slice_val, .slice)
  })
}

# evaluate responses on a grid
eval_grid <- function(grid) {
  grid %>%
    mutate(
      Mn   = pred_Mn(t, R1, R2),
      D    = pred_D(t, R1, R2),
      Rate = pred_Rate(t, R1, R2),
      F    = pred_F(t, R1, R2)
    )
}


breaks_list <- list(
  Mn   = seq(0, 4000, by = 500),
  D    = seq(1.00, 1.40, by = 0.05),
  Rate = seq(0.00, 1.00, by = 0.10)
)
F_max <- max(F_obs, na.rm = TRUE)
F_top <- max(0.5, ceiling(F_max / 0.1) * 0.1)
breaks_list$F <- seq(0, F_top, by = 0.10)


pretty_bin_labels <- function(levels_chr, digits = 2) {
  raw <- sub("\\(([^,]+),\\s*([^\\)]+)\\]", "\\1,\\2", levels_chr)
  parts <- strsplit(raw, ",")
  fmt <- paste0("%.", digits, "f")
  sapply(parts, function(v) paste0(sprintf(fmt, as.numeric(v[1])), "–", sprintf(fmt, as.numeric(v[2]))))
}


axis_label_map <- c(t = "Time (min)", R1 = "RAFT/I", R2 = "M/RAFT")

# plotting function 
contour_resp <- function(df_grid, resp = c("Mn","D","Rate","F"),
                         x_axis = c("t","R1","R2"),
                         y_axis = c("t","R1","R2"),
                         log_axes = FALSE) {
  
  resp   <- match.arg(resp)
  x_axis <- match.arg(x_axis); y_axis <- match.arg(y_axis)
  brks <- breaks_list[[resp]]
  
  dfp <- df_grid
  zmin <- min(brks); zmax <- max(brks)
  dfp[[resp]] <- pmin(pmax(dfp[[resp]], zmin + .Machine$double.eps), zmax - .Machine$double.eps)
  
  n_bins <- length(brks) - 1L
  pal <- viridis(n_bins)
  
  p <- ggplot(dfp, aes_string(x = x_axis, y = y_axis, z = resp)) +
    geom_contour_filled(breaks = brks, show.legend = TRUE) +
    scale_fill_manual(
      values = pal, drop = TRUE, name = resp,
      labels = function(lvls) if (resp == "Mn")
        gsub("\\.0+","", sub("\\(([^,]+),\\s*([^\\)]+)\\]", "\\1–\\2", lvls))
      else pretty_bin_labels(lvls, digits = 2)
    ) +
    labs(
      title = paste0(resp, " vs ", axis_label_map[x_axis], " & ", axis_label_map[y_axis]),
      x = axis_label_map[x_axis], y = axis_label_map[y_axis]
    ) +
    coord_cartesian(expand = FALSE) +
    theme_minimal(base_size = 12) +
    theme(legend.position = "right") +
    facet_wrap(~ .slice, ncol = length(unique(dfp$.slice)), drop = FALSE)
  
  if (log_axes) {
    if (x_axis %in% c("t","R1","R2")) p <- p + scale_x_continuous(trans = "log10")
    if (y_axis %in% c("t","R1","R2")) p <- p + scale_y_continuous(trans = "log10")
  }
  p
}
# ===================== GROUP 1: vs RAFT/I & Time (faceted by M/RAFT) =====================
R2_slices <- c(15, 22, 29, 36)
g_t_R1 <- make_grid(x_axis = "t", y_axis = "R1", fixed_axis_value = R2_slices, n = 160) %>% eval_grid()
print(contour_resp(g_t_R1, resp = "Mn",   x_axis = "t", y_axis = "R1"))
print(contour_resp(g_t_R1, resp = "D",    x_axis = "t", y_axis = "R1"))
print(contour_resp(g_t_R1, resp = "Rate", x_axis = "t", y_axis = "R1"))
print(contour_resp(g_t_R1, resp = "F",    x_axis = "t", y_axis = "R1"))

# ===================== GROUP 2: vs M/RAFT & Time (faceted by RAFT/I) =====================
R1_slices <- c(0.5, 1, 2, 10)
g_t_R2 <- make_grid(x_axis = "t", y_axis = "R2", fixed_axis_value = R1_slices, n = 160) %>% eval_grid()
print(contour_resp(g_t_R2, resp = "Mn",   x_axis = "t", y_axis = "R2"))
print(contour_resp(g_t_R2, resp = "D",    x_axis = "t", y_axis = "R2"))
print(contour_resp(g_t_R2, resp = "Rate", x_axis = "t", y_axis = "R2"))
print(contour_resp(g_t_R2, resp = "F",    x_axis = "t", y_axis = "R2"))

# ===================== GROUP 3: vs M/RAFT & RAFT/I (faceted by Time) =====================
t_slices <- c(0.5, 2, 10, 20)
g_R1_R2 <- make_grid(x_axis = "R1", y_axis = "R2", fixed_axis_value = t_slices, n = 160) %>% eval_grid()
print(contour_resp(g_R1_R2, resp = "Mn",   x_axis = "R1", y_axis = "R2"))
print(contour_resp(g_R1_R2, resp = "D",    x_axis = "R1", y_axis = "R2"))
print(contour_resp(g_R1_R2, resp = "Rate", x_axis = "R1", y_axis = "R2"))
print(contour_resp(g_R1_R2, resp = "F",    x_axis = "R1", y_axis = "R2"))






Mn_target <- 2000
R1_fixed  <- 0.527
R2_fixed  <- 33.905

g <- function(t) pred_Mn(t, R1_fixed, R2_fixed) - Mn_target  # zero at Mn=2000

t_lo <- 0.1
t_hi <- 2.0
f_lo <- g(t_lo)
f_hi <- g(t_hi)

t_solution <- NA_real_
Mn_check   <- NA_real_

# Try an exact root if the function changes sign on [t_lo, t_hi]
if (is.finite(f_lo) && is.finite(f_hi) && f_lo * f_hi <= 0) {
  sol <- tryCatch(uniroot(g, interval = c(t_lo, t_hi)), error = function(e) NULL)
  if (!is.null(sol)) {
    t_solution <- sol$root
    Mn_check   <- pred_Mn(t_solution, R1_fixed, R2_fixed)
    cat(sprintf("Exact root found: t = %.3f min; predicted Mn = %.1f g/mol\n", t_solution, Mn_check))
  }
}



df_plot <- df_time %>%
  select(t, Mn, D, F) %>%
  pivot_longer(cols = -t, names_to = "Response", values_to = "Value")

p_time_profiles <- ggplot(df_plot, aes(x = t, y = Value)) +
  geom_line(linewidth = 1) +
  facet_wrap(~ Response, scales = "free_y", ncol = 2) +
  labs(
    title = "Predicted profiles vs Time",
    subtitle = paste0("RAFT/I = ", signif(R1_fixed, 6), "   |   M/RAFT = ", signif(R2_fixed, 6)),
    x = "Time (min)",
    y = "Predicted value"
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none")

print(p_time_profiles)


