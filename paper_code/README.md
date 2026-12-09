# Code for the PCINN vs GP Bayesian optimization of RAFT polymerization in flow

Code and data for: *Incorporating Knowledge of Polymer Chemistry into Multi-Objective Optimization of
Polymerizations in Continuous Flow*. Scripts are run from this folder.

## Pipeline
1. **Kinetic model.** `config.py` holds the starting rate constants and settings; `raft_pytorch.py` is the
   closed-form RAFT model (X, Mn, dispersity, living fraction), written in PyTorch so it can be differentiated.
2. **Calibration.** `calibrate.py` fits the model's free quantities (omega = kp/sqrt(kt), Ctr = kr/kp,
   initiator efficiency f, combination fraction fc) to the experimental data. `calibrate_table.py` repeats
   this fit with the data available at each BO iteration and `calibrate_weight.py` tests its sensitivity to the loss
   weights.
3. **PCINN.** `data_loader.py` converts an Excel data file to the format used for training. `PCINN.py` trains the
   polymer chemistry informed neural network (data loss plus a loss on the derivatives of the kinetic model), a
   data-only network, and evaluates the kinetic model alone, with cross-validation.
4. **Bayesian optimization.**
   - `bo_pcinn.py` wraps the PCINN as a surrogate (leave-one-out ensemble, spread used as uncertainty).
   - `bo_suggest.py` is the PCINN-BO loop: refit the kinetic quantities, train the surrogate, run the
     Thompson-sampling hypervolume-improvement acquisition, and propose the next two experiments.
   - `bo_gp_campaign.R` is the corresponding GP-BO (R, GauPro): Gaussian processes on log F and log Rate.
   - `bo_gp.py` is a Python GP surrogate for Mn, D and X (same interface as `bo_pcinn.py`).
5. **Analysis.** `bo_pareto.py` plots the Pareto fronts (F vs production rate) of both campaigns.

## Folders
- `data/`: experimental data (90 degC, [RAFT]0 = 0.13 M, dioxane). Columns: `M0`, `R0`, `I0` (mol/L), `Temp` (degC),
  `time` (s), `X`, `Mn` (g/mol), `PDI`.
  - `data_gp_campaign.xlsx`: 9 initial + 19 GP-BO experiments.
  - `data_pcinn_campaign.xlsx`: 9 initial + 19 PCINN-BO experiments.
  - `data_all_campaigns.xlsx`: all 47 experiments (`#`: 1 to 9 initial, K10 to K28 PCINN-BO, G10 to G28 GP-BO).
  - `data_gp_campaign_R.csv`: GP-BO data in the format read by the R script.
- `tables/`, `figures/`: outputs of `calibrate_table.py` and `calibrate_weight.py`.
