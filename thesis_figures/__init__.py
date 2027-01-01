"""
thesis_figures — every thesis figure and table, one file each.

    python -m thesis_figures                        # everything whose inputs exist
    python -m thesis_figures --only F1 F4 T3        # some items
    python -m thesis_figures --pred unet_12h_poisson_inoursburqir_ALL_predictions.nc
    python -m thesis_figures.f01_lightning_climatology --pred unet_12h_poisson_inoursburqir_ALL_predictions.nc
                                                    # one item, straight from its file
    python -m thesis_figures --list

To change how a figure looks, edit its file below. Colours, sizes, fonts and the helpers every figure uses
(save, maps, colour bars, FSS, bootstrap) are in common.py.

    F1   f01_lightning_climatology.py       Figure 1: mean WWLLN lightning density, (a) whole domain, (b) Israel area
    F2   f02_pipeline.py                    Figure 2: data and model pipeline
    F2B  f02b_input_levels.py               Figure 2b: which part of the air column each input describes
    F3   f03_ablation.py                    Figure 3: ablation (what each change added)
    F4   f04_fss_vs_scale.py                Figure 4: FSS against neighbourhood size, difference to baselines, by season
    F5   f05_bias_maps.py                   Figure 5: observed density and bias maps (U-Net, CAPE × P)
    F6   f06_cell_scatter_land_sea.py       Figure 6: mean density per cell, modelled against observed, land and sea
    F7   f07_skill_by_intensity.py          Figure 7: FSS by lightning intensity and for the most active windows
    F8   f08_reliability.py                 Figure 8: reliability of the lightning probability
    F9   f09_season_timeseries.py           Figure 9: domain totals and FSS through the test year
    F10  f10_case_studies.py                Figure 10: case studies — high, typical and low FSS of the U-Net
    F11  f11_importance.py                  Figure 11: input importance (permutation)
    F12  f12_ildn.py                        Figure 12: comparison with the Israeli network (ILDN)
    F13  f13_storm_history.py               Figure 13: storm history (previous windows as inputs)
    F14  f14_scores_bars.py                 Figure 14: FSS, pooled FSS and F1 of the U-Net and the baselines (bars)
    F15  f15_seeds.py                       Figure 15: FSS of the U-Net over several random seeds
    F16  f16_roc_pr.py                      Figure 16: ROC and precision–recall curves
    F17  f17_ildn_skill.py                  Figure 17: skill against ILDN through the test period and by intensity
    F18  f18_ildn_map.py                    Figure 18: mean ILDN lightning density in the test period
    F19  f19_ildn_cases.py                  Figure 19: case studies against ILDN (weak, regular, extreme)
    F20  f20_ildn_roc_pr.py                 Figure 20: ROC and precision–recall curves against ILDN
    T1   t1_data_sources.py                 Table 1: data sources
    T2   t2_model_training.py               Table 2: model and training settings
    T3   t3_scores.py                       Table 3: scores on the test year
    T4   t4_bias_land_sea.py                Table 4: mean bias over land and sea
    T5   t5_ildn_scores.py                  Table 5: scores against ILDN
    T6   t6_ildn_table3.py                  Table 6: the scores of Table 3 against ILDN (test period)
    T7   t7_data_splits.py                  Table 7: data used for training, validation and testing
    A1   a1_monthly_maps.py                 Appendix A1: seasonal maps, observed and U-Net
    A2   a2_input_correlations.py           Appendix A2: correlation of each input with lightning
    A3   a3_all_pixels.py                   Appendix A3: every cell and window, observed against U-Net
    A4   a4_training_curves.py              Appendix A4: training and validation loss
    A5   a5_robustness.py                   Appendix A5: robustness checks (audit.py)
    A6   a6_more_cases.py                   Appendix A6: further case studies
    A7   a7_ildn_time_alignment.py          Appendix A7: time alignment of ILDN and WWLLN
    A8   a8_fss_by_month.py                 Appendix A8: FSS by month of the test year
    O2   o2_learning_curve.py               Optional O2: learning curve (number of training years)
    O3   o3_receptive_field.py              Optional O3: receptive field
    O4   o4_day_night.py                    Optional O4: FSS by window start time (day / night)
    P2   p2_figure2_pieces.py               Pieces for the hand-made Figure 2 (PowerPoint); only with --only P2
    P3   p3_lightgbm_fss.py                 Paper: FSS of LightGBM (cell; cell + neighbourhood), running mean; --only P3
"""
