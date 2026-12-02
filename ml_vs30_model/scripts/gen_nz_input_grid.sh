#!/usr/bin/env zsh

# Create the NZ NZTM input grid (100m) used for the NZ-wide VS30 map
python "${0:A:h}/data_cmds.py" create-nz-nztm-input-grid 100 100 ${VS30_MODEL_BASE_DATA_DIR}/grids/nz_input_grid_100m elevation nz_geology_age_min nz_geology_age_max nz_geology_age_mid nz_geology_age_ln_mid nzenvds_topo_roughness nz_geology_category nzenvds_distance_rivers_vertical nz_distance_to_coast nz_nlm_groundwater_depth nz_nwt_groundwater_depth depth_to_groundwater nz_combined_groundwater_depth nzenvds_topo_normalised_height mainrock_proxy subrock_min_proxy subrock_mean_proxy subrock_median_proxy subrock_max_proxy --n-procs 4
