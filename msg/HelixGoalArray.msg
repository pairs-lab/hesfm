# =============================================================================
# HelixGoalArray.msg
# =============================================================================
# Ranked HELIX exploration goals (best first).
# =============================================================================

std_msgs/Header header

hesfm/HelixGoal[] goals

# Map statistics at planning time
float64 total_map_vacuity    # global epistemic mass
uint32  num_frontier_cells
uint32  num_high_vacuity_cells

# Processing time for goal generation (ms)
float32 processing_time_ms
