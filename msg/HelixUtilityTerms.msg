# =============================================================================
# HelixUtilityTerms.msg
# =============================================================================
# Per-term breakdown of the HELIX seven-term viewpoint utility:
#   U(v) = w_IG*ig + w_SN*sn + w_TR*tr + w_UR*ur - w_MC*mc - w_Risk*risk - w_3D*c3d
# All terms are normalized to [0,1] before weighting.
# =============================================================================

float64 ig      # information gain: visible epistemic (vacuity) mass
float64 sn      # semantic novelty: unknown space + rare classes
float64 tr      # task relevance of still-uncertain regions
float64 ur      # expected reduction of global map vacuity
float64 mc      # motion cost (distance + yaw + altitude)
float64 risk    # collision risk (clearance + approach path)
float64 c3d     # evidential 3D costmap value at the viewpoint
float64 total   # U(v), the weighted combination
