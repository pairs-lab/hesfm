# =============================================================================
# HelixGoal.msg
# =============================================================================
# One ranked HELIX exploration goal with its utility term breakdown.
# =============================================================================

std_msgs/Header header

# Goal viewpoint (boresight along the pose +X axis)
geometry_msgs/Pose pose

# Goal type (generation priority tier)
uint8 LOOP_CLOSURE         = 0
uint8 OBJECT_REOBSERVATION = 1
uint8 SEMANTIC_UNCERTAINTY = 2
uint8 FRONTIER             = 3
uint8 goal_type

# Seven-term utility breakdown
hesfm/HelixUtilityTerms terms

# Final ranking score = terms.total + type prior bonus
float64 score

# Rank among published goals (1 = best)
uint32 rank

# Target landmark id for LOOP_CLOSURE / OBJECT_REOBSERVATION goals (-1 otherwise)
int32 target_landmark_id

# Mean vacuity of the targeted cluster for SEMANTIC_UNCERTAINTY goals
float64 target_vacuity
