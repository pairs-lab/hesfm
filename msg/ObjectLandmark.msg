# =============================================================================
# ObjectLandmark.msg
# =============================================================================
# Sparse semantic object landmark (SlideSLAM-style shape primitive) consumed
# by the HELIX planner for loop-closure / re-observation goal generation.
# =============================================================================

std_msgs/Header header

uint32 id

# Landmark pose with 6x6 covariance (row-major, x y z roll pitch yaw)
geometry_msgs/PoseWithCovariance pose

# Shape primitive
uint8 CUBOID    = 0
uint8 CYLINDER  = 1
uint8 ELLIPSOID = 2
uint8 shape_type
geometry_msgs/Vector3 dimensions

# Semantics
uint32 class_id
float64 class_confidence

time last_seen
