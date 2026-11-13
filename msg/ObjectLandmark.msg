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

# Semantics (DST class belief: dominant class, its mass, and vacuity m(Theta))
uint32 class_id
float64 class_confidence
float64 class_vacuity

# Track state. The pose covariance above is the PUBLISHED covariance: the
# filtered covariance at the last association plus the growth (odometry drift)
# accumulated since then. The HELIX loop-closure trigger tests its position
# block (max diagonal > tau_lc). Mirrors hesfm::HelixLandmark (helix_types.h).
time last_seen
uint32 num_observations
bool confirmed
float64 distance_since_seen   # odometer distance since the last association [m]
