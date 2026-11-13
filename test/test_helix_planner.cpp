#include <gtest/gtest.h>
#include "hesfm/helix_planner.h"
TEST(HelixPlanner, Compiles) { hesfm::HelixPlanner p; EXPECT_EQ(p.config().max_goals, 10); }
int main(int argc, char** argv) { ::testing::InitGoogleTest(&argc, argv); return RUN_ALL_TESTS(); }
