cmake_minimum_required(VERSION 3.10)
project(peg_search CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# libfranka 0.9.x for Panda system 4.2.x (0.10 and later need FR3 / system 5).
find_package(Franka 0.9 REQUIRED)
if(Franka_VERSION VERSION_GREATER_EQUAL 0.10)
  message(FATAL_ERROR "found libfranka ${Franka_VERSION}: the Panda (system 4.2.x) needs 0.9.x")
endif()
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(Threads REQUIRED)

add_executable(peg_search peg_search.cpp)
target_link_libraries(peg_search Franka::Franka Eigen3::Eigen Threads::Threads)

# The RL policy (policy.h, policy_episode.h) against its exported simulation rollout and a toy plant:
# ./policy_test ../policies/hexagon_849.txt ../policies/hexagon_849_reference.csv
add_executable(policy_test policy_test.cpp)
target_link_libraries(policy_test Eigen3::Eigen Threads::Threads)

# The tilt-slide state machine against a toy plant (no robot): ./tilt_slide_test
add_executable(tilt_slide_test tilt_slide_test.cpp)
target_link_libraries(tilt_slide_test Eigen3::Eigen)

# The tilt-slide state machine against a geometric plant of the DC-jack demo (2026-12-11; no robot):
# ./dc_jack_test [--trace | --record <csv> [housing along across mu depth hold spring] | --sweep [housing mm] | --mc <runs> <seed> | --capture | --table]
add_executable(dc_jack_test dc_jack_test.cpp)
target_link_libraries(dc_jack_test Eigen3::Eigen)

# The flat search for the DC jack (tilt_slide.h find_only, 2026-12-18; no robot): ./flat_find_test [--mc <runs> <seed>]
add_executable(flat_find_test flat_find_test.cpp)
target_link_libraries(flat_find_test Eigen3::Eigen)

# Move to the home joint configuration (internal joint position controller): ./move_home <ip>
add_executable(move_home move_home.cpp)
target_link_libraries(move_home Franka::Franka)

# Open / close the Franka Hand: ./gripper <ip> state | home | open [width_m] | close [force_N] [width_m]
add_executable(gripper gripper.cpp)
target_link_libraries(gripper Franka::Franka)

# Turn the peg upright about its tip (internal Cartesian pose generator): ./level_pose <ip> [$LOAD]
add_executable(level_pose level_pose.cpp)
target_link_libraries(level_pose Franka::Franka Eigen3::Eigen)

add_executable(posture_test posture_test.cpp)
target_link_libraries(posture_test Eigen3::Eigen)
