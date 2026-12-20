cmake_minimum_required(VERSION 3.16)
project(RoboMasterArmorEKF LANGUAGES NONE)

# The algorithm is implemented in Python + OpenCV.  CMake provides the
# requested build entry point and exposes three convenience targets:
#   check  - verify Python/OpenCV and the expected deliverable files (default)
#   demo   - run the detector on one still test image
#   render - re-run the full EKF/render pipeline (requires test_videos/*.avi)
find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter)
set(PYTHON_EXECUTABLE "${Python3_EXECUTABLE}")

add_custom_target(check ALL
    COMMAND "${PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/src/tools/check_env.py"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Checking Python/OpenCV environment and submission files"
    VERBATIM
)

add_custom_target(demo
    COMMAND "${PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/src/tools/run_still_demo.py"
            --image "${CMAKE_CURRENT_SOURCE_DIR}/test_images/video0_frame00600.jpg"
            --out "${CMAKE_CURRENT_SOURCE_DIR}/results/still_demo.jpg"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Running armor detection on a still test image"
    VERBATIM
)

add_custom_target(render
    COMMAND "${PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/src/tools/render_task2.py"
            --video-dir "${CMAKE_CURRENT_SOURCE_DIR}/test_videos"
            --out-dir "${CMAKE_CURRENT_SOURCE_DIR}/results"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Running full EKF tracking and visualization (needs test_videos/*.avi)"
    VERBATIM
)
