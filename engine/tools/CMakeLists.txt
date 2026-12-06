# Offline developer tools. Not installed and not part of the shipped application.
add_executable(train_classifier train_classifier.cpp)
target_link_libraries(train_classifier PRIVATE alphashape_algorithms)

# SfM evaluation: a COLMAP-model reader/writer and the camera-block evaluator,
# kept in a small library so the unit and real-data tests share the tool's code.
add_library(alphashape_sfm_eval STATIC
    colmap_io.cpp
    sfm_eval.cpp
    sfm_eval_project.cpp)
target_include_directories(alphashape_sfm_eval PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(alphashape_sfm_eval PUBLIC alphashape_algorithms)

add_executable(eval_sfm eval_sfm.cpp)
target_link_libraries(eval_sfm PRIVATE alphashape_sfm_eval)
