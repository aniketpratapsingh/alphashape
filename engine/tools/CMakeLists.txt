# Offline developer tools. Not installed and not part of the shipped application.
add_executable(train_classifier train_classifier.cpp)
target_link_libraries(train_classifier PRIVATE alphashape_algorithms)
