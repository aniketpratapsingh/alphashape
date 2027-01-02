if(ALPHASHAPE_BUILD_CLI)
    add_executable(alphashape-cli main.cpp)
    target_link_libraries(alphashape-cli PRIVATE alphashape_algorithms alphashape_update)
    target_compile_definitions(alphashape-cli PRIVATE
        ALPHASHAPE_CLI_VERSION="${ALPHASHAPE_DISPLAY_VERSION}")
endif()
