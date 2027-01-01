# Install rules for the Python wheel (pip install alphashape-photogrammetry).
#
# Opt-in: only read when ALPHASHAPE_BUILD_WHEEL=ON, which the repository's
# pyproject.toml sets. A normal configure never includes this file, and the
# Linux .deb / macOS bundle / Windows installer rules are then left out because
# a wheel ships the module alone.
#
# Layout inside the wheel (site-packages after install):
#   alphashape.<abi>.so|pyd     the extension module, import name `alphashape`
#   share/proj/proj.db          PROJ's database; the module finds it next to its own directory
#
# Every rule is in the `wheel` component; pyproject.toml installs only that one.

if(NOT TARGET alphashape_python)
    message(FATAL_ERROR "alphashape: ALPHASHAPE_BUILD_WHEEL needs ALPHASHAPE_BUILD_PYTHON=ON")
endif()

set(ALPHASHAPE_WHEEL_PROJ_DATA "" CACHE PATH
    "Directory holding proj.db to ship in the wheel (share/proj inside the PROJ install)")

install(TARGETS alphashape_python
    LIBRARY DESTINATION . COMPONENT wheel
    RUNTIME DESTINATION . COMPONENT wheel)

if(ALPHASHAPE_USE_PROJ)
    if(NOT EXISTS "${ALPHASHAPE_WHEEL_PROJ_DATA}/proj.db")
        message(FATAL_ERROR
            "alphashape: ALPHASHAPE_WHEEL_PROJ_DATA ('${ALPHASHAPE_WHEEL_PROJ_DATA}') has no "
            "proj.db; the wheel would not be able to resolve a coordinate system")
    endif()
    install(FILES "${ALPHASHAPE_WHEEL_PROJ_DATA}/proj.db"
        DESTINATION share/proj COMPONENT wheel)
    if(EXISTS "${ALPHASHAPE_WHEEL_PROJ_DATA}/proj.ini")
        install(FILES "${ALPHASHAPE_WHEEL_PROJ_DATA}/proj.ini"
            DESTINATION share/proj COMPONENT wheel)
    endif()
endif()
