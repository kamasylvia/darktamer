add_cmocka_mock_test(test_filmicrgb
                     SOURCES test_filmicrgb.c ../util/testimg.c
                     LINK_LIBRARIES lib_darktable cmocka)

add_cmocka_test(test_lut3d_bounds
                SOURCES test_lut3d_bounds.c
                LINK_LIBRARIES lib_darktable cmocka)

add_cmocka_test(test_colorin_hsm
                SOURCES test_colorin_hsm.c
                LINK_LIBRARIES lib_darktable cmocka)

add_cmocka_test(test_rawdenoise
                SOURCES test_rawdenoise.c
                LINK_LIBRARIES lib_darktable cmocka)

add_cmocka_test(test_borders_zoom
                SOURCES test_borders_zoom.c
                LINK_LIBRARIES lib_darktable cmocka)
# borders.c resolves PostScript font names through CoreText on Apple builds;
# the module .so inherits the frameworks from lib_darktable's link line, but a
# test executable needs them itself
if(APPLE)
    target_link_libraries(test_borders_zoom PRIVATE "-framework CoreText -framework CoreFoundation")
endif()
# the test includes borders.c itself, so the Rust framing core it calls has to
# be linked here too (the module gets it from src/iop/CMakeLists.txt)
add_dependencies(test_borders_zoom framing_ffi_build)
target_link_libraries(test_borders_zoom PRIVATE "${YIYIN_FRAMING_LIB}" iconv)

add_cmocka_test(test_colorin_rgb
                SOURCES test_colorin_rgb.c
                LINK_LIBRARIES lib_darktable cmocka)

if(USE_OPENCL)
    target_compile_definitions(test_colorin_rgb PRIVATE
        COLORIN_TEST_DATADIR="${CMAKE_BINARY_DIR}/share/darktable"
        COLORIN_TEST_MODULEDIR="${CMAKE_BINARY_DIR}/lib/darktable")
    add_test(NAME test_colorin_rgb_opencl COMMAND test_colorin_rgb --opencl)
    set_tests_properties(test_colorin_rgb_opencl PROPERTIES SKIP_RETURN_CODE 77)
endif()

# Windows: libs have to be copied next to the executable
if(WIN32)
    _copy_required_library(test_filmicrgb lib_darktable)
    _copy_required_library(test_lut3d_bounds lib_darktable)
    _copy_required_library(test_colorin_hsm lib_darktable)
    _copy_required_library(test_colorin_rgb lib_darktable)
    _copy_required_library(test_rawdenoise lib_darktable)
    _copy_required_library(test_borders_zoom lib_darktable)
endif(WIN32)
