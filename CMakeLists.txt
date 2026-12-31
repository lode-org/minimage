cmake_minimum_required(VERSION 3.22)

# Version source of truth: Cargo.toml [workspace.package].version, read by the
# same script as meson.build. find_program() works before project().
find_program(MINIMAGE_PYTHON NAMES python3 python REQUIRED)
execute_process(
  COMMAND "${MINIMAGE_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/crate_version.py"
  OUTPUT_VARIABLE MINIMAGE_VERSION
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml")

string(REGEX REPLACE "([0-9]*)\\.([0-9]*)\\.([0-9]*).*" "\\1.\\2.\\3"
  MINIMAGE_CMAKE_VERSION "${MINIMAGE_VERSION}")
project(minimage VERSION ${MINIMAGE_CMAKE_VERSION} LANGUAGES C CXX)
set(PROJECT_VERSION ${MINIMAGE_VERSION})
message(STATUS "minimage version ${MINIMAGE_VERSION}")

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
find_package(Threads REQUIRED)
find_program(CARGO_EXECUTABLE cargo REQUIRED)

option(MINIMAGE_BUILD_EXAMPLES "Build C and C++ example programs" ON)
option(MINIMAGE_INSTALL "Install headers, libraries, pkg-config, and CMake package" ON)

if(WIN32)
  set(MINIMAGE_SHARED_NAME minimage.dll)
  set(MINIMAGE_IMPLIB_NAME minimage.dll.lib)
  set(MINIMAGE_STATIC_NAME minimage.lib)
else()
  set(MINIMAGE_SHARED_NAME "${CMAKE_SHARED_LIBRARY_PREFIX}minimage${CMAKE_SHARED_LIBRARY_SUFFIX}")
  set(MINIMAGE_STATIC_NAME "${CMAKE_STATIC_LIBRARY_PREFIX}minimage${CMAKE_STATIC_LIBRARY_SUFFIX}")
endif()

set(MINIMAGE_CARGO_DIR "${CMAKE_CURRENT_BINARY_DIR}/cargo-target")
string(TOLOWER "${CMAKE_BUILD_TYPE}" _minimage_build_type)
if(_minimage_build_type STREQUAL "debug")
  set(MINIMAGE_CARGO_PROFILE debug)
  set(MINIMAGE_CARGO_ARGS)
else()
  set(MINIMAGE_CARGO_PROFILE release)
  set(MINIMAGE_CARGO_ARGS --release)
endif()
# Cargo.lock names one rgsafemath-core. Beside another accepted version, that
# entry is updated, and every other crate keeps its locked version.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.lock")
  execute_process(
    COMMAND "${CARGO_EXECUTABLE}" tree --locked --depth 0 --quiet
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    RESULT_VARIABLE _minimage_lock_differs
    OUTPUT_QUIET ERROR_QUIET)
  if(NOT _minimage_lock_differs EQUAL 0)
    set(_minimage_offline "")
    if("$ENV{CARGO_NET_OFFLINE}" STREQUAL "true")
      set(_minimage_offline --offline)
    endif()
    execute_process(
      COMMAND "${CARGO_EXECUTABLE}" update -p rgsafemath-core ${_minimage_offline}
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  endif()
  list(APPEND MINIMAGE_CARGO_ARGS --locked)
endif()
set(MINIMAGE_SHARED "${CMAKE_CURRENT_BINARY_DIR}/${MINIMAGE_SHARED_NAME}")
set(MINIMAGE_STATIC "${CMAKE_CURRENT_BINARY_DIR}/${MINIMAGE_STATIC_NAME}")
if(WIN32)
  set(MINIMAGE_IMPLIB "${CMAKE_CURRENT_BINARY_DIR}/${MINIMAGE_IMPLIB_NAME}")
endif()

file(GLOB_RECURSE MINIMAGE_RUST_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/*.rs")
list(APPEND MINIMAGE_RUST_SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.lock")
  list(APPEND MINIMAGE_RUST_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.lock")
endif()

set(MINIMAGE_RUSTC_LINK)
if(APPLE)
  set(MINIMAGE_RUSTC_LINK "-Clink-arg=-Wl,-install_name,@rpath/${MINIMAGE_SHARED_NAME}")
elseif(UNIX)
  set(MINIMAGE_RUSTC_LINK "-Clink-arg=-Wl,-soname,${MINIMAGE_SHARED_NAME}")
endif()

set(MINIMAGE_CARGO_OUTPUTS "${MINIMAGE_SHARED}" "${MINIMAGE_STATIC}")
set(MINIMAGE_COPY_PAIRS
  "${MINIMAGE_SHARED_NAME}" "${MINIMAGE_SHARED}"
  "${MINIMAGE_STATIC_NAME}" "${MINIMAGE_STATIC}")
if(WIN32)
  list(APPEND MINIMAGE_CARGO_OUTPUTS "${MINIMAGE_IMPLIB}")
  list(APPEND MINIMAGE_COPY_PAIRS "${MINIMAGE_IMPLIB_NAME}" "${MINIMAGE_IMPLIB}")
endif()

set(MINIMAGE_COPY_SCRIPT
  "import os, shutil, sys"
  "from pathlib import Path"
  "ct = os.environ.get('CARGO_BUILD_TARGET', '').strip()"
  "sub = Path(ct).stem if ct.endswith('.json') else ct"
  "built = (Path(sys.argv[1]) / sub / sys.argv[2]) if sub else (Path(sys.argv[1]) / sys.argv[2])"
  "pairs = sys.argv[3:]"
  "[shutil.copy2(built / pairs[i], pairs[i + 1]) for i in range(0, len(pairs), 2)]")
string(JOIN "; " MINIMAGE_COPY_SCRIPT_STR ${MINIMAGE_COPY_SCRIPT})

add_custom_command(
  OUTPUT ${MINIMAGE_CARGO_OUTPUTS}
  COMMAND "${CARGO_EXECUTABLE}" rustc --lib ${MINIMAGE_CARGO_ARGS}
          --features capi
          --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
          --target-dir "${MINIMAGE_CARGO_DIR}"
          -- --crate-type=cdylib --crate-type=staticlib ${MINIMAGE_RUSTC_LINK}
  COMMAND "${MINIMAGE_PYTHON}" -c "${MINIMAGE_COPY_SCRIPT_STR}"
          "${MINIMAGE_CARGO_DIR}" "${MINIMAGE_CARGO_PROFILE}"
          ${MINIMAGE_COPY_PAIRS}
  DEPENDS ${MINIMAGE_RUST_SOURCES}
  COMMENT "Building libminimage via cargo rustc (cdylib + staticlib)"
  VERBATIM
)
add_custom_target(minimage_cargo ALL DEPENDS ${MINIMAGE_CARGO_OUTPUTS})

add_library(minimage SHARED IMPORTED GLOBAL)
add_library(minimage::minimage ALIAS minimage)
add_dependencies(minimage minimage_cargo)
set_target_properties(minimage PROPERTIES
  IMPORTED_LOCATION "${MINIMAGE_SHARED}"
  INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
if(WIN32)
  set_target_properties(minimage PROPERTIES IMPORTED_IMPLIB "${MINIMAGE_IMPLIB}")
endif()

set(_minimage_sys Threads::Threads)
if(UNIX AND NOT APPLE)
  list(APPEND _minimage_sys ${CMAKE_DL_LIBS} m)
elseif(APPLE)
  list(APPEND _minimage_sys m)
elseif(WIN32)
  list(APPEND _minimage_sys ws2_32 userenv bcrypt ntdll)
endif()

add_library(minimage_static STATIC IMPORTED GLOBAL)
add_library(minimage::static ALIAS minimage_static)
add_dependencies(minimage_static minimage_cargo)
set_target_properties(minimage_static PROPERTIES
  IMPORTED_LOCATION "${MINIMAGE_STATIC}"
  INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/include"
  INTERFACE_LINK_LIBRARIES "${_minimage_sys}"
)

if(MINIMAGE_BUILD_EXAMPLES)
  add_executable(wrap_pair examples/wrap_pair.c)
  target_link_libraries(wrap_pair PRIVATE minimage::minimage)
  set_target_properties(wrap_pair PROPERTIES BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}")
  add_executable(wrap_pair_cpp examples/wrap_pair.cpp)
  target_link_libraries(wrap_pair_cpp PRIVATE minimage::minimage)
  set_target_properties(wrap_pair_cpp PROPERTIES BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}")
  add_executable(visitor_c tests/c/visitor.c)
  target_link_libraries(visitor_c PRIVATE minimage::minimage)
  set_target_properties(visitor_c PROPERTIES BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}")
  add_executable(visitor_cpp tests/cpp/visitor.cpp)
  target_link_libraries(visitor_cpp PRIVATE minimage::minimage)
  set_target_properties(visitor_cpp PROPERTIES BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}")
  add_executable(wrap_ortho_half_strict_cpp tests/cpp/wrap_ortho_half_strict.cpp)
  target_link_libraries(wrap_ortho_half_strict_cpp PRIVATE minimage::minimage)
  set_target_properties(wrap_ortho_half_strict_cpp PROPERTIES
    BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}"
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  add_executable(wrap_ortho_half_strict_diff_cpp
                 tests/cpp/wrap_ortho_half_strict_diff.cpp)
  target_include_directories(wrap_ortho_half_strict_diff_cpp PRIVATE
                             "${CMAKE_CURRENT_SOURCE_DIR}/include")
  set_target_properties(wrap_ortho_half_strict_diff_cpp PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
  enable_testing()
  add_test(NAME wrap-pair-c COMMAND wrap_pair)
  add_test(NAME wrap-pair-cpp COMMAND wrap_pair_cpp)
  add_test(NAME visitor-c COMMAND visitor_c)
  add_test(NAME visitor-cpp COMMAND visitor_cpp)
  add_test(NAME wrap-ortho-half-strict-cpp COMMAND wrap_ortho_half_strict_cpp)
  add_test(NAME wrap-ortho-half-strict-diff-cpp
           COMMAND wrap_ortho_half_strict_diff_cpp)
  if(UNIX AND NOT APPLE)
    set_tests_properties(wrap-pair-c wrap-pair-cpp visitor-c visitor-cpp
      wrap-ortho-half-strict-cpp PROPERTIES
      ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}")
  elseif(APPLE)
    set_tests_properties(wrap-pair-c wrap-pair-cpp visitor-c visitor-cpp
      wrap-ortho-half-strict-cpp PROPERTIES
      ENVIRONMENT "DYLD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}")
  endif()
  # Hosts that have the headers and no library on their link line: they
  # load the shared library by path and negotiate the ABI.
  if(UNIX)
    add_executable(abi_host_c tests/c/abi_host.c)
    target_include_directories(abi_host_c PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_definitions(abi_host_c PRIVATE _DEFAULT_SOURCE)
    target_link_libraries(abi_host_c PRIVATE ${CMAKE_DL_LIBS} m)
    set_target_properties(abi_host_c PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
    add_executable(abi_host_cpp tests/cpp/abi_host.cpp)
    target_include_directories(abi_host_cpp PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(abi_host_cpp PRIVATE ${CMAKE_DL_LIBS})
    set_target_properties(abi_host_cpp PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    add_dependencies(abi_host_c minimage_cargo)
    add_dependencies(abi_host_cpp minimage_cargo)
    add_test(NAME abi-host-c COMMAND abi_host_c "${MINIMAGE_SHARED}")
    add_test(NAME abi-host-cpp COMMAND abi_host_cpp "${MINIMAGE_SHARED}")
  endif()
endif()

if(MINIMAGE_INSTALL)
  if(UNIX AND NOT APPLE)
    set(MINIMAGE_PKG_LIBS_PRIVATE "-ldl -lpthread -lm")
  elseif(APPLE)
    set(MINIMAGE_PKG_LIBS_PRIVATE "-lpthread -lm")
  else()
    set(MINIMAGE_PKG_LIBS_PRIVATE "")
  endif()

  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/minimage.pc.in"
    "${CMAKE_CURRENT_BINARY_DIR}/minimage.pc"
    @ONLY
  )
  configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/minimageConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/minimageConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/minimage"
  )
  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/minimageConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion
  )

  if(WIN32)
    install(FILES "${MINIMAGE_SHARED}" DESTINATION "${CMAKE_INSTALL_BINDIR}")
    install(FILES "${MINIMAGE_IMPLIB}" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  else()
    install(FILES "${MINIMAGE_SHARED}" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  endif()
  install(FILES "${MINIMAGE_STATIC}" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/include/minimage.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/minimage.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/minimage_abi.hpp"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  )
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/minimage.pc"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
  )
  install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/minimageConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/minimageConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/minimage"
  )
endif()
