# define default parameters

set_if_empty(NMASS 0)

# cuda options
if(CUDA)
  set(CUDA_OPTION "USE_CUDA")
else()
  set(CUDA_OPTION "NOT_USE_CUDA")
endif()

# ucx options
if(UCX)
  set(UCX_OPTION "USE_UCX")
else()
  set(UCX_OPTION "NOT_USE_UCX")
endif()

# netcdf options
if(NOT NETCDF OR NOT DEFINED NETCDF)
  set(NETCDF_OPTION "NO_NETCDFOUTPUT")
else()
  set(NETCDF_OPTION "NETCDFOUTPUT")
  find_package(NetCDF REQUIRED)
endif()

# nczarr options (lane 2): the netcdf sink writing Zarr v2 stores through
# netCDF-C's NCZarr layer. Needs NETCDF=ON and netCDF-C >= 4.8.1 built with
# NCZarr (netcdf_meta.h), and a probe that writes and reads a store as the
# sink does (CANOE-120)
if(NOT NCZARR OR NOT DEFINED NCZARR)
  set(NCZARR_OPTION "NO_NCZARROUTPUT")
else()
  if(NOT NETCDF)
    message(FATAL_ERROR "NCZARR=ON requires NETCDF=ON")
  endif()
  find_file(_nc_meta netcdf_meta.h PATHS ${NETCDF_INCLUDES} NO_DEFAULT_PATH)
  if(NOT _nc_meta)
    message(FATAL_ERROR "NCZARR=ON: netcdf_meta.h not found in ${NETCDF_INCLUDES}")
  endif()
  file(STRINGS ${_nc_meta} _nc_lines
       REGEX "#define NC_(VERSION_MAJOR|VERSION_MINOR|VERSION_PATCH|HAS_NCZARR) ")
  foreach(_key VERSION_MAJOR VERSION_MINOR VERSION_PATCH HAS_NCZARR)
    string(REGEX MATCH "NC_${_key} +([0-9]+)" _m "${_nc_lines}")
    set(_nc_${_key} "${CMAKE_MATCH_1}")
  endforeach()
  set(_nc_version
      "${_nc_VERSION_MAJOR}.${_nc_VERSION_MINOR}.${_nc_VERSION_PATCH}")
  if(NOT _nc_HAS_NCZARR EQUAL 1 OR _nc_version VERSION_LESS 4.8.1)
    message(FATAL_ERROR "NCZARR=ON needs netCDF-C >= 4.8.1 built with NCZarr; "
                        "found ${_nc_version}, NC_HAS_NCZARR=${_nc_HAS_NCZARR}")
  endif()
  try_run(_nczarr_run _nczarr_compile ${CMAKE_BINARY_DIR}/nczarr_probe
          ${CMAKE_CURRENT_LIST_DIR}/nczarr_probe.c
          CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${NETCDF_INCLUDES}"
          LINK_LIBRARIES ${NETCDF_LIBRARIES_C}
          COMPILE_OUTPUT_VARIABLE _nczarr_cout
          RUN_OUTPUT_VARIABLE _nczarr_rout
          ARGS ${CMAKE_BINARY_DIR}/nczarr_probe/store.zarr)
  if(NOT _nczarr_compile OR NOT _nczarr_run EQUAL 0)
    message(FATAL_ERROR "NCZARR=ON: netCDF-C ${_nc_version} failed the NCZarr "
                        "store probe:\n${_nczarr_cout}${_nczarr_rout}")
  endif()
  message(STATUS "NCZarr output: netCDF-C ${_nc_version}, store probe passed")
  set(NCZARR_OPTION "NCZARROUTPUT")
endif()

# adios2 options
if(NOT ADIOS2 OR NOT DEFINED ADIOS2)
  set(ADIOS2_OPTION "NO_ADIOS2OUTPUT")
else()
  set(ADIOS2_OPTION "ADIOS2OUTPUT")
  find_package(ADIOS2 REQUIRED COMPONENTS CXX)
  set(ADIOS2_LIBRARIES adios2::cxx11)
endif()

# pnetcdf options
if(NOT PNETCDF OR NOT DEFINED PNETCDF)
  set(PNETCDF_OPTION "NO_PNETCDFOUTPUT")
else()
  set(PNETCDF_OPTION "PNETCDFOUTPUT")
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c
            "import pinc; print(pinc.include_dir); print(pinc.library_dir / 'libpinc.so')"
    OUTPUT_VARIABLE _pinc_info
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _pinc_probe)
  if(NOT _pinc_probe EQUAL 0)
    message(FATAL_ERROR
            "PNETCDF=ON now requires Python package 'pinc' in ${Python3_EXECUTABLE}")
  endif()
  string(REPLACE "\n" ";" _pinc_lines "${_pinc_info}")
  list(GET _pinc_lines 0 PNETCDF_INCLUDE_DIR)
  list(GET _pinc_lines 1 PNETCDF_LIBRARY)
  set(PNETCDF_LIBRARIES "${PNETCDF_LIBRARY}")
endif()
