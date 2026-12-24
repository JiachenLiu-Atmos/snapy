// NCZARR=ON configure probe (lane 2, CANOE-120): the netCDF-C that snapy links
// must create a Zarr v2 store the way the nczarr sink does (an absolute
// file:// URL in zarr mode, a fixed-length dimension, a chunked float
// variable), write it, close it and read the values back. Exit 0 on success.
#include <netcdf.h>
#include <stdio.h>
#include <string.h>

#define CHECK(call)                                               \
  do {                                                            \
    int s_ = (call);                                              \
    if (s_ != NC_NOERR) {                                         \
      fprintf(stderr, "%s failed: %s\n", #call, nc_strerror(s_)); \
      return 1;                                                   \
    }                                                             \
  } while (0)

int main(int argc, char** argv) {
  char url[4096];
  int nc, dt, dx, v;
  size_t chunk[2] = {1, 2}, start[2] = {0, 0}, count[2] = {1, 4};
  float out[4] = {0.5f, 1.5f, 2.5f, 3.5f}, in[4] = {0, 0, 0, 0};
  if (argc < 2) return 2;
  snprintf(url, sizeof(url), "file://%s#mode=zarr,file", argv[1]);
  printf("%s\n", nc_inq_libvers());
  CHECK(nc_create(url, NC_NETCDF4 | NC_CLOBBER, &nc));
  CHECK(nc_def_dim(nc, "time", 1, &dt));
  CHECK(nc_def_dim(nc, "x", 4, &dx));
  int dims[2] = {dt, dx};
  CHECK(nc_def_var(nc, "v", NC_FLOAT, 2, dims, &v));
  CHECK(nc_def_var_chunking(nc, v, NC_CHUNKED, chunk));
  CHECK(nc_enddef(nc));
  CHECK(nc_put_vara_float(nc, v, start, count, out));
  CHECK(nc_close(nc));
  CHECK(nc_open(url, NC_NOWRITE, &nc));
  CHECK(nc_inq_varid(nc, "v", &v));
  CHECK(nc_get_vara_float(nc, v, start, count, in));
  CHECK(nc_close(nc));
  return memcmp(in, out, sizeof(out)) == 0 ? 0 : 3;
}
