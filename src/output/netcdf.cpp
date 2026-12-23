// C/C++
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// base
#include <configure.h>

// snap
#include <snap/coord/coordinate.hpp>
#include <snap/mesh/meshblock.hpp>
#include <snap/utils/log.hpp>

#include "output_utils.hpp"
#include "writer_core.hpp"

#ifdef NETCDFOUTPUT
#include <netcdf.h>
#endif

namespace snap {
#ifdef NETCDFOUTPUT
namespace {

// Every netCDF-C call of this writer goes through here: a failed call throws,
// naming the call, where it failed (`where`, only built on failure) and the
// netCDF reason, instead of leaving a corrupt file behind a clean exit (#429).
#define SNAP_NETCDF_CHECK(call, where)                                        \
  do {                                                                        \
    int status__ = (call);                                                    \
    if (status__ != NC_NOERR) {                                               \
      throw std::runtime_error(std::string(#call) + " failed on " + (where) + \
                               ": " + nc_strerror(status__));                 \
    }                                                                         \
  } while (false)

// "<file>" and, for a variable, ", variable '<name>'": the place of a failure
std::string nc_where(int f, int v) {
  std::string where = "netcdf id " + std::to_string(f);
  size_t len = 0;
  if (nc_inq_path(f, &len, nullptr) == NC_NOERR) {
    std::vector<char> path(len + 1, '\0');
    if (nc_inq_path(f, nullptr, path.data()) == NC_NOERR) where = path.data();
  }
  char name[NC_MAX_NAME + 1];
  if (v == NC_GLOBAL) return where + ", global attributes";
  if (nc_inq_varname(f, v, name) == NC_NOERR)
    return where + ", variable '" + name + "'";
  return where + ", variable id " + std::to_string(v);
}

void put_text(int f, int v, char const* key, std::string const& text) {
  SNAP_NETCDF_CHECK(nc_put_att_text(f, v, key, text.size(), text.c_str()),
                    nc_where(f, v) + ", attribute '" + key + "'");
}

// closes the file when a failed call throws, so the error does not leak it
struct OpenFile {
  int id = -1;
  ~OpenFile() {
    if (id >= 0) nc_close(id);
  }
  int release() { return std::exchange(id, -1); }
};

// NC_FLOAT keeps ~7 significant digits: a relative change below ~1e-7 in a
// field, or a time step below ~1e-7 * t, does not show in the file.
// `double_precision: true` on the output block writes NC_DOUBLE. The default
// casts to float here, so an overflow stays +inf: NetCDF is not asked to
// narrow, because that stores the float fill value.
struct Values {
  bool dbl;
  void put(int f, int v, torch::Tensor t, size_t const* start = nullptr,
           size_t const* count = nullptr) const {
    if (dbl)
      t = t.contiguous();
    else
      t = t.to(torch::kFloat32).contiguous();
    if (!start && dbl)
      SNAP_NETCDF_CHECK(nc_put_var_double(f, v, t.data_ptr<double>()),
                        nc_where(f, v));
    if (!start && !dbl)
      SNAP_NETCDF_CHECK(nc_put_var_float(f, v, t.data_ptr<float>()),
                        nc_where(f, v));
    if (start && dbl)
      SNAP_NETCDF_CHECK(
          nc_put_vara_double(f, v, start, count, t.data_ptr<double>()),
          nc_where(f, v));
    if (start && !dbl)
      SNAP_NETCDF_CHECK(
          nc_put_vara_float(f, v, start, count, t.data_ptr<float>()),
          nc_where(f, v));
  }
};

// The netcdf sink, or with `zarr` the nczarr sink (lane 2, CANOE-118..120):
// the same file, written as a Zarr v2 store through netCDF-C's NCZarr layer,
// one store per block (never combined), `time` of fixed length 1 (NCZarr in
// netCDF-C 4.8 has no unlimited dimension), uncompressed, and every field
// chunked as one full x1 column over a horizontal tile of at most 256 x 256
// (CANOE-115); the block's owner writes every chunk of its store.
class NetcdfSink : public Sink {
 public:
  explicit NetcdfSink(bool zarr = false) : zarr_(zarr) {}
  void begin_step(OutputOptionsImpl const& op, double time,
                  int file_number) override {
    time_ = time;
    file_number_ = file_number;
  }
  void write(WriteContext const& ctx, Frame const& fr,
             OutputOptionsImpl const& op) override;
  void combine(MeshBlockImpl* pmb, OutputOptionsImpl const& op,
               int file_number) override;
  void combine_arrival(MeshBlockImpl* pmb, OutputOptionsImpl const& op,
                       int file_number) override;

 private:
  bool zarr_ = false;
  double time_ = 0.;
  int file_number_ = 0;
};

void NetcdfSink::write(WriteContext const& ctx, Frame const& fr,
                       OutputOptionsImpl const& op) {
  auto pmb = ctx.block;
  int rank = ctx.rank;
  double time = time_;
  // <basename>.block<rank>.<fileid>.<XXXXX>.nc (.zarr: a store directory,
  // opened through an absolute file:// URL in NCZarr's zarr mode)
  char number[6];
  snprintf(number, sizeof(number), "%05d", file_number_);
  std::string fname = ctx.output_dir + "/" + ctx.basename + ".block" +
                      std::to_string(rank) + "." + op.file_id() + "." + number +
                      (zarr_ ? ".zarr" : ".nc");
  OpenFile file;
  make_output_dir(pmb);
  std::string const path =
      zarr_ ? "file://" + nczarr_path(op, fname) + "#mode=zarr,file" : fname;
  SNAP_NETCDF_CHECK(nc_create(path.c_str(), NC_NETCDF4, &file.id), fname);
  int const ifile = file.id;

  bool sl[3] = {!op.x1_slice().empty(), !op.x2_slice().empty(),
                !op.x3_slice().empty()};
  int nc[3] = {fr.ie - fr.is + 1, fr.je - fr.js + 1, fr.ke - fr.ks + 1};
  int nf[3];
  for (int d = 0; d < 3; ++d) nf[d] = nc[d] + (nc[d] > 1 && !sl[d]);
  // dimensions: time, then x<d> and its faces when it has cells or a slice
  int idt = -1, idx[3] = {-1, -1, -1}, idxf[3] = {-1, -1, -1};
  SNAP_NETCDF_CHECK(nc_def_dim(ifile, "time", zarr_ ? 1 : NC_UNLIMITED, &idt),
                    fname + ", dimension 'time'");
  for (int d = 0; d < 3; ++d) {
    std::string x = "x" + std::to_string(d + 1);
    SNAP_NETCDF_CHECK(nc_def_dim(ifile, x.c_str(), nc[d], &idx[d]),
                      fname + ", dimension '" + x + "'");
    if (nc[d] > 1 || sl[d])
      SNAP_NETCDF_CHECK(nc_def_dim(ifile, (x + "f").c_str(), nf[d], &idxf[d]),
                        fname + ", dimension '" + x + "f'");
  }

  auto [level, lx1, lx2, lx3, nb1, nb2, nb3, face, pcol, prow] = ctx.location;
  int loc[3] = {lx1, lx2, lx3}, nb[3] = {nb1, nb2, nb3};
  for (int d = 0; d < 3; ++d)
    if (sl[d]) loc[d] = 0, nb[d] = 1;
  bool cs = ctx.cubed_sphere;

  Values val{stream_is_double(op)};
  const nc_type nctype = val.dbl ? NC_DOUBLE : NC_FLOAT;
  int ivt = -1, ivx[3] = {-1, -1, -1}, ivxf[3] = {-1, -1, -1};
  SNAP_NETCDF_CHECK(nc_def_var(ifile, "time", nctype, 1, &idt, &ivt),
                    fname + ", variable 'time'");
  put_text(ifile, ivt, "axis", "T");
  put_text(ifile, ivt, "units", "s");
  put_text(ifile, ivt, "long_name", "time");

  std::string const hunits = horizontal_axis_units(ctx.coord_type);
  for (int d = 0; d < 3; ++d) {
    auto t = axis_text(d, hunits);
    SNAP_NETCDF_CHECK(
        nc_def_var(ifile, t.name.c_str(), nctype, 1, &idx[d], &ivx[d]),
        fname + ", variable '" + t.name + "'");
    put_text(ifile, ivx[d], "axis", t.axis);
    put_text(ifile, ivx[d], "units", t.units);
    put_text(ifile, ivx[d], "long_name", t.center);
    auto const& want = d == 0   ? op.x1_slice()
                       : d == 1 ? op.x2_slice()
                                : op.x3_slice();
    int pos[4] = {1, sl[d] ? int(want.size()) : nc[d] * nb[d],
                  (sl[d] ? fr.slice_offset[d] : nc[d] * loc[d]) + 1, 0};
    pos[3] = pos[2] + nc[d] - 1;
    if (cs && d > 0 && sl[d]) {  // the panels are laid out 3 x 2
      int offset = (d == 1 ? pcol : prow) * want.size();
      pos[1] *= d == 1 ? 3 : 2;
      pos[2] += offset;
      pos[3] += offset;
    }
    SNAP_NETCDF_CHECK(
        nc_put_att_int(ifile, ivx[d], "domain_decomposition", NC_INT, 4, pos),
        nc_where(ifile, ivx[d]) + ", attribute 'domain_decomposition'");
    if (nc[d] > 1 || sl[d]) {
      SNAP_NETCDF_CHECK(nc_def_var(ifile, (t.name + "f").c_str(), nctype, 1,
                                   &idxf[d], &ivxf[d]),
                        fname + ", variable '" + t.name + "f'");
      put_text(ifile, ivxf[d], "units", t.units);
      put_text(ifile, ivxf[d], "long_name", t.face);
      if (!sl[d]) pos[0]--, pos[2]--;
      SNAP_NETCDF_CHECK(
          nc_put_att_int(ifile, ivxf[d], "domain_decomposition", NC_INT, 4,
                         pos),
          nc_where(ifile, ivxf[d]) + ", attribute 'domain_decomposition'");
    }
  }

  // Count participating partitions, even when each owns a different number
  // of requested planes. This metadata also supports combining files later.
  auto count_blocks = [](std::vector<double> const& slices, double lower,
                         double upper, int nblocks) {
    if (slices.empty()) return nblocks;
    int count = 0;
    for (int b = 0; b < nblocks; ++b) {
      double lo = lower + b * (upper - lower) / nblocks;
      double hi = lo + (upper - lower) / nblocks;
      count += std::any_of(slices.begin(), slices.end(),
                           [=](double x) { return x >= lo && x < hi; });
    }
    return count;
  };
  auto co = ctx.coord;
  int nbtotal = count_blocks(op.x1_slice(), co->global_x1min(),
                             co->global_x1max(), ctx.layout_nb[0]) *
                count_blocks(op.x2_slice(), co->global_x2min(),
                             co->global_x2max(), ctx.layout_nb[1]) *
                count_blocks(op.x3_slice(), co->global_x3min(),
                             co->global_x3max(), ctx.layout_nb[2]);
  if (cs) nbtotal *= 6;
  SNAP_NETCDF_CHECK(
      nc_put_att_int(ifile, NC_GLOBAL, "NumFilesInSet", NC_INT, 1, &nbtotal),
      fname + ", attribute 'NumFilesInSet'");

  // file axes are (time, x1, x3, x2); a face grid swaps in its face axis
  auto pmeta = MetadataTable::GetInstance();
  std::vector<int> var_ids;
  for (auto const& f : fr.fields) {
    auto [ndim, dims] = field_dims(fr.kind(f), idt, idx, idxf);
    for (auto const& raw_name : f.names()) {
      int iv;
      SNAP_NETCDF_CHECK(
          nc_def_var(ifile, sanitize_netcdf_name(raw_name).c_str(), nctype,
                     ndim, dims.data(), &iv),
          fname + ", variable '" + raw_name + "'");
      if (zarr_) {
        // one record, the whole x1 extent, at most 256 x 256 horizontally
        std::vector<size_t> chunk(ndim);
        for (int i = 0; i < ndim; ++i) {
          size_t len = 0;
          SNAP_NETCDF_CHECK(nc_inq_dimlen(ifile, dims[i], &len), fname);
          chunk[i] = dims[i] == idt ? 1
                     : dims[i] == idx[0] || dims[i] == idxf[0]
                         ? len
                         : std::min(len, size_t(256));
        }
        SNAP_NETCDF_CHECK(
            nc_def_var_chunking(ifile, iv, NC_CHUNKED, chunk.data()),
            fname + ", variable '" + raw_name + "'");
      }
      auto attr = pmeta->GetUnits(raw_name);
      if (attr != "") put_text(ifile, iv, "units", attr);
      attr = pmeta->GetLongName(raw_name);
      if (attr != "") put_text(ifile, iv, "long_name", attr);
      var_ids.push_back(iv);
    }
  }
  SNAP_NETCDF_CHECK(nc_enddef(ifile), fname);

  size_t start[4] = {0, 0, 0, 0}, one = 1;
  val.put(ifile, ivt, torch::tensor({time}, torch::kFloat64), start, &one);

  // coordinates: the cells (or the selected ones) and their faces; x2 and x3
  // of a cubed-sphere panel shift by its place in the 3 x 2 layout
  int lo[3] = {fr.is, fr.js, fr.ks}, hi[3] = {fr.ie, fr.je, fr.ke};
  double shift[3] = {0., pcol * M_PI / 2., prow * M_PI / 2.};
  torch::Tensor cv[3] = {ctx.x1v, ctx.x2v, ctx.x3v};
  torch::Tensor cf[3] = {ctx.x1f, ctx.x2f, ctx.x3f};
  for (int d = 0; d < 3; ++d) {
    for (int face_axis = 0; face_axis < 2; ++face_axis) {
      if (face_axis && !(nc[d] > 1 || sl[d])) continue;
      auto x = (face_axis ? cf[d] : cv[d])
                   .to(torch::kCPU, torch::kFloat64)
                   .contiguous();
      auto const* xp = x.data_ptr<double>();
      std::vector<double> v;
      for (int i = lo[d]; i <= hi[d] + (face_axis && !sl[d]); ++i)
        v.push_back(d ? xp[sl[d] ? fr.slice[d][i] : i] + shift[d]
                      : xp[sl[d] ? fr.slice[d][i] : i]);
      val.put(ifile, face_axis ? ivxf[d] : ivx[d],
              torch::tensor(v, torch::kFloat64));
    }
  }

  size_t count[4];
  auto iv = var_ids.begin();
  for (auto const& f : fr.fields) {
    char k = fr.kind(f);
    int n0 = k == '1' ? nf[0] : nc[0], n2 = k == '3' ? nf[2] : nc[2],
        n1 = k == '2' ? nf[1] : nc[1];
    if (k == 'p')
      count[0] = 1, count[1] = nc[2], count[2] = nc[1];
    else
      count[0] = 1, count[1] = k == 'f' ? nf[0] : n0, count[2] = n2,
      count[3] = n1;
    for (int n = 0; n < f.nvar(); ++n)
      val.put(ifile, *iv++, fr.pack(f, n), start, count);
  }
  SNAP_NETCDF_CHECK(nc_close(file.release()), fname);
}

// an nczarr store stays per block: nothing to combine (CANOE-118)
void NetcdfSink::combine(MeshBlockImpl* pmb, OutputOptionsImpl const& op,
                         int file_number) {
  if (!zarr_) combine_netcdf_blocks_on_root(pmb, op, file_number);
}

void NetcdfSink::combine_arrival(MeshBlockImpl* pmb,
                                 OutputOptionsImpl const& op, int file_number) {
  if (!zarr_) combine_netcdf_blocks(pmb, op, file_number);
}

#undef SNAP_NETCDF_CHECK
}  // namespace

std::shared_ptr<Sink> make_netcdf_sink() {
  return std::make_shared<NetcdfSink>();
}
#ifdef NCZARROUTPUT
std::shared_ptr<Sink> make_nczarr_sink(OutputOptionsImpl const&) {
  return std::make_shared<NetcdfSink>(true);
}
#endif
#else
namespace {
// NETCDF=OFF: a netcdf output writes nothing; the stream's open says so once
// per process instead of leaving the deck's frames silently unwritten
class NoNetcdfSink : public Sink {
 public:
  void open(OutputOptionsImpl const&) override {
    static bool warned = false;
    if (warned) return;
    warned = true;
    SINFO(NetcdfOutput) << "netcdf output requested but this build has "
                           "NETCDF=OFF: nothing is written"
                        << std::endl;
  }
  void write(WriteContext const&, Frame const&,
             OutputOptionsImpl const&) override {}
};
}  // namespace

std::shared_ptr<Sink> make_netcdf_sink() {
  return std::make_shared<NoNetcdfSink>();
}
#endif  // NETCDFOUTPUT

#ifndef NCZARROUTPUT
std::shared_ptr<Sink> make_nczarr_sink(OutputOptionsImpl const&) {
  throw std::runtime_error("Output type 'nczarr' requires NCZARR=ON.");
}
#endif
}  // namespace snap
