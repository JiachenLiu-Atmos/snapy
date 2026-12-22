// ADIOS2 sink (lane 5 of the output-formats campaign): one BP5 (or SST)
// stream per output entry and process, one ADIOS2 step per write (the step is
// the time axis), every local block Put at its global offset, no combine.
// Serial ADIOS2 build: each process writes its own stream with every block's
// global Shape/Start/Count recorded in the variable, so a reader assembles the
// processes without a combine pass. Cells are [x1, x3, x2]; on the cubed
// sphere every global array carries a face axis, [x1, face, x3, x2], with lon
// and lat as [face, x3, x2] arrays (CANOE-108); the 3 x 2 panel mosaic stays
// in the netcdf and pnetcdf files only.
//
// The stream follows the output stream of writer_core (one per output entry
// per process, shared by the process's local blocks): the engine opens at the
// first contributing block's write, `begin_step` carries the step's time and
// file number, every contributing local block Puts its region, and `end_step`
// (once per step on every process, after its real local blocks checked in,
// the tail process of an uneven decomposition included) commits the step with
// EndStep. Beside the stream a `<stream>.index.json` (written atomically after
// the first step) records the process, the layout and, per local block, its
// rank, local index, face and every variable's start and count; the global
// shapes sit there once per variable. The same values sit on the stream as
// attributes (`layout`, `time_axis`, `precision`, `process`, `block_ranks`,
// `faces`; per variable `<name>/global_shape`; per block `<name>/r<rank>/start`
// and `<name>/r<rank>/count`).
//
// Deck: `type: adios2`, `engine: BP5|SST` (default BP5), `engine_params` for
// the engine's own parameters, `precision: float32|float64` (float32 default).
// The table row of the type (writer_core.cpp) takes the frame as loaded,
// device-resident included: with an ADIOS2 built with CUDA every field is Put
// from the device it lives on, otherwise the sink copies it to the host first.
// Refused at setup when the build has ADIOS2=OFF (make_adios2_sink throws), and
// here when `include_ghost_zones` is on (the ghost rows of neighbouring blocks
// would overlap in the global array).

// C/C++
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

// snap
#include <configure.h>

#include <snap/mesh/meshblock.hpp>

#include "output_type.hpp"
#include "writer_core.hpp"

#ifdef ADIOS2OUTPUT
#include <adios2.h>
#ifdef ADIOS2_HAVE_GPU_SUPPORT
#include <torch/cuda.h>
#endif
#endif

namespace snap {

#ifdef ADIOS2OUTPUT
namespace {

class Adios2Sink : public Sink {
 public:
  explicit Adios2Sink(OutputOptionsImpl const& op) {
    if (op.include_ghost_zones())
      throw std::runtime_error(
          "Output type 'adios2' does not accept include_ghost_zones: the "
          "ghost rows of neighbouring blocks overlap in the global array");
    engine_name_ = op.engine().empty() ? "BP5" : op.engine();
    if (engine_name_ != "BP5" && engine_name_ != "SST")
      throw std::runtime_error(
          "Output type 'adios2': engine must be BP5 or "
          "SST, got '" +
          engine_name_ + "'");
    double_ = stream_is_double(op);
  }

  ~Adios2Sink() override {
    if (engine_) engine_.Close();
  }

  void begin_step(OutputOptionsImpl const& op, double time,
                  int file_number) override {
    time_ = time;
    file_number_ = file_number;
  }
  void write(WriteContext const& ctx, Frame const& fr,
             OutputOptionsImpl const& op) override;
  void end_step(OutputOptionsImpl const& op) override;
  void close(OutputOptionsImpl const& op) override {
    if (engine_) engine_.Close();
    engine_ = adios2::Engine();
  }

 private:
  //! a variable as one block writes it: global shape (empty when the
  //! variable is block-local), start and count
  struct Region {
    adios2::Dims shape, start, count;
  };
  //! one local block of this process's stream
  struct BlockMeta {
    int rank = 0, local = 0, face = -1;
    bool coords_written = false;
    std::map<std::string, Region> vars;
  };

  //! open at the first write; on a restart `file_number_` (the restored
  //! counter) selects the stored steps to keep (see AppendAfterSteps) and
  //! `time_` is that write's time, checked against the last kept step
  void open_engine(WriteContext const& ctx, OutputOptionsImpl const& op);
  //! BeginStep and the step's `time` and `file_number` scalars
  void start_step();
  //! Put t (host, or device memory when ADIOS2 has GPU support) deferred;
  //! the buffer handed to Put stays alive in keep_ until EndStep
  template <typename T>
  void put(adios2::Variable<T> var, torch::Tensor t);
  //! the variable `name` (defined on first use), its region for this block,
  //! and the deferred Put of t in the stream's precision
  void put_region(std::string const& name, Region const& r, torch::Tensor t,
                  BlockMeta& block);
  //! the block's cell-centre coordinates (and lon/lat on the sphere), once
  void write_coordinates(WriteContext const& ctx, Frame const& fr,
                         int const nc[3], size_t const ext[3],
                         size_t const off[3], bool const sl[3],
                         BlockMeta& block);
  //! the stream-level, per-variable and per-block attributes, once, before
  //! the first EndStep (so a reader of step 0 sees them)
  void define_attributes();
  //! `<stream>.index.json` beside the stream, written to a temporary name and
  //! renamed, once the first step is committed
  void write_index_file();

  std::string engine_name_;
  std::string fname_;
  std::unique_ptr<adios2::ADIOS> adios_;
  adios2::IO io_;
  adios2::Engine engine_;
  bool double_ = false;
  bool cs_ = false;
  int process_ = 0;
  double time_ = 0.;
  int file_number_ = 0;
  bool in_step_ = false;
  bool attrs_defined_ = false;
  bool index_written_ = false;
  std::map<int, BlockMeta> blocks_;  //!< by block rank
  std::map<std::string, adios2::Dims> global_shape_;
  std::vector<torch::Tensor> keep_;  //!< deferred Put buffers, until EndStep
};

std::string json_escape(std::string const& s) {
  std::string out;
  for (char c : s) {
    if (c == '\\' || c == '"') out += '\\';
    out += c;
  }
  return out;
}
std::string json_dims(adios2::Dims const& d) {
  std::string s = "[";
  for (size_t i = 0; i < d.size(); ++i)
    s += (i ? ", " : "") + std::to_string(d[i]);
  return s + "]";
}
std::vector<int64_t> as_i64(adios2::Dims const& d) {
  return std::vector<int64_t>(d.begin(), d.end());
}

void Adios2Sink::define_attributes() {
  io_.DefineAttribute<std::string>(
      "layout", std::string(cs_ ? "cubed-sphere" : "cartesian"));
  io_.DefineAttribute<std::string>("time_axis", std::string("adios2 step"));
  io_.DefineAttribute<std::string>(
      "precision", std::string(double_ ? "float64" : "float32"));
  io_.DefineAttribute<int64_t>("process", int64_t(process_));
  std::vector<int64_t> ranks, faces;
  for (auto const& [rank, b] : blocks_) {
    ranks.push_back(rank);
    faces.push_back(cs_ ? b.face : -1);
  }
  io_.DefineAttribute<int64_t>("block_ranks", ranks.data(), ranks.size());
  io_.DefineAttribute<int64_t>("faces", faces.data(), faces.size());
  for (auto const& [name, shape] : global_shape_) {
    if (shape.empty()) continue;
    auto gs = as_i64(shape);
    io_.DefineAttribute<int64_t>("global_shape", gs.data(), gs.size(), name);
  }
  // per block: <name>/r<rank>/start and <name>/r<rank>/count
  for (auto const& [rank, b] : blocks_) {
    std::string const tag = "r" + std::to_string(rank) + "/";
    for (auto const& [name, r] : b.vars) {
      auto st = as_i64(r.start), ct = as_i64(r.count);
      if (!r.shape.empty())
        io_.DefineAttribute<int64_t>(tag + "start", st.data(), st.size(), name);
      io_.DefineAttribute<int64_t>(tag + "count", ct.data(), ct.size(), name);
    }
  }
}

void Adios2Sink::write_index_file() {
  std::string path = fname_.substr(0, fname_.size() - 3) + ".index.json";
  std::ostringstream o;
  o << "{\n  \"stream\": \"" << json_escape(fname_) << "\",\n"
    << "  \"engine\": \"" << engine_name_ << "\",\n"
    << "  \"process\": " << process_ << ",\n"
    << "  \"layout\": \"" << (cs_ ? "cubed-sphere" : "cartesian") << "\",\n"
    << "  \"time\": \"adios2 step\",\n"
    << "  \"precision\": \"" << (double_ ? "float64" : "float32") << "\",\n"
    << "  \"variables\": {\n";
  bool first = true;
  for (auto const& [name, shape] : global_shape_) {
    o << (first ? "" : ",\n") << "    \"" << json_escape(name)
      << "\": {\"global_shape\": " << json_dims(shape) << "}";
    first = false;
  }
  o << "\n  },\n  \"blocks\": [\n";
  first = true;
  for (auto const& [rank, b] : blocks_) {
    o << (first ? "" : ",\n") << "    {\"rank\": " << rank
      << ", \"local_block\": " << b.local
      << ", \"face\": " << (cs_ ? std::to_string(b.face) : std::string("null"))
      << ", \"variables\": {\n";
    bool firstv = true;
    for (auto const& [name, r] : b.vars) {
      o << (firstv ? "" : ",\n") << "      \"" << json_escape(name)
        << "\": {\"start\": " << json_dims(r.start)
        << ", \"count\": " << json_dims(r.count) << "}";
      firstv = false;
    }
    o << "\n    }}";
    first = false;
  }
  o << "\n  ]\n}\n";
  std::string tmp = path + ".tmp";
  {
    std::ofstream f(tmp);
    if (!f)
      throw std::runtime_error("Output type 'adios2': cannot write " + tmp);
    f << o.str();
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0)
    throw std::runtime_error("Output type 'adios2': cannot rename " + tmp +
                             " to " + path);
}

template <typename T>
void Adios2Sink::put(adios2::Variable<T> var, torch::Tensor t) {
#ifdef ADIOS2_HAVE_GPU_SUPPORT
  if (t.is_cuda()) {
    // the kernels that produced t run on torch's current stream; ADIOS2
    // copies on the default stream, so finish them first
    torch::cuda::synchronize(t.device().index());
    // ADIOS2 (2.10) takes a GPU buffer for column-major and reverses the
    // dims of a variable whose layout is still Auto; a contiguous torch
    // tensor is row-major, so pin the layout before the memory space
    var.SetArrayLayout(adios2::ArrayOrdering::RowMajor);
    var.SetMemorySpace(adios2::MemorySpace::GPU);
    keep_.push_back(t);
    engine_.Put(var, keep_.back().data_ptr<T>());
    return;
  }
#else
  // an ADIOS2 without GPU support takes the host copy
  if (t.is_cuda()) t = t.to(torch::kCPU).contiguous();
#endif
  var.SetMemorySpace(adios2::MemorySpace::Host);
  keep_.push_back(t);
  engine_.Put(var, keep_.back().data_ptr<T>());
}

void Adios2Sink::put_region(std::string const& name, Region const& r,
                            torch::Tensor t, BlockMeta& block) {
  block.vars[name] = r;
  global_shape_[name] = r.shape;
  if (double_) {
    auto var = io_.InquireVariable<double>(name);
    if (!var) var = io_.DefineVariable<double>(name, r.shape, r.start, r.count);
    // several local blocks Put the same variable in one step, each at its
    // own region: the selection is taken at the Put
    if (!r.shape.empty()) var.SetSelection({r.start, r.count});
    put(var, t.to(torch::kFloat64).contiguous());
  } else {
    auto var = io_.InquireVariable<float>(name);
    if (!var) var = io_.DefineVariable<float>(name, r.shape, r.start, r.count);
    if (!r.shape.empty()) var.SetSelection({r.start, r.count});
    put(var, t.to(torch::kFloat32).contiguous());
  }
}

void Adios2Sink::open_engine(WriteContext const& ctx,
                             OutputOptionsImpl const& op) {
  auto layout = ctx.block->options->layout();
  process_ = layout->owner_process_rank(ctx.rank);
  cs_ = ctx.cubed_sphere;
  make_output_dir(ctx.block);
  // <basename>.<fileid>[.r<process>].bp ; one stream per output entry and
  // process, shared by the process's local blocks
  std::string fname =
      ctx.output_dir + "/" + ctx.basename + "." + op.file_id() +
      (layout->process_world_size() > 1 ? ".r" + std::to_string(process_)
                                        : "") +
      ".bp";
  adios_ = std::make_unique<adios2::ADIOS>();
  io_ = adios_->DeclareIO("snapy." + op.file_id());
  io_.SetEngine(engine_name_);
  if (engine_name_ == "SST") {
    // no reader: neither wait nor fail; a slow reader cannot stall the model
    io_.SetParameters({{"RendezvousReaderCount", "0"},
                       {"QueueLimit", "3"},
                       {"QueueFullPolicy", "Discard"},
                       {"ReserveQueueLimit", "1"},
                       {"MarshalMethod", "BP5"}});
  }
  // the deck's engine parameters, over the defaults above
  for (auto const& [key, value] : op.engine_params())
    io_.SetParameter(key, value);
  // BP5 appends on a restart; SST is a live stream and always starts fresh.
  // The writer numbers every record it emits (file_number), and the restart
  // file restores that counter, so the store keeps exactly the first
  // file_number records (AppendAfterSteps) and the engine appends after
  // them: records beyond the counter were written by the run that died and
  // are overwritten by the replay, as the netcdf file-number overwrite does.
  // Step i of the store therefore always carries file_number i; if the
  // schedule fires again at the resume point the duplicate time appears in
  // BP5 exactly as it appears in the netcdf numbering.
  auto mode = adios2::Mode::Write;
  if (engine_name_ == "BP5") {
    std::ifstream probe(fname + "/md.idx");
    if (probe.good()) {
      size_t keep = 0;
      {
        adios2::ADIOS reader;
        auto rio = reader.DeclareIO("snapy.probe." + op.file_id());
        rio.SetEngine("BP5");
        auto reng = rio.Open(fname, adios2::Mode::ReadRandomAccess);
        auto tv = rio.InquireVariable<double>("time");
        auto fv = rio.InquireVariable<int>("file_number");
        size_t nsteps = tv ? tv.Steps() : 0;
        if (file_number_ < 0 || size_t(file_number_) > nsteps) {
          reng.Close();
          throw std::runtime_error(
              "Output type 'adios2': the restart counter is " +
              std::to_string(file_number_) + " but " + fname + " holds " +
              std::to_string(nsteps) +
              " steps; the store is short of the restart file");
        }
        keep = size_t(file_number_);
        if (keep > 0) {
          // consistency: the last kept record precedes or coincides with
          // this (first resumed) write and carries counter keep - 1
          double tlast = 0.0;
          int flast = -1;
          tv.SetStepSelection({keep - 1, 1});
          reng.Get(tv, &tlast, adios2::Mode::Sync);
          if (fv) {
            fv.SetStepSelection({keep - 1, 1});
            reng.Get(fv, &flast, adios2::Mode::Sync);
          }
          double eps = 1e-9 * std::max(1.0, std::abs(time_));
          if (tlast > time_ + eps || (fv && flast != file_number_ - 1)) {
            reng.Close();
            throw std::runtime_error(
                "Output type 'adios2': restart keeps " + std::to_string(keep) +
                " stored steps of " + fname +
                " but the last kept step has time " + std::to_string(tlast) +
                " (this write: " + std::to_string(time_) +
                ") and file_number " + std::to_string(flast) + " (expected " +
                std::to_string(file_number_ - 1) + ")");
          }
        }
        reng.Close();
      }
      io_.SetParameter("AppendAfterSteps", std::to_string(keep));
      mode = adios2::Mode::Append;
    }
  }
  fname_ = fname;
  engine_ = io_.Open(fname, mode);
}

void Adios2Sink::start_step() {
  engine_.BeginStep();
  if (!io_.InquireVariable<double>("time")) io_.DefineVariable<double>("time");
  engine_.Put(io_.InquireVariable<double>("time"), time_);
  if (!io_.InquireVariable<int>("file_number"))
    io_.DefineVariable<int>("file_number");
  engine_.Put(io_.InquireVariable<int>("file_number"), file_number_);
  in_step_ = true;
}

void Adios2Sink::write_coordinates(WriteContext const& ctx, Frame const& fr,
                                   int const nc[3], size_t const ext[3],
                                   size_t const off[3], bool const sl[3],
                                   BlockMeta& block) {
  // the block's cell centres along each axis at their global offsets; their
  // type follows the stream precision, as the netcdf coordinates do. On the
  // sphere x2 and x3 are the panel-local angles (the same on every face,
  // every panel's block writes them at the same offsets) and lon/lat follow
  // as [face, x3, x2] arrays.
  torch::Tensor const cv[3] = {ctx.x1v, ctx.x2v, ctx.x3v};
  int const lo[3] = {fr.is, fr.js, fr.ks};
  for (int d = 0; d < 3; ++d) {
    std::string name = "x" + std::to_string(d + 1);
    auto x = cv[d].to(torch::kCPU, torch::kFloat64).contiguous();
    std::vector<double> v;
    auto const* xp = x.data_ptr<double>();
    for (int i = lo[d]; i < lo[d] + nc[d]; ++i)
      v.push_back(xp[sl[d] ? fr.slice[d][i] : i]);
    Region r{{ext[d]}, {off[d]}, {size_t(nc[d])}};
    put_region(name, r, torch::tensor(v, torch::kFloat64), block);
  }
  if (cs_) {
    // CANOE-108: lon and lat of the cell centres as [face, x3, x2] global
    // arrays in the stream's precision, from the panel's longitude/latitude
    // the coordinate registers at reset (this block's interior)
    auto bufs = std::dynamic_pointer_cast<torch::nn::Module>(ctx.block->pcoord)
                    ->named_buffers();
    std::vector<int64_t> jdx, kdx;  // int64_t: long long on macOS
    for (int j = fr.js; j < fr.js + nc[1]; ++j)
      jdx.push_back(sl[1] ? fr.slice[1][j] : j);
    for (int k = fr.ks; k < fr.ks + nc[2]; ++k)
      kdx.push_back(sl[2] ? fr.slice[2][k] : k);
    auto ji = torch::tensor(jdx, torch::kLong);
    auto ki = torch::tensor(kdx, torch::kLong);
    Region r{{6, ext[2], ext[1]},
             {size_t(block.face), off[2], off[1]},
             {1, size_t(nc[2]), size_t(nc[1])}};
    std::pair<std::string, std::string> const ll[2] = {{"lon", "longitude"},
                                                       {"lat", "latitude"}};
    for (auto const& [name, key] : ll) {
      auto t = bufs[key]
                   .squeeze(-1)
                   .to(torch::kCPU, torch::kFloat64)
                   .index_select(0, ki)
                   .index_select(1, ji)
                   .contiguous();
      put_region(name, r, t, block);
    }
  }
  block.coords_written = true;
}

void Adios2Sink::write(WriteContext const& ctx, Frame const& fr,
                       OutputOptionsImpl const& op) {
  if (!engine_) open_engine(ctx, op);
  if (!in_step_) start_step();
  auto layout = ctx.block->options->layout();
  auto& block = blocks_[ctx.rank];
  block.rank = ctx.rank;
  block.local = layout->local_block_index(ctx.rank);
  auto [level, lx1, lx2, lx3, nb1, nb2, nb3, face, pcol, prow] = ctx.location;
  block.face = cs_ ? face : -1;
  bool const sl[3] = {!op.x1_slice().empty(), !op.x2_slice().empty(),
                      !op.x3_slice().empty()};
  int const nc[3] = {fr.ie - fr.is + 1, fr.je - fr.js + 1, fr.ke - fr.ks + 1};
  int loc[3] = {lx1, lx2, lx3}, nb[3] = {nb1, nb2, nb3};
  for (int d = 0; d < 3; ++d)
    if (sl[d]) loc[d] = 0, nb[d] = 1;
  // CANOE-108 (Q2): on the cubed sphere every global array carries a face
  // axis, [x1, face, x3, x2], and a block's x2/x3 indices are panel-local;
  // output_block_location folds the panels 3 x 2 for netcdf, undone here
  if (cs_) {
    if (!sl[1]) nb[1] /= 3, loc[1] -= pcol * nb[1];
    if (!sl[2]) nb[2] /= 2, loc[2] -= prow * nb[2];
  }
  // the global extent of each axis and where this block's cells start on
  // it. A sliced axis holds the requested planes in deck order, so its
  // extent is the number of planes asked for and a block starts after the
  // planes asked for below its lower edge (Frame::transform's slice_offset),
  // as the netcdf domain_decomposition records them; a block the slice
  // misses writes nothing (transform returned false). On the cubed sphere a
  // sliced x2/x3 is panel-local, like the face axis it sits beside.
  std::vector<double> const* want[3] = {&op.x1_slice(), &op.x2_slice(),
                                        &op.x3_slice()};
  size_t ext[3], off[3];
  for (int d = 0; d < 3; ++d) {
    ext[d] = sl[d] ? want[d]->size() : size_t(nc[d] * nb[d]);
    off[d] = sl[d] ? size_t(fr.slice_offset[d]) : size_t(nc[d] * loc[d]);
  }
  if (!block.coords_written)
    write_coordinates(ctx, fr, nc, ext, off, sl, block);

  // fields: cells ('c') as one global array [x1, x3, x2], or [x1, face, x3,
  // x2] on the cubed sphere; every other kind (face grids, columns, planes,
  // scalars) as a block-local array for now
  for (auto const& f : fr.fields) {
    char k = fr.kind(f);
    // on the sphere the frame also carries the panel's lon/lat as planes
    // (load_hydro_output_data); the stream has them once as [face, x3, x2]
    // from the coordinate, so the planes are not written a second time
    if (cs_ && k == 'p' && f.names().size() == 1 &&
        (f.names().front() == "lon" || f.names().front() == "lat"))
      continue;
    // horizontal face grids on the cubed sphere are refused by name until a
    // per-panel face axis is designed (CANOE-114 ruling; no registered field
    // uses them today: *_flux grids are CCF, kind '1')
    if (cs_ && (k == '2' || k == '3'))
      throw std::runtime_error(
          "Output type 'adios2': field '" + f.names().front() +
          "' lives on an x" + std::string(1, k) +
          " face grid, which is not written on the cubed sphere: the "
          "per-panel face axis for x2/x3 face grids is not designed");
    // a face axis holds one point more than its cells, except along a
    // sliced axis, where pack writes the faces of the selected cells only
    size_t const f1 = (k == '1' || k == 'f') && !sl[0];
    size_t const f2 = k == '2' && !sl[1], f3 = k == '3' && !sl[2];
    std::array<size_t, 3> count;
    if (k == 'p')
      count = {1, size_t(nc[2]), size_t(nc[1])};
    else
      count = {size_t(nc[0]) + f1, size_t(nc[2]) + f3, size_t(nc[1]) + f2};
    Region r;
    r.count = adios2::Dims(count.begin(), count.end());
    // cells and (off the sphere) face grids are one global array: a face
    // axis holds nc*nb + 1 points, each block writes its nc + 1 faces from
    // nc*loc, so neighbours overlap on the one shared face and write the
    // same value twice, as the netcdf combine does; columns, planes and
    // scalars stay block-local for now; on the cubed sphere the global
    // arrays carry the face axis, [x1, face, x3, x2], the x1 face grid
    // included, and the x2/x3 face grids are refused above
    bool global = k == 'c' || k == '1' || (!cs_ && (k == '2' || k == '3'));
    if (global && cs_) {
      r.shape = {ext[0] + f1, 6, ext[2], ext[1]};
      r.start = {off[0], size_t(face), off[2], off[1]};
      r.count = {count[0], 1, count[1], count[2]};
    } else if (global) {
      r.shape = {ext[0] + f1, ext[2] + f3, ext[1] + f2};
      r.start = {off[0], off[2], off[1]};
    }
    int n = 0;
    for (auto const& raw_name : f.names())
      put_region(sanitize_netcdf_name(raw_name), r, fr.pack(f, n++), block);
  }
}

void Adios2Sink::end_step(OutputOptionsImpl const& op) {
  if (!engine_) return;  // no local block of this process contributes
  // a step with no contributing block keeps the time axis aligned across
  // the processes' streams (the selection is fixed, so this does not arise
  // once a block of the process has contributed; kept for safety)
  if (!in_step_) start_step();
  if (!attrs_defined_) {
    define_attributes();
    attrs_defined_ = true;
  }
  engine_.EndStep();  // the step becomes visible to a reader here
  in_step_ = false;
  keep_.clear();
  if (!index_written_) {
    write_index_file();
    index_written_ = true;
  }
}

}  // namespace

std::shared_ptr<Sink> make_adios2_sink(OutputOptionsImpl const& op) {
  return std::make_shared<Adios2Sink>(op);
}
#else
std::shared_ptr<Sink> make_adios2_sink(OutputOptionsImpl const&) {
  throw std::runtime_error("Output type 'adios2' requires ADIOS2=ON.");
}
#endif

}  // namespace snap
