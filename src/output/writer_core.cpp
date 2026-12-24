// C/C++ headers
#include <glob.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>

// snap
#include <snap/mesh/meshblock.hpp>

#include "budget_series.hpp"
#include "output_utils.hpp"
#include "writer_core.hpp"

namespace snap {

namespace {
// the non-empty tokens of s between any of the characters in delim (strtok)
std::vector<std::string> split(std::string const& s, char const* delim) {
  std::vector<std::string> out;
  for (size_t b = 0, e; b < s.size(); b = e + 1) {
    e = s.find_first_of(delim, b);
    if (e == std::string::npos) e = s.size();
    if (e > b) out.push_back(s.substr(b, e - b));
  }
  return out;
}

// the tensor dimension of physical axis dim (1-3) in a field of grid kind
// `grid`; -1 when the field has no such axis (reduced grids)
int axis_of(std::string const& grid, int dim) {
  if (grid.size() != 3 || grid[0] != '-') return 4 - dim;
  if (grid == "---") return -1;
  if (grid[1] == '-') return dim == 1 ? 3 : -1;
  return dim == 1 ? -1 : 5 - dim;
}
}  // namespace

std::string Field::grid() const {
  auto first = split(name, ";");
  return MetadataTable::GetInstance()->GetGridType(first.empty() ? ""
                                                                 : first[0]);
}

int Field::nvar() const {
  auto g = grid();
  if (g == "--C" || g == "--F") return data.size(2);
  if (g == "-CC" || g == "-CF" || g == "-FC" || g == "-FF") return data.size(1);
  return g == "---" ? data.size(3) : data.size(0);
}

std::vector<std::string> Field::names() const {
  auto names = split(name, ";");
  int nvar = this->nvar();
  if (names.size() >= nvar) return {names.begin(), names.begin() + nvar};
  // one name for all components: '?' (or the end) takes the number
  names.clear();
  auto pos = std::min(name.find('?'), name.size());
  auto tail = pos < name.size() ? name.substr(pos + 1) : "";
  for (int n = 0; n < nvar; ++n)
    names.push_back(name.substr(0, pos) +
                    (nvar == 1 ? "" : std::to_string(n + 1)) + tail);
  return names;
}

void Frame::to_host() {
  for (auto& f : fields) {
    auto t = f.data.to(torch::kCPU, torch::kFloat64, false, true).contiguous();
    std::vector<int64_t> d4(4, 1);  // [nx4, nx3, nx2, nx1], left-padded
    for (int i = 0; i < t.dim(); ++i) d4[4 - t.dim() + i] = t.size(i);
    f.data = t.view(d4);
  }
}

void Frame::to_frame() {
  for (auto& f : fields) {
    auto t = f.data.contiguous();
    std::vector<int64_t> d4(4, 1);  // [nx4, nx3, nx2, nx1], left-padded
    for (int i = 0; i < t.dim(); ++i) d4[4 - t.dim() + i] = t.size(i);
    f.data = t.view(d4);
  }
}

bool Frame::transform(MeshBlockImpl const* pmb, OutputOptionsImpl const& op) {
  auto pc = pmb->pcoord;
  auto co = pc->options;
  int* lo[3] = {&is, &js, &ks};
  int* hi[3] = {&ie, &je, &ke};
  for (int dim = 3; dim >= 1; --dim) {
    auto const& want = dim == 1   ? op.x1_slice()
                       : dim == 2 ? op.x2_slice()
                                  : op.x3_slice();
    if (want.empty()) continue;
    double lower = dim == 1   ? co->x1min()
                   : dim == 2 ? co->x2min()
                              : co->x3min();
    double upper = dim == 1   ? co->x1max()
                   : dim == 2 ? co->x2max()
                              : co->x3max();
    int begin = dim == 1 ? pc->il() : dim == 2 ? pc->jl() : pc->kl();
    int end = dim == 1 ? pc->iu() : dim == 2 ? pc->ju() : pc->ku();
    auto faces = (dim == 1   ? pc->x1f
                  : dim == 2 ? pc->x2f
                             : pc->x3f)
                     .to(torch::kCPU, torch::kFloat64)
                     .contiguous();
    auto const* xf = faces.data_ptr<double>();
    auto& sel = slice[dim - 1];
    sel.clear();
    slice_offset[dim - 1] = 0;
    for (double x : want) {
      if (x < lower) ++slice_offset[dim - 1];
      if (x < lower || x >= upper) continue;
      for (int i = begin; i <= end; ++i)
        if (xf[i + 1] > x) {
          sel.push_back(i);
          break;
        }
    }
    if (sel.empty()) return false;
    int count = sel.size();
    for (auto& f : fields) {
      int ax = axis_of(f.grid(), dim);
      if (ax < 0) continue;
      // a single cell along the axis is repeated for every selected plane
      auto idx =
          f.data.size(ax) > 1
              ? torch::tensor(std::vector<int64_t>(sel.begin(), sel.end()))
              : torch::zeros({count}, torch::kInt64);
      f.data = f.data.index_select(ax, idx.to(f.data.device()));
    }
    *lo[dim - 1] = 0;
    *hi[dim - 1] = count - 1;
  }
  bool sum[3] = {op.output_sumx1(), op.output_sumx2(), op.output_sumx3()};
  for (int dim = 3; dim >= 1; --dim) {
    if (!sum[dim - 1]) continue;
    for (auto& f : fields) {
      int ax = axis_of(f.grid(), dim);
      if (ax < 0) continue;
      // in index order from zero, as the cell loop did
      auto acc = torch::zeros_like(f.data.narrow(ax, 0, 1));
      for (int k = *lo[dim - 1]; k <= *hi[dim - 1]; ++k)
        acc += f.data.narrow(ax, k, 1);
      f.data = acc;
    }
    *lo[dim - 1] = *hi[dim - 1] = 0;
  }
  return true;
}

char Frame::kind(Field const& f) const {
  auto g = f.grid();
  // a face grid writes its faces only along an axis with cells or a slice
  if (g == "CCF" && (ie > is || !slice[0].empty())) return '1';
  if (g == "CFC" && (je > js || !slice[1].empty())) return '2';
  if (g == "FCC" && (ke > ks || !slice[2].empty())) return '3';
  if (g == "--C" || g == "-CC" || g == "--F" || g == "---")
    return g == "--C" ? 'z' : g == "-CC" ? 'p' : g == "--F" ? 'f' : 's';
  return 'c';
}

torch::Tensor Frame::pack(Field const& f, int n) const {
  using torch::indexing::Slice;
  auto const& d = f.data;
  // without a slice, a face axis holds one more point than its cells
  int e1 = slice[0].empty(), e2 = slice[1].empty(), e3 = slice[2].empty();
  switch (char k = kind(f)) {
    case 'z':
    case 'f':
      return d.reshape({-1, d.size(3)})[n].slice(0, is,
                                                 ie + 1 + (k == 'f') * e1);
    case 'p':
      return d.reshape({-1, d.size(2), d.size(3)})[n].index(
          {Slice(ks, ke + 1), Slice(js, je + 1)});
    case 's':
      return d.reshape({-1})[n].reshape({1});
    default:  // cells or faces: i outermost, then k, then j
      return d[n]
          .index({Slice(ks, ke + 1 + (k == '3') * e3),
                  Slice(js, je + 1 + (k == '2') * e2),
                  Slice(is, ie + 1 + (k == '1') * e1)})
          .permute({2, 0, 1})
          .contiguous();
  }
}

std::string sanitize_netcdf_name(std::string name) {
  for (char& c : name)
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_')) c = '_';
  if (name.empty()) return "_";
  if (!(std::isalpha(static_cast<unsigned char>(name.front())) ||
        name.front() == '_'))
    name.insert(name.begin(), '_');
  return name;
}

WriteContext make_write_context(MeshBlockImpl* pmb) {
  WriteContext ctx;
  ctx.block = pmb;
  auto layout = pmb->get_layout();
  ctx.rank = layout->options->rank();
  ctx.blocks_per_process = layout->options->blocks_per_process();
  ctx.output_dir = pmb->options->output_dir();
  ctx.basename = pmb->options->basename();
  ctx.coord_type = pmb->options->coord()->type();
  ctx.cubed_sphere = layout->options->is_cubed_sphere();
  ctx.location = output_block_location(layout, ctx.rank);
  for (int d = 1; d <= 3; ++d) ctx.layout_nb[d - 1] = layout->options->nb(d);
  ctx.coord = pmb->pcoord->options;
  ctx.x1v = pmb->pcoord->x1v;
  ctx.x2v = pmb->pcoord->x2v;
  ctx.x3v = pmb->pcoord->x3v;
  ctx.x1f = pmb->pcoord->x1f;
  ctx.x2f = pmb->pcoord->x2f;
  ctx.x3f = pmb->pcoord->x3f;
  return ctx;
}

std::vector<OutputTypeSpec> const& output_type_table() {
  static std::vector<OutputTypeSpec> const table = [] {
    std::vector<OutputTypeSpec> t;
    // both gridded sinks take a host float64 frame and narrow it themselves
    t.push_back({"netcdf",
                 true,
                 {torch::kFloat64},
                 {MemorySpace::Host},
                 false,
                 {},
                 [](OutputOptions const& op) {
                   return std::static_pointer_cast<OutputType>(
                       std::make_shared<GriddedWriter>(op));
                 }});
    t.push_back({"pnetcdf",
                 true,
                 {torch::kFloat64},
                 {MemorySpace::Host},
                 false,
                 {},
                 [](OutputOptions const& op) {
                   return std::static_pointer_cast<OutputType>(
                       std::make_shared<GriddedWriter>(op));
                 }});
    // the nczarr sink is the netcdf sink writing per-block Zarr v2 stores
    t.push_back({"nczarr",
                 true,
                 {torch::kFloat64},
                 {MemorySpace::Host},
                 false,
                 {},
                 [](OutputOptions const& op) {
                   return std::static_pointer_cast<OutputType>(
                       std::make_shared<GriddedWriter>(op));
                 }});
    // the adios2 sink takes the frame as loaded: it accepts both floating
    // dtypes and narrows to the stream precision itself, and Puts from the
    // device when its ADIOS2 has GPU support; time is always float64 in the
    // stream
    t.push_back({"adios2",
                 true,
                 {torch::kFloat64, torch::kFloat32},
                 {MemorySpace::Device, MemorySpace::Host},
                 true,
                 {"engine", "engine_params"},
                 [](OutputOptions const& op) {
                   return std::static_pointer_cast<OutputType>(
                       std::make_shared<GriddedWriter>(op));
                 }});
    t.push_back(
        {"restart", false, {}, {}, false, {}, [](OutputOptions const& op) {
           return std::static_pointer_cast<OutputType>(
               std::make_shared<RestartOutput>(op));
         }});
    t.push_back(
        {"budget", false, {}, {}, false, {}, [](OutputOptions const& op) {
           return std::static_pointer_cast<OutputType>(
               std::make_shared<BudgetOutput>(op));
         }});
    return t;
  }();
  return table;
}

OutputTypeSpec const* find_output_type(std::string const& type) {
  for (auto const& spec : output_type_table())
    if (spec.type == type) return &spec;
  return nullptr;
}

void check_output_keys(OutputOptionsImpl const& op) {
  auto const* spec = find_output_type(op.file_type());
  if (!spec)
    throw std::runtime_error("Output type '" + op.file_type() +
                             "' is not implemented.");
  auto const& type = spec->type;
  std::string const where = "outputs/" + std::to_string(op.fid());

  auto implements = [&](char const* key) {
    return std::find(spec->storage_keys.begin(), spec->storage_keys.end(),
                     key) != spec->storage_keys.end();
  };
  auto refused = [&](char const* key) {
    TORCH_CHECK(false, "Output type '", type, "' does not implement '", key,
                "' (", where,
                "); the key is accepted only by the sinks that implement it.");
  };
  // the storage keys, refused by name wherever they are not implemented
  if ((op.given("chunks") || !op.chunks().empty()) && !implements("chunks"))
    refused("chunks");
  if ((op.given("shards") || !op.shards().empty()) && !implements("shards"))
    refused("shards");
  if ((op.given("compression") || !op.compression().empty()) &&
      !implements("compression"))
    refused("compression");
  if ((op.given("engine") || !op.engine().empty()) && !implements("engine"))
    refused("engine");
  if ((op.given("engine_params") || !op.engine_params().empty()) &&
      !implements("engine_params"))
    refused("engine_params");

  // precision is the key of every gridded format
  if (op.given("precision") || !op.precision().empty()) {
    TORCH_CHECK(spec->gridded, "Output type '", type,
                "' does not implement 'precision' (", where,
                "); it is the key of the gridded formats.");
    TORCH_CHECK(op.precision() == "float32" || op.precision() == "float64",
                "precision must be float32 or float64, got '", op.precision(),
                "' (", where, ").");
    // the parallel writer is float only; its own refusals stay in its factory
    TORCH_CHECK(type != "pnetcdf" || op.precision() == "float32",
                "Output type 'pnetcdf' does not implement precision: float64 (",
                where,
                "); it would silently write NC_FLOAT. Use type: netcdf for "
                "double-precision output.");
  }

  // double_precision stays accepted on netcdf only. pnetcdf keeps its own
  // value-based refusal (make_pnetcdf_sink), so it is not refused here.
  if (type != "netcdf" && type != "pnetcdf" &&
      (op.given("double_precision") || op.double_precision())) {
    TORCH_CHECK(false, "Output type '", type,
                "' does not implement 'double_precision' (", where,
                "); it is accepted on netcdf only.");
  }

  // an nczarr store is written per block; a combined store is not
  // implemented (CANOE-118), so an explicit combine: true is refused
  TORCH_CHECK(type != "nczarr" || !op.given("combine") || !op.combine(),
              "Output type 'nczarr' does not implement 'combine: true' (",
              where,
              "); it writes one store per block. Give combine: false or leave "
              "it out.");

  // both keys on netcdf: accepted when they agree, refused naming both
  if (type == "netcdf" && !op.precision().empty() &&
      (op.given("double_precision") || op.double_precision())) {
    bool dbl = op.double_precision();
    TORCH_CHECK(dbl == (op.precision() == "float64"), where,
                ": 'precision: ", op.precision(),
                "' and 'double_precision: ", dbl ? "true" : "false",
                "' conflict; give one of them, or both with the same "
                "precision.");
  }
}

std::string nczarr_path(OutputOptionsImpl const& op, std::string const& fname) {
  auto path = std::filesystem::absolute(fname).lexically_normal().string();
  // netCDF-C 4.8.1 does not decode %23, so escaping is no way around it
  TORCH_CHECK(path.find('#') == std::string::npos,
              "Output type 'nczarr' cannot write to '", path, "' (outputs/",
              op.fid(),
              "): netCDF-C reads a '#' in the path as the end of the path. "
              "Use an output directory and a basename without '#'.");
  return path;
}

std::shared_ptr<OutputType> make_output_type(OutputOptions const& op) {
  check_output_keys(*op);
  return find_output_type(op->file_type())->make(op);
}

bool stream_is_double(OutputOptionsImpl const& op) {
  if (!op.precision().empty()) return op.precision() == "float64";
  return op.double_precision();
}

void prepare_frame(Frame& fr, OutputTypeSpec const& spec) {
  if (spec.dtypes.empty() || spec.spaces.empty()) return;
  auto dtype = spec.dtypes.front();
  bool host = std::find(spec.spaces.begin(), spec.spaces.end(),
                        MemorySpace::Host) != spec.spaces.end();
  bool device_ok = std::find(spec.spaces.begin(), spec.spaces.end(),
                             MemorySpace::Device) != spec.spaces.end();
  for (auto& f : fr.fields) {
    if (!f.data.defined()) continue;
    // a field the sink accepts as it is (dtype and memory space both listed)
    // is handed over unchanged
    bool dtype_ok = std::find(spec.dtypes.begin(), spec.dtypes.end(),
                              f.data.scalar_type()) != spec.dtypes.end();
    bool space_ok = f.data.is_cuda() ? device_ok : host;
    if (dtype_ok && space_ok) continue;
    auto device = host ? torch::Device(torch::kCPU) : f.data.device();
    f.data = f.data.to(device, dtype, false, false).contiguous();
  }
}

namespace {
std::mutex stream_mutex;

struct StreamEntry {
  int64_t mesh = 0;
  std::weak_ptr<OutputStream> stream;
  //! the blocks that joined this stream; only blocks built outside a Mesh
  //! need it, since they all carry mesh id 0
  std::vector<MeshBlockImpl*> blocks;
};
std::map<std::string, StreamEntry> streams;

// the mesh `pmb` belongs to: a finishing mesh closes its own streams only,
// so a second mesh in this process keeps writing
int64_t mesh_of(MeshBlockImpl* pmb) {
  return pmb->options->layout()->mesh_id();
}

std::string stream_key(MeshBlockImpl* pmb, OutputOptions const& op) {
  return std::to_string(mesh_of(pmb)) + "|" + pmb->options->output_dir() + "|" +
         pmb->options->basename() + "|" + op->file_id();
}
}  // namespace

OutputStream::OutputStream(OutputOptions const& options,
                           std::shared_ptr<Sink> sink)
    : options_(options), sink_(std::move(sink)) {}

OutputStream::~OutputStream() { close(); }

void OutputStream::arrive(MeshBlockImpl* pmb, std::shared_ptr<Frame> const& fr,
                          bool contributes, double time, int file_number) {
  std::lock_guard<std::mutex> lock(mutex_);
  TORCH_CHECK(!closed_, "[output] a closed stream was written to");
  if (!opened_) {
    sink_->open(*options_);
    opened_ = true;
  }
  // a step is (time, file_number) seen once per local block; a block that
  // checks in twice starts the next step
  bool next_step = !begun_ || file_number != step_number_ ||
                   time != step_time_ ||
                   std::find(step_blocks_.begin(), step_blocks_.end(), pmb) !=
                       step_blocks_.end();
  if (next_step) {
    step_blocks_.clear();
    step_number_ = file_number;
    step_time_ = time;
    begun_ = true;
    sink_->begin_step(*options_, time, file_number);
  }
  if (contributes) {
    if (auto const* spec = find_output_type(options_->file_type()))
      prepare_frame(*fr, *spec);
    sink_->write(make_write_context(pmb), *fr, *options_);
  }
  step_blocks_.push_back(pmb);
  // the process's own local blocks: the tail process of an uneven
  // decomposition owns fewer than blocks_per_process, and its step still
  // completes
  if (static_cast<int>(step_blocks_.size()) <
      local_blocks(*pmb->get_layout()->options))
    return;
  sink_->end_step(*options_);
  // the step's collectives and failure sharing run in the merge, not in
  // end_step: end_step now fires once per step on every process, so a
  // collective there would not hang a `combine: false` run whose tail process
  // owns fewer blocks than blocks_per_process. They stay in the merge as on
  // main, and the stream calls combine right after this, so they are still in
  // the same stream order on every process
  if (options_->combine()) sink_->combine(pmb, *options_, file_number);
  step_blocks_.clear();
  begun_ = false;
}

void OutputStream::close() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (closed_) return;
  closed_ = true;
  sink_->close(*options_);
}

std::shared_ptr<OutputStream> open_output_stream(MeshBlockImpl* pmb,
                                                 OutputOptions const& op,
                                                 std::shared_ptr<Sink> sink) {
  auto mesh = mesh_of(pmb);
  auto key = stream_key(pmb, op);
  std::lock_guard<std::mutex> lock(stream_mutex);
  auto it = streams.find(key);
  if (it != streams.end()) {
    if (auto live = it->second.stream.lock()) {
      auto& blocks = it->second.blocks;
      if (std::find(blocks.begin(), blocks.end(), pmb) == blocks.end())
        blocks.push_back(pmb);
      return live;
    }
  }
  auto stream = std::make_shared<OutputStream>(op, std::move(sink));
  streams[key] = {mesh, stream, {pmb}};
  return stream;
}

void close_output_streams(MeshBlockImpl* block) {
  auto mesh = mesh_of(block);
  std::vector<std::shared_ptr<OutputStream>> live;
  {
    std::lock_guard<std::mutex> lock(stream_mutex);
    for (auto it = streams.begin(); it != streams.end();) {
      auto& entry = it->second;
      bool done;
      if (entry.mesh != 0) {
        // a Mesh ends with all of its blocks
        done = entry.mesh == mesh;
      } else {
        // blocks built outside a Mesh all carry mesh id 0, so a stream of
        // theirs ends with its last block: one block finishing never closes
        // a neighbour's stream
        auto& blocks = entry.blocks;
        blocks.erase(std::remove(blocks.begin(), blocks.end(), block),
                     blocks.end());
        done = blocks.empty();
      }
      if (!done) {
        ++it;
        continue;
      }
      if (auto stream = entry.stream.lock()) live.push_back(stream);
      it = streams.erase(it);
    }
  }
  for (auto& stream : live) stream->close();
}

GriddedWriter::GriddedWriter(OutputOptions const& options_,
                             std::shared_ptr<Sink> sink)
    : OutputType(options_), sink_(std::move(sink)) {
  if (!options->file_type().empty()) check_output_keys(*options);
  if (!sink_)
    sink_ = options->file_type() == "pnetcdf"  ? make_pnetcdf_sink(*options)
            : options->file_type() == "adios2" ? make_adios2_sink(*options)
            : options->file_type() == "nczarr" ? make_nczarr_sink(*options)
                                               : make_netcdf_sink();
}

void GriddedWriter::write_output_file(MeshBlockImpl* pmb, Variables const& vars,
                                      double time, bool final_write) {
  if (final_write) return;
  auto fr = LoadOutputData(pmb, vars);
  std::tie(fr->is, fr->ie, fr->js, fr->je, fr->ks, fr->ke) =
      output_range(pmb, options->include_ghost_zones());
  // a sink that accepts device-resident fields (its row lists the Device
  // space first) gets the frame where it lives; every other sink gets the
  // host float64 copy, as before
  auto const* spec = find_output_type(options->file_type());
  if (spec && !spec->spaces.empty() &&
      spec->spaces.front() == MemorySpace::Device)
    fr->to_frame();
  else
    fr->to_host();
  bool contributes = fr->transform(pmb, *options);
  if (!stream_) stream_ = open_output_stream(pmb, options, sink_);
  stream_->arrive(pmb, fr, contributes, time, file_number);
  frame_.reset();
}

void GriddedWriter::combine_blocks(MeshBlockImpl* pmb, bool) {
  // a writer that has joined a stream merges through the stream's sink
  if (stream_)
    stream_->sink()->combine_arrival(pmb, *options, file_number);
  else
    sink_->combine_arrival(pmb, *options, file_number);
}

std::tuple<int, int, int, int, int, int> output_range(
    MeshBlockImpl const* pmb, bool include_ghost_zones) {
  int nc1 = pmb->options->coord()->nc1();
  int nc2 = pmb->options->coord()->nc2();
  int nc3 = pmb->options->coord()->nc3();
  int nghost = pmb->options->coord()->nghost();

  // set start/end array indices depending on whether ghost zones are included
  int is = nc1 > 1 ? nghost : 0;
  int ie = nc1 > 1 ? nc1 - nghost - 1 : 0;
  int js = nc2 > 1 ? nghost : 0;
  int je = nc2 > 1 ? nc2 - nghost - 1 : 0;
  int ks = nc3 > 1 ? nghost : 0;
  int ke = nc3 > 1 ? nc3 - nghost - 1 : 0;

  if (include_ghost_zones) {
    if (is != ie) {
      is -= nghost;
      ie += nghost;
    }
    if (js != je) {
      js -= nghost;
      je += nghost;
    }
    if (ks != ke) {
      ks -= nghost;
      ke += nghost;
    }
  }
  return {is, ie, js, je, ks, ke};
}

void make_output_dir(MeshBlockImpl const* pmb) {
  std::error_code ec;
  std::filesystem::create_directories(pmb->options->output_dir(), ec);
  if (ec) {
    throw std::runtime_error("Failed to create output directory '" +
                             pmb->options->output_dir() + "': " + ec.message());
  }
}

AxisText axis_text(int d, std::string const& hunits) {
  char const* axis[3] = {"Z", "X", "Y"};
  std::string a = axis[d];
  return {"x" + std::to_string(d + 1), a, d ? hunits : "m",
          a + "-coordinate at cell center", a + "-coordinate at cell face"};
}

FieldDims field_dims(char k, int idt, int const* idx, int const* idxf) {
  if (k == 'p') return {3, {idt, idx[2], idx[1], 0}};
  if (k == 'f') return {2, {idt, idxf[0], 0, 0}};
  int ndim = k == 'z' ? 2 : k == 's' ? 1 : 4;
  return {ndim,
          {idt, k == '1' ? idxf[0] : idx[0], k == '3' ? idxf[2] : idx[2],
           k == '2' ? idxf[1] : idx[1]}};
}

OutputBlockLocation output_block_location(Layout const& layout, int rank) {
  OutputBlockLocation loc;
  loc.level = 0;
  std::tie(loc.lx2, loc.lx3, loc.lx1) = layout->loc_of(rank);
  loc.nb1 = layout->options->nb(1);
  loc.nb2 = layout->options->nb(2);
  loc.nb3 = layout->options->nb(3);

  loc.face = loc.panel_col = loc.panel_row = 0;
  if (layout->options->is_cubed_sphere()) {
    loc.face = loc.lx1;
    loc.lx1 = 0;
    loc.panel_col = loc.face % 3;
    loc.panel_row = loc.face / 3;
    loc.lx2 += loc.panel_col * loc.nb2;
    loc.lx3 += loc.panel_row * loc.nb3;
    loc.nb2 *= 3;
    loc.nb3 *= 2;
  }
  return loc;
}

namespace {
std::mutex combine_mutex;
std::map<std::string, int> combine_counts;

bool ready_to_combine(Layout const& layout, std::string const& key) {
  std::lock_guard<std::mutex> lock(combine_mutex);
  int& count = combine_counts[key];
  count += 1;
  if (count < layout->options->blocks_per_process()) {
    return false;
  }
  combine_counts.erase(key);
  return true;
}
}  // namespace

void run_on_root(Layout const& layout, std::function<void()> const& root_work) {
  if (layout->has_process_group()) {
    layout->comm->barrier();
  }

  // Mirror of the barrier above, in a scope guard: no rank may return before
  // the combined file exists, and the root's throw below must still release the
  // others instead of leaving them in a collective it never reaches.
  struct ReleaseOnExit {
    Layout mirror;
    ~ReleaseOnExit() {
      if (mirror->has_process_group()) mirror->comm->barrier();
    }
  } release{layout};

  bool root =
      layout->options->process_rank() == layout->options->process_root_rank();
  if (!layout->has_process_group()) {
    if (root) root_work();
    return;
  }
  // the root's failure is shared with every rank before anyone returns, so no
  // rank carries on without the combined file
  int failed = 0;
  std::string what;
  if (root) {
    try {
      root_work();
    } catch (std::exception const& e) {
      failed = 1;
      what = e.what();
    }
  }
  std::vector<torch::Tensor> status{torch::tensor({failed}, torch::kInt)};
  layout->comm->allreduce(status, c10d::ReduceOp::MAX);
  TORCH_CHECK(status[0].item<int>() == 0,
              "[combine_on_root] combine failed on the root rank",
              root ? ": " + what : std::string());
}

void combine_on_root(Layout const& layout, std::string const& key,
                     std::function<void()> const& root_work) {
  if (!ready_to_combine(layout, key)) {
    return;
  }
  run_on_root(layout, root_work);
}

std::vector<std::string> glob_block_files(std::string const& pattern,
                                          char const* caller) {
  glob_t glob_result;
  int err = glob(pattern.c_str(), GLOB_TILDE, NULL, &glob_result);
  if (err != 0) {
    globfree(&glob_result);
    std::stringstream msg;
    msg << "### FATAL ERROR in function [" << caller << "]" << std::endl
        << "glob() failed with error " << err << std::endl;
    throw std::runtime_error(msg.str().c_str());
  }
  std::vector<std::string> files(glob_result.gl_pathv,
                                 glob_result.gl_pathv + glob_result.gl_pathc);
  globfree(&glob_result);
  return files;
}

}  // namespace snap
