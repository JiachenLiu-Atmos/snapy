#pragma once

// C/C++
#include <array>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

// snap
#include <snap/layout/layout.hpp>

#include "output_type.hpp"

namespace snap {

class MeshBlockImpl;

//! one output variable group: its names (';'-separated, or one name with an
//! optional '?' for the component number) and its values. After
//! Frame::to_host() the values are CPU float64, shaped [nx4, nx3, nx2, nx1].
struct Field {
  std::string name;
  torch::Tensor data;
  std::string grid() const;  //!< grid kind of the first name ("" = cells)
  int nvar() const;          //!< components, counted by grid kind
  //! the names written, one per component
  std::vector<std::string> names() const;
};

//! the fields of one write, the output index range and the slice placement
struct Frame {
  std::vector<Field> fields;
  int is = 0, ie = 0, js = 0, je = 0, ks = 0, ke = 0;
  std::array<std::vector<int>, 3> slice;  //!< selected cells, x1..x3
  std::array<int, 3> slice_offset = {0, 0, 0};

  //! one copy per field to the host, cast to float64 once (#350)
  void to_host();
  //! the values where the model holds them (a sink that accepts the device
  //! space): the same [nx4, nx3, nx2, nx1] view, contiguous, no copy, no cast
  void to_frame();
  //! slices, then sums; false when a slice misses this block
  bool transform(MeshBlockImpl const* pmb, OutputOptionsImpl const& op);
  //! how f is written: 'c' cells, '1'-'3' faces along x1-x3, 'z' a column
  //! (--C), 'f' a face column (--F), 'p' a plane (-CC), 's' a scalar (---)
  char kind(Field const& f) const;
  //! component n of f as written, contiguous, i outermost then k then j
  torch::Tensor pack(Field const& f, int n) const;
};

//! where a block sits in the combined output grid
struct OutputBlockLocation {
  int level, lx1, lx2, lx3;  //!< refinement level, block indices
  int nb1, nb2, nb3;         //!< blocks per direction
  int face;                  //!< cubed-sphere panel (0 otherwise)
  int panel_col, panel_row;  //!< its place in the 3 x 2 panel layout
};

//! the location of `rank`; cubed-sphere panels are laid out 3 x 2 in (x2, x3)
OutputBlockLocation output_block_location(Layout const& layout, int rank);

//! what a sink is handed for one contributing block: the block, its rank, its
//! place in the combined grid (extents, offsets, face and panel placement) and
//! the coordinates it writes
struct WriteContext {
  MeshBlockImpl* block = nullptr;
  int rank = 0;
  int blocks_per_process = 1;
  std::string output_dir, basename;
  std::string coord_type;  //!< for the horizontal axis units
  bool cubed_sphere = false;
  OutputBlockLocation location;
  //! the layout's blocks per direction, x1..x3 (the location's nb2/nb3 are
  //! widened over the panels of a cubed sphere)
  std::array<int, 3> layout_nb = {1, 1, 1};
  CoordinateOptions coord;  //!< the global grid bounds
  torch::Tensor x1v, x2v, x3v, x1f, x2f, x3f;
};

//! the context of block pmb
WriteContext make_write_context(MeshBlockImpl* pmb);

//! where a sink wants its data handed over
enum class MemorySpace { Host, Device };

//! what one deck `type:` is: what its sink accepts and what builds it
struct OutputTypeSpec {
  std::string type;
  //! true when the type writes a Frame (a gridded format)
  bool gridded = false;
  //! the field dtypes its sink accepts, best first; empty: as loaded
  std::vector<torch::ScalarType> dtypes;
  //! the memory locations its sink accepts; empty: as loaded
  std::vector<MemorySpace> spaces;
  //! true when the format always writes time as float64. The new formats do;
  //! netcdf writes time at the stream's precision, as it always has.
  bool time_is_float64 = false;
  //! the storage keys (chunks, shards, compression, engine, engine_params)
  //! this type implements; every other type refuses them by name
  std::vector<std::string> storage_keys;
  //! builds the writer of this type
  std::function<std::shared_ptr<OutputType>(OutputOptions const&)> make;
};

//! every implemented output type
std::vector<OutputTypeSpec> const& output_type_table();
//! the spec of `type`, or nullptr when no writer implements it
OutputTypeSpec const* find_output_type(std::string const& type);
//! the writer of `op`, built from the table; throws for an unknown type
std::shared_ptr<OutputType> make_output_type(OutputOptions const& op);
//! the setup errors of one output entry against its type's row of the table:
//! an unknown type, a key the type does not implement, `precision` outside
//! float32/float64, `double_precision` where it is not accepted, and a
//! `precision` / `double_precision` conflict on netcdf (which names both).
void check_output_keys(OutputOptionsImpl const& op);

//! the absolute path of an nczarr output as it goes into netCDF-C's
//! `file://<path>#mode=zarr,file` URL; throws, naming the entry and the path,
//! when it contains '#', which would end the path there (#466)
std::string nczarr_path(OutputOptionsImpl const& op, std::string const& fname);

//! the resolved precision of a gridded output: true for float64
bool stream_is_double(OutputOptionsImpl const& op);

//! prepare `fr` for `spec`: the dtype and the memory location its sink accepts
void prepare_frame(Frame& fr, OutputTypeSpec const& spec);

//! a file format: one stream per output entry per process
class Sink {
 public:
  virtual ~Sink() = default;
  //! the stream's first step opens it (lazily, on the first due step)
  virtual void open(OutputOptionsImpl const& op) {}
  //! a step starts: its time and file number
  virtual void begin_step(OutputOptionsImpl const& op, double time,
                          int file_number) {}
  //! one contributing block of the step
  virtual void write(WriteContext const& ctx, Frame const& fr,
                     OutputOptionsImpl const& op) = 0;
  //! the step is complete: the format's own step completion, called once per
  //! step on every process, after that process's own local blocks have
  //! checked in. The step's collectives and failure sharing run in combine,
  //! which the stream calls right after this, so they are still in the same
  //! stream order on every process.
  virtual void end_step(OutputOptionsImpl const& op) {}
  //! the stream is done
  virtual void close(OutputOptionsImpl const& op) {}
  //! the step's merge of the block files, once, after end_step
  virtual void combine(MeshBlockImpl* pmb, OutputOptionsImpl const& op,
                       int file_number) {}
  //! one block's arrival at the merge: the last local block combines
  virtual void combine_arrival(MeshBlockImpl* pmb, OutputOptionsImpl const& op,
                               int file_number) {}
};

//! one output entry of one process, shared by its local blocks: open (lazily,
//! on the first due step), begin_step, one write per contributing block,
//! end_step once every local block of the process has checked in (an empty
//! selection included), close.
class OutputStream {
 public:
  OutputStream(OutputOptions const& options, std::shared_ptr<Sink> sink);
  ~OutputStream();

  OutputStream(OutputStream const&) = delete;
  OutputStream& operator=(OutputStream const&) = delete;

  //! block pmb checks in for the step (time, file_number); `fr` is written
  //! when `contributes`, and the step completes on the last of the process's
  //! local blocks.
  void arrive(MeshBlockImpl* pmb, std::shared_ptr<Frame> const& fr,
              bool contributes, double time, int file_number);

  //! closes the sink once; a later call does nothing
  void close();

  //! the sink of this stream
  std::shared_ptr<Sink> const& sink() const { return sink_; }

 private:
  OutputOptions options_;
  std::shared_ptr<Sink> sink_;
  std::mutex mutex_;
  bool opened_ = false;
  bool closed_ = false;
  bool begun_ = false;
  int step_number_ = -1;
  double step_time_ = 0.;
  std::vector<MeshBlockImpl*> step_blocks_;
};

//! the stream of this output entry on this process: the one already open for
//! `mesh_id|output_dir|basename|file_id`, or a new one on `sink`
std::shared_ptr<OutputStream> open_output_stream(MeshBlockImpl* pmb,
                                                 OutputOptions const& op,
                                                 std::shared_ptr<Sink> sink);
//! ends the streams `block` takes part in (MeshBlockImpl::finish_run): a Mesh
//! ends with all of its blocks, while blocks built outside a Mesh all carry
//! mesh id 0, so a stream of theirs ends with its last block
void close_output_streams(MeshBlockImpl* block);

//! netcdf (one file per block, combined) or pnetcdf (one shared file)
class GriddedWriter : public OutputType {
 public:
  //! the sink of options_->file_type() unless one is given
  explicit GriddedWriter(OutputOptions const& options_,
                         std::shared_ptr<Sink> sink = nullptr);
  void write_output_file(MeshBlockImpl* pmb, Variables const& vars, double time,
                         bool final_write) override;
  void combine_blocks(MeshBlockImpl* pmb, bool) override;

 private:
  std::shared_ptr<Sink> sink_;
  std::shared_ptr<OutputStream> stream_;
};

std::shared_ptr<Sink> make_netcdf_sink();
//! merges the part files into a new netcdf file `outfile`, then removes the
//! parts (the `-r <outfile> <parts...>` form of the mppnccombine it replaced,
//! O.rst 10.1). Returns 0 or a netcdf error code.
int combine_parts(std::string const& outfile,
                  std::vector<std::string> const& parts);
//! joins the block files of one netcdf output into <basename>.<fileid>.<n>.nc,
//! counting one arrival per local block
void combine_netcdf_blocks(MeshBlockImpl* pmb, OutputOptionsImpl const& op,
                           int file_number);
//! the same merge, once, for a step that has already counted its blocks in
void combine_netcdf_blocks_on_root(MeshBlockImpl* pmb,
                                   OutputOptionsImpl const& op,
                                   int file_number);
std::shared_ptr<Sink> make_pnetcdf_sink(OutputOptionsImpl const& op);

//! the nczarr sink (per-block Zarr v2 stores through netCDF-C's NCZarr), or a
//! throw when the build has NCZARR=OFF
std::shared_ptr<Sink> make_nczarr_sink(OutputOptionsImpl const& op);

//! the adios2 sink (BP5 or SST), or a throw when the build has ADIOS2=OFF
std::shared_ptr<Sink> make_adios2_sink(OutputOptionsImpl const& op);

//! a netcdf-legal name: [A-Za-z_][A-Za-z0-9_]*
std::string sanitize_netcdf_name(std::string name);

//! interior index range [is, ie] x [js, je] x [ks, ke] of a block's output,
//! widened by the ghost zones in every dimension with more than one cell when
//! include_ghost_zones is set (only checked for cell-centred grids)
std::tuple<int, int, int, int, int, int> output_range(MeshBlockImpl const* pmb,
                                                      bool include_ghost_zones);

//! create the block's output directory; throws with the filesystem error
void make_output_dir(MeshBlockImpl const* pmb);

//! the attribute text of coordinate axis d (0: x1) in a netcdf-format file
struct AxisText {
  std::string name;    //!< x1, x2, x3
  std::string axis;    //!< Z, X, Y
  std::string units;   //!< m on x1, else the horizontal units
  std::string center;  //!< long_name of the cell-centre variable
  std::string face;    //!< long_name of the cell-face variable
};
AxisText axis_text(int d, std::string const& hunits);

//! the file axes of a field of kind k: (time, x1, x3, x2), a face grid with
//! its face axis swapped in; idx / idxf are the cell / face dimension ids
struct FieldDims {
  int ndim;
  std::array<int, 4> dims;
};
FieldDims field_dims(char k, int idt, int const* idx, int const* idxf);

//! the collective half of the combine protocol: all ranks of the process group
//! meet before root_work runs on the root rank and again after it, also when
//! it throws, so no rank returns before the combined file exists. The root's
//! failure is shared with every rank.
void run_on_root(Layout const& layout, std::function<void()> const& root_work);

//! the per-process combine protocol shared by the block writers: every block
//! of a process counts in under `key` and only the last one combines. All
//! ranks of the process group meet before root_work runs on the root rank and
//! again after it, also when it throws, so no rank returns before the combined
//! file exists.
void combine_on_root(Layout const& layout, std::string const& key,
                     std::function<void()> const& root_work);

//! the files matching `pattern` (glob, GLOB_TILDE); throws, naming `caller`,
//! if glob() fails
std::vector<std::string> glob_block_files(std::string const& pattern,
                                          char const* caller);

}  // namespace snap
