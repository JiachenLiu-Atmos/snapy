// external
#include <gtest/gtest.h>

// base
#include <configure.h>

// C/C++
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// torch
#include <torch/torch.h>

// snap
#include <snap/mesh/mesh.hpp>
#include <snap/mesh/meshblock.hpp>
#include <snap/output/output_type.hpp>
#include <snap/output/writer_core.hpp>

using namespace snap;

namespace {

// a sink that records the lifecycle the stream drives
class RecordingSink : public Sink {
 public:
  std::vector<std::string> calls;
  std::vector<std::pair<double, int>> steps;
  int opens = 0, begins = 0, writes = 0, ends = 0, closes = 0, combines = 0;
  bool fail_write = false;

  void open(OutputOptionsImpl const&) override {
    ++opens;
    calls.push_back("open");
  }
  void begin_step(OutputOptionsImpl const&, double time,
                  int file_number) override {
    ++begins;
    steps.push_back({time, file_number});
    calls.push_back("begin_step");
  }
  void write(WriteContext const& ctx, Frame const&,
             OutputOptionsImpl const&) override {
    if (fail_write) throw std::runtime_error("recording sink write failed");
    ++writes;
    calls.push_back("write:" + std::to_string(ctx.rank));
  }
  void end_step(OutputOptionsImpl const&) override {
    ++ends;
    calls.push_back("end_step");
  }
  void close(OutputOptionsImpl const&) override {
    ++closes;
    calls.push_back("close");
  }
  void combine(MeshBlockImpl*, OutputOptionsImpl const&, int) override {
    ++combines;
    calls.push_back("combine");
  }
  void combine_arrival(MeshBlockImpl*, OutputOptionsImpl const&, int) override {
    calls.push_back("combine_arrival");
  }
};

std::string find_deck(char const* name) {
  std::vector<std::filesystem::path> candidates = {
      name,
      std::filesystem::path("tests") / name,
      std::filesystem::path("build") / "tests" / name,
  };
  for (auto const& path : candidates)
    if (std::filesystem::exists(path)) return path.string();
  throw std::runtime_error(std::string("could not locate ") + name);
}

std::string read_deck(char const* name) {
  std::ifstream in(find_deck(name));
  std::stringstream text;
  text << in.rdbuf();
  return text.str();
}

// two local blocks of one process: x2 is split in two, and each block is told
// that its process owns two blocks, so a step completes on the second arrival
std::vector<std::shared_ptr<MeshBlockImpl>> make_two_blocks(
    std::string const& dir) {
  std::vector<std::shared_ptr<MeshBlockImpl>> blocks;
  for (int rank = 0; rank < 2; ++rank) {
    auto op =
        MeshBlockOptionsImpl::from_yaml(find_deck("test_forcing_3d.yaml"));
    op->layout()->px(2).world_size(2).rank(rank).blocks_per_process(2);
    op->coord()->repartition(op->layout());
    op->output_dir(dir);
    op->basename("stream");
    blocks.push_back(std::make_shared<MeshBlockImpl>(op));
  }
  return blocks;
}

// a mesh of two local blocks writing the same entry as another mesh in this
// process: MeshImpl::reset gives its blocks their own mesh id
Mesh make_mesh(std::string const& dir) {
  auto bo = MeshBlockOptionsImpl::from_yaml(find_deck("test_forcing_3d.yaml"));
  bo->layout()->px(2);
  bo->output_dir(dir);
  bo->basename("stream");
  auto mo = MeshOptionsImpl::create();
  mo->block(bo);
  mo->blocks_per_process(2);
  return Mesh(mo);
}

// a block built outside a Mesh, writing an entry of its own: every such block
// carries mesh id 0
std::shared_ptr<MeshBlockImpl> make_block(std::string const& dir,
                                          std::string const& basename) {
  auto op = MeshBlockOptionsImpl::from_yaml(find_deck("test_forcing_3d.yaml"));
  op->coord()->repartition(op->layout());
  op->output_dir(dir);
  op->basename(basename);
  return std::make_shared<MeshBlockImpl>(op);
}

// the deck with x2 wide enough for three blocks, so an uneven decomposition of
// 3 blocks at 2 per process gives its tail process one block
std::string uneven_deck(char const* tag) {
  auto text = read_deck("test_forcing_3d.yaml");
  auto pos = text.find("nx2: 4");
  if (pos == std::string::npos)
    throw std::runtime_error("the deck has no 'nx2: 4' to widen");
  text.replace(pos, 6, "nx2: 6");
  auto dir = std::filesystem::temp_directory_path() /
             ("snapy_stream_deck_" + std::string(tag));
  std::filesystem::create_directories(dir);
  auto path = dir / "deck.yaml";
  {
    std::ofstream out(path);
    out << text;
  }
  return path.string();
}

// the blocks of one process of that decomposition: process_rank 0 owns two,
// process_rank 1 owns one
std::vector<std::shared_ptr<MeshBlockImpl>> make_uneven_blocks(
    std::string const& deck, std::string const& dir,
    std::string const& basename, int process_rank, int count) {
  std::vector<std::shared_ptr<MeshBlockImpl>> blocks;
  for (int i = 0; i < count; ++i) {
    auto op = MeshBlockOptionsImpl::from_yaml(deck);
    op->layout()->px(3).world_size(3).blocks_per_process(2);
    op->layout()->process_rank(process_rank).rank(process_rank * 2 + i);
    op->coord()->repartition(op->layout());
    op->output_dir(dir);
    op->basename(basename);
    blocks.push_back(std::make_shared<MeshBlockImpl>(op));
  }
  return blocks;
}

Variables make_vars(MeshBlockImpl* block) {
  auto co = block->pcoord->options;
  Variables vars;
  vars["hydro_w"] = torch::ones(
      {block->phydro->peos->nvar(), co->nc3(), co->nc2(), co->nc1()},
      torch::kFloat64);
  vars["hydro_u"] = vars["hydro_w"].clone();
  return vars;
}

OutputOptions make_options(bool combine = true) {
  auto opts = OutputOptionsImpl::create();
  opts->file_type("netcdf");
  opts->variables({"d"});
  opts->combine(combine);
  return opts;
}

std::string unique_dir(char const* tag) {
  static int counter = 0;
  auto dir =
      std::filesystem::temp_directory_path() /
      ("snapy_stream_" + std::string(tag) + "_" + std::to_string(counter++));
  return dir.string();
}

// the message of the setup error an output entry raises
template <typename F>
std::string setup_error(F&& f) {
  try {
    f();
  } catch (std::exception const& e) {
    return e.what();
  }
  return "";
}

}  // namespace

TEST(OutputStream, one_stream_per_entry_is_shared_by_the_local_blocks) {
  auto dir = unique_dir("shared");
  auto blocks = make_two_blocks(dir);
  auto sink = std::make_shared<RecordingSink>();
  auto opts = make_options();

  // one writer per block, as a mesh builds them; the stream is the entry's
  GriddedWriter first(opts, sink);
  GriddedWriter second(opts, sink);
  EXPECT_EQ(sink->opens, 0) << "the stream opens lazily, on the first step";

  first.write_output_file(blocks[0].get(), make_vars(blocks[0].get()), 0.,
                          false);
  EXPECT_EQ(sink->opens, 1);
  EXPECT_EQ(sink->begins, 1);
  EXPECT_EQ(sink->writes, 1);
  EXPECT_EQ(sink->ends, 0) << "the step waits for every local block";

  second.write_output_file(blocks[1].get(), make_vars(blocks[1].get()), 0.,
                           false);
  EXPECT_EQ(sink->opens, 1) << "the second block joins the open stream";
  EXPECT_EQ(sink->begins, 1);
  EXPECT_EQ(sink->writes, 2);
  EXPECT_EQ(sink->ends, 1);
  EXPECT_EQ(sink->combines, 1) << "the merge follows end_step";

  // the next step: a new file number and time
  first.file_number = 1;
  second.file_number = 1;
  first.write_output_file(blocks[0].get(), make_vars(blocks[0].get()), 1.,
                          false);
  second.write_output_file(blocks[1].get(), make_vars(blocks[1].get()), 1.,
                           false);
  EXPECT_EQ(sink->opens, 1);
  EXPECT_EQ(sink->begins, 2);
  EXPECT_EQ(sink->ends, 2);
  EXPECT_EQ(sink->combines, 2);
  EXPECT_EQ(sink->steps.back(), (std::pair<double, int>{1., 1}));

  EXPECT_EQ(sink->calls, (std::vector<std::string>{
                             "open", "begin_step", "write:0", "write:1",
                             "end_step", "combine", "begin_step", "write:0",
                             "write:1", "end_step", "combine"}));

  // the stream ends with its last block
  close_output_streams(blocks[0].get());
  close_output_streams(blocks[1].get());
  EXPECT_EQ(sink->closes, 1);
  close_output_streams(blocks[0].get());
  EXPECT_EQ(sink->closes, 1) << "close runs once";
}

TEST(OutputStream, a_block_with_an_empty_selection_still_completes_the_step) {
  auto dir = unique_dir("empty");
  auto blocks = make_two_blocks(dir);
  auto sink = std::make_shared<RecordingSink>();
  auto opts = make_options(/*combine=*/false);
  // x2 of the deck is [0, 4): block 0 owns [0, 2), block 1 owns [2, 4)
  opts->x2_slice({1.});

  GriddedWriter first(opts, sink);
  GriddedWriter second(opts, sink);

  first.write_output_file(blocks[0].get(), make_vars(blocks[0].get()), 0.,
                          false);
  EXPECT_EQ(sink->writes, 1);
  EXPECT_EQ(sink->ends, 0);

  second.write_output_file(blocks[1].get(), make_vars(blocks[1].get()), 0.,
                           false);
  EXPECT_EQ(sink->writes, 1) << "the slice misses the second block";
  EXPECT_EQ(sink->ends, 1) << "an empty selection still checks in";
  EXPECT_EQ(sink->combines, 0) << "combine: false writes no merge";

  close_output_streams(blocks.front().get());
}

TEST(OutputStream, a_sink_failure_reaches_the_caller) {
  auto dir = unique_dir("failure");
  auto blocks = make_two_blocks(dir);
  auto sink = std::make_shared<RecordingSink>();
  sink->fail_write = true;

  GriddedWriter writer(make_options(), sink);
  EXPECT_THROW(writer.write_output_file(blocks[0].get(),
                                        make_vars(blocks[0].get()), 0., false),
               std::runtime_error);
  EXPECT_EQ(sink->ends, 0);
  close_output_streams(blocks.front().get());
}

TEST(OutputStream, the_writer_closes_its_stream_when_it_dies) {
  auto dir = unique_dir("close");
  auto blocks = make_two_blocks(dir);
  auto sink = std::make_shared<RecordingSink>();
  {
    GriddedWriter writer(make_options(), sink);
    writer.write_output_file(blocks[0].get(), make_vars(blocks[0].get()), 0.,
                             false);
    EXPECT_EQ(sink->closes, 0);
  }
  EXPECT_EQ(sink->closes, 1);
}

TEST(OutputStream, a_finishing_mesh_closes_only_its_own_streams) {
  auto dir = unique_dir("two_meshes");
  auto first = make_mesh(dir);
  auto second = make_mesh(dir);
  auto sink = std::make_shared<RecordingSink>();
  auto opts = make_options();

  // both meshes write the same entry of the same directory
  GriddedWriter a0(opts, sink), a1(opts, sink);
  GriddedWriter b0(opts, sink), b1(opts, sink);
  a0.write_output_file(first->blocks[0].get(),
                       make_vars(first->blocks[0].get()), 0., false);
  a1.write_output_file(first->blocks[1].get(),
                       make_vars(first->blocks[1].get()), 0., false);
  b0.write_output_file(second->blocks[0].get(),
                       make_vars(second->blocks[0].get()), 0., false);
  b1.write_output_file(second->blocks[1].get(),
                       make_vars(second->blocks[1].get()), 0., false);
  EXPECT_EQ(sink->opens, 2) << "a mesh of its own gets a stream of its own";
  EXPECT_EQ(sink->ends, 2);
  EXPECT_EQ(sink->combines, 2);

  // the first mesh ends its run
  MeshBlockImpl::finish_run({first->blocks[0].get(), first->blocks[1].get()},
                            0.);
  EXPECT_EQ(sink->closes, 1) << "only the finishing mesh's stream closes";

  // the second mesh writes on
  b0.file_number = 1;
  b1.file_number = 1;
  EXPECT_NO_THROW(b0.write_output_file(
      second->blocks[0].get(), make_vars(second->blocks[0].get()), 1., false));
  EXPECT_NO_THROW(b1.write_output_file(
      second->blocks[1].get(), make_vars(second->blocks[1].get()), 1., false));
  EXPECT_EQ(sink->begins, 3);
  EXPECT_EQ(sink->ends, 3);
  EXPECT_EQ(sink->closes, 1);

  MeshBlockImpl::finish_run({second->blocks[0].get(), second->blocks[1].get()},
                            1.);
  EXPECT_EQ(sink->closes, 2);
}

TEST(OutputStream, a_finishing_standalone_block_closes_only_its_own_streams) {
  auto dir = unique_dir("standalone");
  // both blocks are built outside a Mesh, so both carry mesh id 0
  auto first = make_block(dir, "alpha");
  auto second = make_block(dir, "beta");
  auto sink = std::make_shared<RecordingSink>();
  auto opts = make_options();

  GriddedWriter a(opts, sink), b(opts, sink);
  a.write_output_file(first.get(), make_vars(first.get()), 0., false);
  b.write_output_file(second.get(), make_vars(second.get()), 0., false);
  EXPECT_EQ(sink->opens, 2);
  EXPECT_EQ(sink->ends, 2);

  // the first block ends its run
  MeshBlockImpl::finish_run({first.get()}, 0.);
  EXPECT_EQ(sink->closes, 1) << "only the finishing block's stream closes";

  // the second block writes on
  b.file_number = 1;
  EXPECT_NO_THROW(
      b.write_output_file(second.get(), make_vars(second.get()), 1., false));
  EXPECT_EQ(sink->begins, 3);
  EXPECT_EQ(sink->ends, 3);
  EXPECT_EQ(sink->closes, 1);

  MeshBlockImpl::finish_run({second.get()}, 1.);
  EXPECT_EQ(sink->closes, 2);
}

TEST(OutputStream, a_tail_process_completes_its_step_with_its_own_blocks) {
  auto dir = unique_dir("uneven");
  auto deck = uneven_deck("uneven");
  // two processes in one test process: each writes an entry of its own, so
  // each has the stream it would have in a run of its own
  auto head = make_uneven_blocks(deck, dir, "head", 0, 2);
  auto tail = make_uneven_blocks(deck, dir, "tail", 1, 1);
  auto head_sink = std::make_shared<RecordingSink>();
  auto tail_sink = std::make_shared<RecordingSink>();
  auto opts = make_options(/*combine=*/false);

  GriddedWriter h0(opts, head_sink), h1(opts, head_sink);
  GriddedWriter t0(opts, tail_sink);

  h0.write_output_file(head[0].get(), make_vars(head[0].get()), 0., false);
  h1.write_output_file(head[1].get(), make_vars(head[1].get()), 0., false);
  t0.write_output_file(tail[0].get(), make_vars(tail[0].get()), 0., false);
  EXPECT_EQ(head_sink->ends, 1);
  EXPECT_EQ(tail_sink->ends, 1) << "the tail process owns one block";

  h0.file_number = h1.file_number = t0.file_number = 1;
  h0.write_output_file(head[0].get(), make_vars(head[0].get()), 1., false);
  h1.write_output_file(head[1].get(), make_vars(head[1].get()), 1., false);
  t0.write_output_file(tail[0].get(), make_vars(tail[0].get()), 1., false);
  EXPECT_EQ(head_sink->begins, 2);
  EXPECT_EQ(head_sink->ends, 2);
  EXPECT_EQ(tail_sink->begins, 2);
  EXPECT_EQ(tail_sink->ends, 2) << "end_step once per step on the tail process";
  EXPECT_EQ(tail_sink->calls, (std::vector<std::string>{
                                  "open", "begin_step", "write:2", "end_step",
                                  "begin_step", "write:2", "end_step"}));
  EXPECT_EQ(head_sink->combines, 0) << "combine: false writes no merge";
  EXPECT_EQ(tail_sink->combines, 0);

  close_output_streams(head[0].get());
  close_output_streams(head[1].get());
  close_output_streams(tail[0].get());
}

TEST(OutputKeys, precision_is_the_key_of_every_gridded_format) {
  auto f32 = OutputOptionsImpl::from_yaml(
      YAML::Load("{type: netcdf, precision: float32}"));
  EXPECT_NO_THROW(make_output_type(f32));
  EXPECT_FALSE(stream_is_double(*f32));

  auto f64 = OutputOptionsImpl::from_yaml(
      YAML::Load("{type: netcdf, precision: float64}"));
  EXPECT_NO_THROW(make_output_type(f64));
  EXPECT_TRUE(stream_is_double(*f64));

  auto bad = setup_error([] {
    make_output_type(OutputOptionsImpl::from_yaml(
        YAML::Load("{type: netcdf, precision: float16}")));
  });
  EXPECT_NE(bad.find("precision must be float32 or float64"), std::string::npos)
      << bad;

  // the parallel writer is float only: float32 stays accepted, float64 is
  // refused at setup by name, pointing to type: netcdf
  auto parallel_f32 = OutputOptionsImpl::from_yaml(
      YAML::Load("{type: pnetcdf, precision: float32}"));
  EXPECT_NO_THROW(check_output_keys(*parallel_f32));
  EXPECT_FALSE(stream_is_double(*parallel_f32));

  auto parallel = setup_error([] {
    make_output_type(OutputOptionsImpl::from_yaml(
        YAML::Load("{type: pnetcdf, precision: float64}")));
  });
  EXPECT_NE(parallel.find("pnetcdf"), std::string::npos) << parallel;
  EXPECT_NE(parallel.find("precision"), std::string::npos) << parallel;
  EXPECT_NE(parallel.find("type: netcdf"), std::string::npos) << parallel;

  // not a gridded format
  for (auto type : {"restart", "budget"}) {
    auto msg = setup_error([&] {
      make_output_type(OutputOptionsImpl::from_yaml(
          YAML::Load(std::string("{type: ") + type + ", precision: float64}")));
    });
    EXPECT_NE(msg.find("does not implement 'precision'"), std::string::npos)
        << msg;
    EXPECT_NE(msg.find(type), std::string::npos) << msg;
  }
}

TEST(OutputKeys, double_precision_stays_on_netcdf_only) {
  auto on = OutputOptionsImpl::from_yaml(
      YAML::Load("{type: netcdf, double_precision: true}"));
  EXPECT_NO_THROW(make_output_type(on));
  EXPECT_TRUE(stream_is_double(*on));

  for (auto type : {"restart", "budget"}) {
    auto msg = setup_error([&] {
      make_output_type(OutputOptionsImpl::from_yaml(YAML::Load(
          std::string("{type: ") + type + ", double_precision: true}")));
    });
    EXPECT_NE(msg.find("does not implement 'double_precision'"),
              std::string::npos)
        << msg;
    EXPECT_NE(msg.find(type), std::string::npos) << msg;
  }
}

TEST(OutputKeys, both_precision_keys_agree_or_name_each_other) {
  auto agree = OutputOptionsImpl::from_yaml(
      YAML::Load("{type: netcdf, precision: float64, double_precision: true}"));
  EXPECT_NO_THROW(make_output_type(agree));
  EXPECT_TRUE(stream_is_double(*agree));

  auto agree_float = OutputOptionsImpl::from_yaml(YAML::Load(
      "{type: netcdf, precision: float32, double_precision: false}"));
  EXPECT_NO_THROW(make_output_type(agree_float));
  EXPECT_FALSE(stream_is_double(*agree_float));

  auto conflict = setup_error([] {
    make_output_type(OutputOptionsImpl::from_yaml(YAML::Load(
        "{type: netcdf, precision: float64, double_precision: false}")));
  });
  EXPECT_NE(conflict.find("'precision: float64'"), std::string::npos)
      << conflict;
  EXPECT_NE(conflict.find("'double_precision: false'"), std::string::npos)
      << conflict;
}

TEST(OutputKeys, storage_keys_are_refused_by_name_where_unimplemented) {
  std::vector<std::pair<char const*, char const*>> keys = {
      {"chunks", "[1, 2]"},
      {"shards", "[1]"},
      {"compression", "zstd"},
      {"engine", "zarr"},
      {"engine_params", "{level: 3}"},
  };
  for (auto type : {"netcdf", "pnetcdf", "nczarr", "restart", "budget"}) {
    for (auto const& entry : keys) {
      std::string key = entry.first, value = entry.second;
      auto msg = setup_error([&] {
        make_output_type(OutputOptionsImpl::from_yaml(YAML::Load(
            std::string("{type: ") + type + ", " + key + ": " + value + "}")));
      });
      EXPECT_NE(msg.find("does not implement '" + key + "'"), std::string::npos)
          << type << ": " << msg;
      EXPECT_NE(msg.find(type), std::string::npos) << msg;
    }
  }

  // an entry built in code carries no deck key, so the value alone refuses it
  auto code_built = make_options();
  code_built->chunks({1, 2});
  auto msg = setup_error([&] { make_output_type(code_built); });
  EXPECT_NE(msg.find("does not implement 'chunks'"), std::string::npos) << msg;
}

// lane 2: an nczarr store is written per block (CANOE-118), so an explicit
// combine: true is refused by name; combine: false or no combine key is not
TEST(OutputKeys, nczarr_refuses_combine_true_by_name) {
  auto msg = setup_error([] {
    check_output_keys(*OutputOptionsImpl::from_yaml(
        YAML::Load("{type: nczarr, combine: true}")));
  });
  EXPECT_NE(msg.find("Output type 'nczarr' does not implement 'combine: true'"),
            std::string::npos)
      << msg;
  EXPECT_NO_THROW(check_output_keys(*OutputOptionsImpl::from_yaml(
      YAML::Load("{type: nczarr, combine: false}"))));
  EXPECT_NO_THROW(check_output_keys(
      *OutputOptionsImpl::from_yaml(YAML::Load("{type: nczarr}"))));
  msg = setup_error([] {
    check_output_keys(*OutputOptionsImpl::from_yaml(
        YAML::Load("{type: nczarr, double_precision: true}")));
  });
  EXPECT_NE(msg.find("does not implement 'double_precision'"),
            std::string::npos)
      << msg;
}

// a build without NCZARR refuses type: nczarr at setup and names the option;
// a build with it hands out the sink
TEST(OutputKeys, nczarr_needs_the_nczarr_build_option) {
  auto op = OutputOptionsImpl::from_yaml(YAML::Load("{type: nczarr}"));
#ifdef NCZARROUTPUT
  EXPECT_NE(make_nczarr_sink(*op), nullptr);
#else
  auto msg = setup_error([&] { make_output_type(op); });
  EXPECT_NE(msg.find("Output type 'nczarr' requires NCZARR=ON."),
            std::string::npos)
      << msg;
#endif
}

// #466: '#' ends the path in netCDF-C's file:// URL, so an nczarr entry whose
// directory or basename has one is refused when the block is built, by name;
// the other formats take such a path, and nczarr takes '%' and spaces
TEST(OutputKeys, nczarr_refuses_a_hash_in_the_output_path_at_setup) {
  auto build = [](std::string const& entry, std::string const& dir,
                  std::string const& basename) {
    return setup_error([&] {
      auto op =
          MeshBlockOptionsImpl::from_yaml(find_deck("test_forcing_3d.yaml"));
      op->coord()->repartition(op->layout());
      op->output_dir(dir);
      op->basename(basename);
      op->outputs().push_back(
          OutputOptionsImpl::from_yaml(YAML::Load(entry), 7));
      std::make_shared<MeshBlockImpl>(op);
    });
  };
  auto tmp = std::filesystem::temp_directory_path().string();
  std::vector<std::pair<std::string, std::string>> hashed = {
      {tmp + "/out#dir", "stream"}, {tmp + "/out", "str#eam"}};
  for (auto const& [dir, basename] : hashed) {
#ifdef NCZARROUTPUT
    auto msg = build("{type: nczarr, variables: [d]}", dir, basename);
    EXPECT_NE(msg.find("Output type 'nczarr' cannot write to '" + dir + "/" +
                       basename + "' (outputs/7)"),
              std::string::npos)
        << dir << "/" << basename << ": '" << msg << "'";
#endif
    EXPECT_EQ(build("{type: netcdf, variables: [d]}", dir, basename), "");
#ifdef PNETCDFOUTPUT
    EXPECT_EQ(build("{type: pnetcdf, variables: [d]}", dir, basename), "");
#endif
    EXPECT_EQ(build("{type: restart}", dir, basename), "");
    EXPECT_EQ(build("{type: budget}", dir, basename), "");
  }
#ifdef NCZARROUTPUT
  EXPECT_EQ(build("{type: nczarr, variables: [d]}", tmp + "/out %20 %dir",
                  "str %20 %eam"),
            "");
#endif
}

TEST(OutputKeys, an_unknown_type_is_refused_by_name) {
  auto msg = setup_error([] {
    make_output_type(OutputOptionsImpl::from_yaml(YAML::Load("{type: hdf5}")));
  });
  EXPECT_NE(msg.find("Output type 'hdf5' is not implemented."),
            std::string::npos)
      << msg;
}

TEST(OutputKeys, the_setup_error_fires_when_a_block_builds_its_writers) {
  auto op = MeshBlockOptionsImpl::from_yaml(find_deck("test_forcing_3d.yaml"));
  op->outputs().push_back(OutputOptionsImpl::from_yaml(YAML::Load(
      "{type: netcdf, precision: float64, double_precision: false}")));
  EXPECT_THROW(std::make_shared<MeshBlockImpl>(op), std::exception);
}

TEST(OutputQueueDepth, defaults_to_zero_and_is_read_at_the_block_level) {
  EXPECT_EQ(MeshBlockOptionsImpl::create()->output_queue_depth(), 0);

  auto text = read_deck("test_forcing_3d.yaml");
  auto dir = std::filesystem::temp_directory_path() / "snapy_queue_depth";
  std::filesystem::create_directories(dir);
  auto path = dir / "queue.yaml";

  {
    std::ofstream out(path);
    out << text << "\noutput_queue_depth: 3\n";
  }
  EXPECT_EQ(
      MeshBlockOptionsImpl::from_yaml(path.string())->output_queue_depth(), 3);

  {
    std::ofstream out(path);
    out << text << "\noutput_queue_depth: -1\n";
  }
  auto negative =
      setup_error([&] { MeshBlockOptionsImpl::from_yaml(path.string()); });
  EXPECT_NE(negative.find("output_queue_depth must be >= 0"), std::string::npos)
      << negative;

  // the queue belongs to the process, not to one output entry
  {
    std::ofstream out(path);
    out << text << "\noutputs:\n  - {type: netcdf, output_queue_depth: 2}\n";
  }
  auto in_entry =
      setup_error([&] { MeshBlockOptionsImpl::from_yaml(path.string()); });
  EXPECT_NE(in_entry.find("output_queue_depth"), std::string::npos) << in_entry;

  std::filesystem::remove(path);
  std::filesystem::remove(dir);
}

TEST(OutputTypeTable, every_type_declares_what_its_sink_accepts) {
  auto const& table = output_type_table();
  ASSERT_FALSE(table.empty());
  for (auto const& spec : table) {
    EXPECT_FALSE(spec.type.empty());
    EXPECT_TRUE(spec.make) << spec.type;
    if (spec.gridded) {
      EXPECT_FALSE(spec.dtypes.empty()) << spec.type;
      EXPECT_FALSE(spec.spaces.empty()) << spec.type;
    }
  }
  EXPECT_NE(find_output_type("netcdf"), nullptr);
  EXPECT_EQ(find_output_type("hdf5"), nullptr);
}
