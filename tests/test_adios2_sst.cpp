// The adios2 sink with `engine: SST` (CANOE-113), one test per promise of the
// output design note, with a C++ reader in a child process: the reader is
// this binary run again on a disabled case, so it links the same ADIOS2 as
// the writer and the test runs on the CI leg that builds ADIOS2 (its serial
// core carries SST) without the Python bindings' version coupling. The reader
// must be a separate process: SST serves one control manager per process, so
// a reader thread in the writer's process never completes its open. Two SST
// facts shape the cases: the writer admits a reader that registers after the
// open only inside its next EndStep (cp_writer.c, SstProvideTimestep), so a
// late reader joins at the writer's next step and a writer that waits for a
// reader before stepping deadlocks; and with a reader attached, Discard drops
// the step that would overfill the queue. A reader killed mid-stream (SIGKILL,
// no close) must not stop the writer. The last test is the CANOE-113 device
// Put: a field produced on a non-default torch stream reaches the store
// bitwise (the sink synchronizes the device before the Put).

// external
#include <gtest/gtest.h>

// base
#include <configure.h>

// C/C++
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// torch
#include <torch/torch.h>

// snap
#include <snap/mesh/meshblock.hpp>
#include <snap/output/output_type.hpp>
#include <snap/output/writer_core.hpp>

#ifdef ADIOS2OUTPUT
#include <adios2.h>
#endif

#if defined(USE_CUDA) && defined(ADIOS2_HAVE_GPU_SUPPORT)
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

#include "cuda_test_gate.hpp"

extern char** environ;

using namespace snap;

#ifndef ADIOS2OUTPUT
TEST(Adios2Sst, needs_adios2) { GTEST_SKIP() << "built without ADIOS2"; }
#endif

#ifdef ADIOS2OUTPUT

namespace {

namespace fs = std::filesystem;
using clock_type = std::chrono::steady_clock;

std::string find_deck(char const* name) {
  std::vector<fs::path> candidates = {
      name,
      fs::path("tests") / name,
      fs::path("build") / "tests" / name,
  };
  for (auto const& path : candidates)
    if (fs::exists(path)) return path.string();
  throw std::runtime_error(std::string("could not locate ") + name);
}

// remove() entry by entry, deepest first, rather than remove_all(): a
// libtorch.so that exports its own std::filesystem::remove_all can take
// precedence at link time, and that copy crashes on a non-empty directory
void remove_tree(fs::path const& dir) {
  if (!fs::exists(dir)) return;
  std::vector<fs::path> entries;
  for (auto const& e : fs::recursive_directory_iterator(dir))
    entries.push_back(e.path());
  std::sort(entries.begin(), entries.end(),
            [](fs::path const& a, fs::path const& b) {
              return a.string().size() > b.string().size();
            });
  for (auto const& p : entries) fs::remove(p);
  fs::remove(dir);
}

std::string unique_dir(char const* tag) {
  static int counter = 0;
  auto dir = fs::temp_directory_path() /
             ("snapy_sst_" + std::string(tag) + "_" +
              std::to_string(::getpid()) + "_" + std::to_string(counter++));
  remove_tree(dir);
  return dir.string();
}

double seconds_since(clock_type::time_point t0) {
  return std::chrono::duration<double>(clock_type::now() - t0).count();
}

// two local blocks of one process, x2 split in two (as test_output_stream)
std::vector<std::shared_ptr<MeshBlockImpl>> make_two_blocks(
    std::string const& dir) {
  std::vector<std::shared_ptr<MeshBlockImpl>> blocks;
  for (int rank = 0; rank < 2; ++rank) {
    auto op =
        MeshBlockOptionsImpl::from_yaml(find_deck("test_forcing_3d.yaml"));
    op->layout()->px(2).world_size(2).rank(rank).blocks_per_process(2);
    op->coord()->repartition(op->layout());
    op->output_dir(dir);
    op->basename("sst");
    blocks.push_back(std::make_shared<MeshBlockImpl>(op));
  }
  return blocks;
}

// the density of cell (i, j, k) of block `rank` at `step`: distinct values,
// exact in double, so a bitwise comparison means something
double cell_value(int step, int rank, int i, int j, int k) {
  return 1.0e6 * step + 1.0e4 * k + 1.0e2 * (j + 2 * rank) + i + 0.5;
}

// the variables of a block at a step: every cell (ghosts included) carries
// cell_value of its global index; the global x2 index of block 1 starts at 2
Variables make_vars(MeshBlockImpl* block, int rank, int step,
                    torch::Device device = torch::kCPU) {
  auto co = block->pcoord->options;
  int ng = co->nghost();
  auto w = torch::zeros(
      {block->phydro->peos->nvar(), co->nc3(), co->nc2(), co->nc1()},
      torch::kFloat64);
  auto a = w.accessor<double, 4>();
  for (int k = 0; k < co->nc3(); ++k)
    for (int j = 0; j < co->nc2(); ++j)
      for (int i = 0; i < co->nc1(); ++i)
        a[0][k][j][i] = cell_value(step, rank, i - ng, j - ng, k - ng);
  Variables vars;
  vars["hydro_w"] = w.to(device);
  vars["hydro_u"] = vars["hydro_w"].clone();
  return vars;
}

size_t const kShape[3] = {6, 3, 4};  // [x1, x3, x2] of test_forcing_3d.yaml

// the global array [x1, x3, x2] the stream holds for `rho` at a step
std::vector<double> expected_rho(int step) {
  std::vector<double> out;
  out.reserve(kShape[0] * kShape[1] * kShape[2]);
  for (size_t i = 0; i < kShape[0]; ++i)
    for (size_t k = 0; k < kShape[1]; ++k)
      for (size_t J = 0; J < kShape[2]; ++J)
        out.push_back(cell_value(step, int(J / 2), int(i), int(J % 2), int(k)));
  return out;
}

OutputOptions make_options(
    std::map<std::string, std::string> const& params = {}) {
  auto opts = OutputOptionsImpl::create();
  opts->file_type("adios2");
  opts->engine("SST");
  opts->engine_params(params);
  opts->precision("float64");
  opts->variables({"d"});
  return opts;
}

std::string stream_path(std::string const& dir, OutputOptions const& opts) {
  return dir + "/sst." + opts->file_id() + ".bp";
}

// the writer of the two blocks: one GriddedWriter per block on the entry's
// sink, as a mesh builds them; a step is one write per block
struct TwoBlockWriter {
  std::string dir;
  std::vector<std::shared_ptr<MeshBlockImpl>> blocks;
  OutputOptions opts;
  std::shared_ptr<Sink> sink;
  std::vector<std::unique_ptr<GriddedWriter>> writers;
  torch::Device device{torch::kCPU};

  TwoBlockWriter(char const* tag, OutputOptions o)
      : dir(unique_dir(tag)),
        blocks(make_two_blocks(dir)),
        opts(o),
        sink(make_adios2_sink(*opts)) {
    for (size_t b = 0; b < blocks.size(); ++b)
      writers.push_back(std::make_unique<GriddedWriter>(opts, sink));
  }
  ~TwoBlockWriter() {
    close();
    writers.clear();
    sink.reset();
    remove_tree(dir);
  }
  void step(int n) {
    for (size_t b = 0; b < blocks.size(); ++b) {
      writers[b]->file_number = n;
      writers[b]->write_output_file(
          blocks[b].get(), make_vars(blocks[b].get(), int(b), n, device),
          double(n), false);
    }
  }
  void close() {
    for (auto& b : blocks) close_output_streams(b.get());
  }
  std::string path() const { return stream_path(dir, opts); }
};

struct Received {
  int file_number;
  double time;
  std::vector<size_t> shape;
  std::vector<double> rho;
};

// what the child reader writes on its pipe, one line per event:
//   STEP <file_number> <time> <d0> <d1> <d2> <rho...>   (doubles as %a)
//   EOS                                                 (the writer closed)
//   ERR <message>
char const* kEnvPath = "SNAPY_SST_READER_PATH";
char const* kEnvFd = "SNAPY_SST_REPORT_FD";
char const* kEnvNap = "SNAPY_SST_READER_NAP";      // seconds per step
char const* kEnvDelay = "SNAPY_SST_READER_DELAY";  // seconds before Open

void report(int fd, std::string line) {
  line += '\n';
  size_t done = 0;
  while (done < line.size()) {
    ssize_t n = ::write(fd, line.data() + done, line.size() - done);
    if (n <= 0) std::abort();
    done += size_t(n);
  }
}

// the reader: attaches to `path`, reads every step the engine hands it
// (time, file_number, rho), reports each, and ends at EndOfStream
void run_reader(std::string const& path, int fd, double nap, double delay) {
  try {
    if (delay > 0)
      std::this_thread::sleep_for(std::chrono::duration<double>(delay));
    adios2::ADIOS adios;
    auto io = adios.DeclareIO("sst_reader");
    io.SetEngine("SST");
    io.SetParameter("OpenTimeoutSecs", "60");
    auto engine = io.Open(path, adios2::Mode::Read);
    auto t0 = clock_type::now();
    while (true) {
      auto status = engine.BeginStep(adios2::StepMode::Read, 5.f);
      if (status == adios2::StepStatus::EndOfStream) break;
      if (status == adios2::StepStatus::NotReady) {
        if (seconds_since(t0) > 120.)
          throw std::runtime_error("no step within 120 s");
        continue;
      }
      if (status != adios2::StepStatus::OK)
        throw std::runtime_error("BeginStep failed");
      auto tv = io.InquireVariable<double>("time");
      auto fv = io.InquireVariable<int>("file_number");
      auto rv = io.InquireVariable<double>("rho");
      if (!tv || !fv || !rv)
        throw std::runtime_error("a step without time, file_number or rho");
      double time = 0;
      int file_number = -1;
      engine.Get(tv, time, adios2::Mode::Sync);
      engine.Get(fv, file_number, adios2::Mode::Sync);
      auto shape = rv.Shape();
      rv.SetSelection({adios2::Dims(shape.size(), 0), shape});
      std::vector<double> rho;
      engine.Get(rv, rho, adios2::Mode::Sync);
      engine.EndStep();
      char buf[64];
      std::string line = "STEP " + std::to_string(file_number);
      std::snprintf(buf, sizeof buf, " %a", time);
      line += buf;
      for (auto d : shape) line += " " + std::to_string(d);
      for (auto v : rho) {
        std::snprintf(buf, sizeof buf, " %a", v);
        line += buf;
      }
      report(fd, line);
      if (nap > 0)
        std::this_thread::sleep_for(std::chrono::duration<double>(nap));
    }
    engine.Close();
    report(fd, "EOS");
  } catch (std::exception const& e) {
    report(fd, std::string("ERR ") + e.what());
  }
}

// the reader as a child process: this binary on the disabled case below
class ChildReader {
 public:
  explicit ChildReader(std::string path) : path_(std::move(path)) {}
  ~ChildReader() {
    if (pid_ > 0) {
      ::kill(pid_, SIGKILL);
      ::waitpid(pid_, nullptr, 0);
    }
    if (fd_ >= 0) ::close(fd_);
  }

  void start(double nap = 0., double delay = 0.) {
    int fds[2];
    if (::pipe(fds) != 0) throw std::runtime_error("pipe failed");
    ::setenv(kEnvPath, path_.c_str(), 1);
    ::setenv(kEnvFd, std::to_string(fds[1]).c_str(), 1);
    ::setenv(kEnvNap, std::to_string(nap).c_str(), 1);
    ::setenv(kEnvDelay, std::to_string(delay).c_str(), 1);
    auto exe = fs::read_symlink("/proc/self/exe").string();
    std::vector<std::string> args = {
        exe, "--gtest_also_run_disabled_tests",
        "--gtest_filter=Adios2SstChild.DISABLED_reader"};
    std::vector<char*> argv;
    for (auto& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addclose(&actions, fds[0]);
    int rc = ::posix_spawn(&pid_, exe.c_str(), &actions, nullptr, argv.data(),
                           environ);
    posix_spawn_file_actions_destroy(&actions);
    ::close(fds[1]);
    ::unsetenv(kEnvPath);
    ::unsetenv(kEnvFd);
    ::unsetenv(kEnvNap);
    ::unsetenv(kEnvDelay);
    if (rc != 0) throw std::runtime_error("posix_spawn failed");
    fd_ = fds[0];
  }

  // the next line within `seconds`, empty on timeout or end of pipe
  std::string read_line(double seconds) {
    auto t0 = clock_type::now();
    while (true) {
      auto nl = buffer_.find('\n');
      if (nl != std::string::npos) {
        auto line = buffer_.substr(0, nl);
        buffer_.erase(0, nl + 1);
        return line;
      }
      double left = seconds - seconds_since(t0);
      if (left <= 0) return "";
      pollfd p{fd_, POLLIN, 0};
      if (::poll(&p, 1, int(left * 1000)) <= 0) return "";
      char chunk[4096];
      ssize_t n = ::read(fd_, chunk, sizeof chunk);
      if (n <= 0) return "";
      buffer_.append(chunk, size_t(n));
    }
  }

  // consume lines until a STEP with file_number >= `step` (or EOS/ERR)
  bool wait_for_step(int step, double seconds) {
    auto t0 = clock_type::now();
    while (true) {
      double left = seconds - seconds_since(t0);
      if (left <= 0) return false;
      auto line = read_line(left);
      if (line.empty()) return false;
      if (!consume(line)) return false;
      if (!received_.empty() && received_.back().file_number >= step)
        return true;
    }
  }
  bool wait_for_any(double seconds) { return wait_for_step(-1, seconds); }
  // consume lines until EOS; false on timeout or ERR
  bool wait_eos(double seconds) {
    auto t0 = clock_type::now();
    while (!eos_) {
      double left = seconds - seconds_since(t0);
      if (left <= 0) return false;
      auto line = read_line(left);
      if (line.empty()) return false;
      if (!consume(line)) return false;
    }
    return true;
  }
  // wait for the child to exit; its wait status, or -1 on timeout
  int join(double seconds) {
    auto t0 = clock_type::now();
    int status = 0;
    while (seconds_since(t0) < seconds) {
      pid_t r = ::waitpid(pid_, &status, WNOHANG);
      if (r == pid_) {
        pid_ = 0;
        return status;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return -1;
  }
  int kill() {
    int rc = ::kill(pid_, SIGKILL);
    int status = join(30.);
    return rc != 0 ? -1 : status;
  }

  std::vector<Received> const& received() const { return received_; }
  std::string const& error() const { return error_; }
  bool eos() const { return eos_; }

 private:
  // false on ERR
  bool consume(std::string const& line) {
    std::istringstream in(line);
    std::string tag;
    in >> tag;
    if (tag == "EOS") {
      eos_ = true;
      return true;
    }
    if (tag == "ERR") {
      error_ = line.substr(4);
      return false;
    }
    if (tag != "STEP") {
      error_ = "unexpected line: " + line;
      return false;
    }
    Received r;
    std::string word;
    in >> r.file_number >> word;
    r.time = std::strtod(word.c_str(), nullptr);
    for (int d = 0; d < 3; ++d) {
      size_t n;
      in >> n;
      r.shape.push_back(n);
    }
    while (in >> word) r.rho.push_back(std::strtod(word.c_str(), nullptr));
    received_.push_back(std::move(r));
    return true;
  }

  std::string path_;
  pid_t pid_ = 0;
  int fd_ = -1;
  std::string buffer_;
  std::vector<Received> received_;
  std::string error_;
  bool eos_ = false;
};

void expect_step(Received const& r, int step) {
  EXPECT_EQ(r.file_number, step);
  EXPECT_EQ(r.time, double(step));
  ASSERT_EQ(r.shape, (std::vector<size_t>{kShape[0], kShape[1], kShape[2]}));
  EXPECT_EQ(r.rho, expected_rho(step)) << "step " << step;
}

void expect_increasing(std::vector<Received> const& got) {
  for (size_t i = 1; i < got.size(); ++i)
    EXPECT_GT(got[i].file_number, got[i - 1].file_number) << "at " << i;
}

// the writer keeps stepping (from `next`) until the reader reports its first
// step: a reader that registers after the open is admitted inside the
// writer's next EndStep. Returns the next step number to write, or -1 if the
// reader reported nothing within `seconds`.
int step_until_attached(TwoBlockWriter& w, ChildReader& reader, int next,
                        double seconds) {
  auto t0 = clock_type::now();
  while (seconds_since(t0) < seconds) {
    w.step(next++);
    if (reader.wait_for_any(0.2)) return next;
  }
  return -1;
}

// RendezvousReaderCount 1: the stream opens once the reader is attached
OutputOptions rendezvous_options() {
  return make_options({{"RendezvousReaderCount", "1"}});
}

}  // namespace

// the reader child: this binary run again on this (disabled) case with the
// stream path and the report pipe in the environment
TEST(Adios2SstChild, DISABLED_reader) {
  char const* path = std::getenv(kEnvPath);
  char const* fd = std::getenv(kEnvFd);
  ASSERT_TRUE(path && fd) << "run by the Adios2Sst tests";
  char const* nap = std::getenv(kEnvNap);
  char const* delay = std::getenv(kEnvDelay);
  run_reader(path, std::atoi(fd), nap ? std::atof(nap) : 0.,
             delay ? std::atof(delay) : 0.);
}

// RendezvousReaderCount 0: the writer neither waits for a reader nor fails
// without one; the stream opens, steps and closes on its own
TEST(Adios2Sst, writes_and_closes_without_a_reader) {
  TwoBlockWriter w("no_reader", make_options());
  auto t0 = clock_type::now();
  for (int n = 0; n < 5; ++n) w.step(n);
  EXPECT_TRUE(fs::exists(w.path() + ".sst"))
      << "the SST contact file of the stream";
  w.close();
  EXPECT_LT(seconds_since(t0), 60.) << "no rendezvous wait";
  EXPECT_FALSE(fs::exists(w.path() + ".sst"))
      << "the contact file goes with the stream";
}

// the deck's engine_params override the sink's defaults, and a reader
// attached from the start receives every step with the step's time,
// file_number and the field bitwise equal to the frame: RendezvousReaderCount
// 1 makes the first write wait for the reader (the default 0 does not), so
// the reader is attached before step 0 is committed
TEST(Adios2Sst,
     a_rendezvous_reader_from_engine_params_gets_every_step_bitwise) {
  TwoBlockWriter w("live", rendezvous_options());
  double const delay = 1.0;
  ChildReader reader(w.path());
  // the reader attaches `delay` seconds after it starts, i.e. after the
  // writer began opening
  reader.start(0., delay);
  auto t0 = clock_type::now();
  w.step(0);
  double first = seconds_since(t0);
  EXPECT_GE(first, delay * 0.9)
      << "the writer opened before the reader attached: the override was "
         "not applied";
  int const nsteps = 6;
  ASSERT_TRUE(reader.wait_for_step(0, 60.)) << reader.error();
  for (int n = 1; n < nsteps; ++n) {
    w.step(n);
    ASSERT_TRUE(reader.wait_for_step(n, 60.))
        << "the reader did not receive step " << n << ": " << reader.error();
  }
  w.close();
  EXPECT_TRUE(reader.wait_eos(60.))
      << "close ends the stream: " << reader.error();
  EXPECT_EQ(reader.join(60.), 0) << "the reader exits cleanly";
  ASSERT_EQ(reader.error(), "");
  ASSERT_EQ(reader.received().size(), size_t(nsteps));
  for (int n = 0; n < nsteps; ++n) expect_step(reader.received()[n], n);
}

// a reader attached after K steps joins the stream at the writer's next
// step (its registration is admitted inside that EndStep) or at a kept one
// (ReserveQueueLimit 1), and from then on receives every step, in order and
// without duplicates
TEST(Adios2Sst, a_late_reader_joins_at_the_next_step_and_follows) {
  TwoBlockWriter w("late", make_options());
  int const before = 4, after = 4;
  for (int n = 0; n < before; ++n) w.step(n);
  ChildReader reader(w.path());
  reader.start();
  int next = step_until_attached(w, reader, before, 60.);
  ASSERT_GT(next, 0) << "the reader never attached: " << reader.error();
  for (int n = next; n < next + after; ++n) {
    w.step(n);
    ASSERT_TRUE(reader.wait_for_step(n, 60.))
        << "the reader did not receive step " << n << ": " << reader.error();
  }
  w.close();
  EXPECT_TRUE(reader.wait_eos(60.)) << reader.error();
  EXPECT_EQ(reader.join(60.), 0);
  ASSERT_EQ(reader.error(), "");
  auto const& got = reader.received();
  ASSERT_GE(got.size(), size_t(after + 1));
  EXPECT_GE(got.front().file_number, before - 1)
      << "the first step is the newest kept one or later";
  EXPECT_LT(got.front().file_number, next) << "the first step preceded the "
                                              "lockstep writes";
  expect_increasing(got);
  // every step written after the reader attached arrived
  for (int n = next; n < next + after; ++n)
    EXPECT_TRUE(
        std::any_of(got.begin(), got.end(),
                    [&](Received const& r) { return r.file_number == n; }))
        << "step " << n << " missing";
  for (auto const& r : got) expect_step(r, r.file_number);
}

// QueueFullPolicy Discard, QueueLimit 3: a reader slower than the writer
// sees gaps (with a reader attached SST drops the step that would overfill
// the queue) while the writer completes every step without blocking
TEST(Adios2Sst, a_slow_reader_drops_steps_and_never_stalls_the_writer) {
  TwoBlockWriter w("slow", rendezvous_options());
  double const nap = 0.25;
  ChildReader reader(w.path());
  reader.start(nap);
  int const nsteps = 24;
  w.step(0);  // attached from the start: the open waited for the reader
  ASSERT_TRUE(reader.wait_for_step(0, 60.)) << reader.error();
  auto t0 = clock_type::now();
  for (int n = 1; n < nsteps; ++n) w.step(n);
  double wrote = seconds_since(t0);
  w.close();
  EXPECT_TRUE(reader.wait_eos(60.)) << reader.error();
  EXPECT_EQ(reader.join(60.), 0);
  ASSERT_EQ(reader.error(), "");
  auto const& got = reader.received();
  // the writer did not wait for the reader: a blocking queue would have
  // taken at least (nsteps - QueueLimit) naps
  EXPECT_LT(wrote, (nsteps - 3) * nap) << got.size() << " steps received";
  EXPECT_LT(got.size(), size_t(nsteps)) << "no step was discarded";
  // the queue holds QueueLimit steps, the one the reader is on included
  EXPECT_GE(got.size(), 3u) << "the queue delivers at least QueueLimit steps";
  expect_increasing(got);
  for (auto const& r : got) expect_step(r, r.file_number);
}

// the lane-5 gate: a reader killed mid-stream (SIGKILL, so no close message
// reaches the writer) leaves the writer to finish its remaining steps and
// close on its own, within a bounded time
TEST(Adios2Sst, the_writer_finishes_when_the_reader_is_killed) {
  TwoBlockWriter w("kill", rendezvous_options());
  ChildReader reader(w.path());
  reader.start();
  // attached from the start; three steps in lockstep, so it is reading
  int const before = 3, after = 5;
  for (int n = 0; n < before; ++n) {
    w.step(n);
    ASSERT_TRUE(reader.wait_for_step(n, 60.))
        << "the reader did not receive step " << n << ": " << reader.error();
  }
  int status = reader.kill();
  ASSERT_TRUE(WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL);

  // the writer goes on without it and closes
  auto t0 = clock_type::now();
  for (int n = before; n < before + after; ++n) w.step(n);
  w.close();
  double finished = seconds_since(t0);
  EXPECT_LT(finished, 60.) << "the writer waited on the dead reader";
  EXPECT_FALSE(fs::exists(w.path() + ".sst"));
  for (auto const& r : reader.received()) expect_step(r, r.file_number);
}

// CANOE-113: a field produced on a non-default torch stream is copied by the
// engine after the kernels that produced it (the sink synchronizes the
// device before each device Put; ADIOS2's copy runs on the default stream,
// which does not wait for torch's streams on its own). BP5, so the store can
// be read back after the fact. With no ordering at all the case fails.
TEST(Adios2Sst, a_device_field_from_a_torch_stream_reaches_the_store_bitwise) {
#if defined(USE_CUDA) && defined(ADIOS2_HAVE_GPU_SUPPORT)
  if (!snapy_cuda_test_enabled()) GTEST_SKIP() << "no CUDA";
  auto opts = OutputOptionsImpl::create();
  opts->file_type("adios2");
  opts->engine("BP5");
  // no min/max statistics: ADIOS2 2.10 computes them on the device with
  // thrust, whose temporary storage is freed with cudaFree, a device-wide
  // synchronization that would order the copy by accident and hide a missing
  // synchronize in the sink
  opts->engine_params({{"StatsLevel", "0"}});
  opts->precision("float64");
  opts->variables({"d"});
  auto dir = unique_dir("device");
  auto blocks = make_two_blocks(dir);
  auto sink = make_adios2_sink(*opts);
  std::vector<std::unique_ptr<GriddedWriter>> writers;
  for (size_t b = 0; b < blocks.size(); ++b)
    writers.push_back(std::make_unique<GriddedWriter>(opts, sink));
  int const nsteps = 3;
  torch::Device device(torch::kCUDA, 0);
  auto stream = c10::cuda::getStreamFromPool(false, 0);
  {
    c10::cuda::CUDAStreamGuard guard(stream);
    // a long chain of kernels on the stream ahead of the field, so a copy
    // issued on the default stream without ordering reads stale memory
    auto big = torch::randn(
        {2048, 2048},
        torch::TensorOptions().dtype(torch::kFloat64).device(device));
    for (int n = 0; n < nsteps; ++n) {
      for (size_t b = 0; b < blocks.size(); ++b) {
        auto vars = make_vars(blocks[b].get(), int(b), n, device);
        auto w = vars["hydro_w"];
        auto hold = w.clone();
        w.zero_();
        for (int r = 0; r < 8; ++r) big = big.matmul(big).tanh();
        // the field is complete only after the chain above
        w.add_(hold).add_(big.sum() * 0.);
        writers[b]->file_number = n;
        writers[b]->write_output_file(blocks[b].get(), vars, double(n), false);
      }
    }
  }
  for (auto& b : blocks) close_output_streams(b.get());
  writers.clear();
  sink.reset();

  adios2::ADIOS adios;
  auto io = adios.DeclareIO("bp5_reader");
  io.SetEngine("BP5");
  auto engine = io.Open(stream_path(dir, opts), adios2::Mode::ReadRandomAccess);
  auto rv = io.InquireVariable<double>("rho");
  ASSERT_TRUE(rv);
  ASSERT_EQ(rv.Steps(), size_t(nsteps));
  for (int n = 0; n < nsteps; ++n) {
    rv.SetStepSelection({size_t(n), 1});
    rv.SetSelection({{0, 0, 0}, {kShape[0], kShape[1], kShape[2]}});
    std::vector<double> got;
    engine.Get(rv, got, adios2::Mode::Sync);
    EXPECT_EQ(got, expected_rho(n)) << "step " << n;
  }
  engine.Close();
  remove_tree(dir);
#else
  GTEST_SKIP() << "needs a CUDA build of snapy and ADIOS2 with GPU support";
#endif
}

#endif  // ADIOS2OUTPUT
