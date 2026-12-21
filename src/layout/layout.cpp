// yaml
#include <sys/utsname.h>
#include <yaml-cpp/yaml.h>

#include <chrono>
#include <condition_variable>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <utility>

// base
#include <configure.h>

// torch
#include <c10/util/ScopeExit.h>

#ifdef USE_CUDA
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAStream.h>
#endif

// snap
#include <snap/input/check_keys.hpp>
#include <snap/input/report.hpp>
#include <snap/mesh/exchange_cut.hpp>
#include <snap/mesh/meshblock.hpp>
#include <snap/utils/log.hpp>

#include "cubed_sphere_layout.hpp"
#include "exchange.hpp"
#include "layout.hpp"

namespace snap {

#include <snap_options/layout_read.inc>

std::string default_backend() {
#ifdef USE_UCX
  struct utsname system_info;
  if (uname(&system_info) == 0 && std::string(system_info.sysname) == "Darwin")
    return "gloo";
  return "ucx";
#else
  return "gloo";
#endif
}

// Routes name slots only. Each exchange reads the tensors currently packed
// into those slots, including after a change of variables or tensor sizes.
struct LocalExchangePlan {
  struct Route {
    LayoutImpl* sender;
    int send_slot;
    int recv_slot;
  };
  std::vector<std::vector<Route>> incoming;

  LocalExchangePlan(std::vector<LayoutImpl*> const& layouts,
                    SyncOptions const& opts)
      : incoming(layouts.size()) {
    for (auto* sender : layouts) {
      TORCH_CHECK(sender, "missing block at the local exchange rendezvous");
      int rank = sender->options->rank();
      auto loc = sender->loc_of(rank);
      sender->for_each_direction(opts, [&](int dy, int dx, int dz) {
        auto offset = sender->_remap_exchange_offset(loc, dy, dx, dz);
        int nb = sender->neighbor_rank(loc, offset);
        if (nb < 0 || nb == rank || !sender->is_local_block(nb) ||
            !sender->_in_phase(loc, nb, opts))
          return;
        auto peer = sender->_peer_exchange_offset(nb, rank, opts, offset);
        incoming.at(sender->options->local_block_index(nb))
            .push_back({sender, get_buffer_id(offset), get_buffer_id(peer)});
      });
    }
  }

  template <typename Visit>
  void visit(int receiver, LayoutImpl* layout, Visit visit_pair) const {
    for (auto const& route : incoming.at(receiver)) {
      auto const& sends = route.sender->owner()->send_bufs.at(route.send_slot);
      auto const& recvs = layout->owner()->recv_bufs.at(route.recv_slot);
      int rank = route.sender->options->rank(), nb = layout->options->rank();
      TORCH_CHECK(sends.size() == recvs.size(), "local exchange: block ", rank,
                  " sends ", sends.size(), " variables to block ", nb,
                  ", which expects ", recvs.size(),
                  "; every block must exchange the same variables");
      for (size_t n = 0; n < sends.size(); ++n) {
        TORCH_CHECK(
            sends[n].numel() == recvs[n].numel(),
            "local exchange size mismatch from rank ", rank, " to rank ", nb,
            " send_slot=", route.send_slot, " recv_slot=", route.recv_slot,
            " send_shape=", sends[n].sizes(), " recv_shape=", recvs[n].sizes());
        if (recvs[n].is_contiguous() && sends[n].is_contiguous() &&
            recvs[n].sizes() == sends[n].sizes()) {
          visit_pair(recvs[n], sends[n]);
        } else {
          visit_pair(recvs[n].view({-1}), sends[n].reshape({-1}));
        }
      }
    }
  }

  void copy_device(std::vector<LayoutImpl*> const& layouts,
                   torch::Device device,
                   std::shared_ptr<SeamCopies>& cache) const {
    std::vector<std::pair<torch::Tensor, torch::Tensor>> pairs;
    std::vector<int64_t> signature;
    bool graph = in_cut_host_step();
    for (int i = 0; i < layouts.size(); ++i) {
      visit(i, layouts[i], [&](auto dst, auto src) {
        TORCH_CHECK(src.device() == device && dst.device() == device,
                    "local device exchange requires both halo buffers on ",
                    device);
        if (graph) {
          signature.push_back(reinterpret_cast<int64_t>(dst.data_ptr()));
          signature.push_back(reinterpret_cast<int64_t>(src.data_ptr()));
          signature.push_back(dst.numel());
          signature.push_back(static_cast<int64_t>(dst.scalar_type()));
          signature.push_back(static_cast<int64_t>(src.scalar_type()));
        }
        pairs.emplace_back(std::move(dst), std::move(src));
      });
    }
    run_seam_copies(cache, signature, [&]() {
      for (auto& [dst, src] : pairs) dst.copy_(src);
    });
  }
};

namespace {

int random_master_port() {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<int> dist(29500, 29600);
  return dist(gen);
}

struct LocalExchangeKey {
  int64_t mesh_id;
  int process_rank;
  int blocks_per_process;
  int dim;
  int phyid;
  int type;
  bool intra_panel_only;
  bool cross_panel_only;
  bool skip_corner;
  bool interpolate;
  std::string layout_type;
  std::string device;

  bool operator<(LocalExchangeKey const& other) const {
    return std::tie(mesh_id, process_rank, blocks_per_process, dim, phyid, type,
                    intra_panel_only, cross_panel_only, skip_corner,
                    interpolate, layout_type, device) <
           std::tie(other.mesh_id, other.process_rank, other.blocks_per_process,
                    other.dim, other.phyid, other.type, other.intra_panel_only,
                    other.cross_panel_only, other.skip_corner,
                    other.interpolate, other.layout_type, other.device);
  }
};

struct LocalExchangeState {
  int generation = 0;
  int arrived = 0;
  int released = 0;
  bool ready = false;
  std::exception_ptr error;
  std::exception_ptr completed_error;
  std::vector<LayoutImpl*> layouts;
  using Grid = std::tuple<int, int, int, bool, bool, bool>;
  std::vector<Grid> grids;
  std::optional<LocalExchangePlan> plan;
#ifdef USE_CUDA
  std::vector<std::shared_ptr<at::cuda::CUDAEvent>> arrival_events;
  std::shared_ptr<at::cuda::CUDAEvent> completion_event;
#endif
  //! the seam copies as a graph (B3), used inside a cut's host step
  std::shared_ptr<SeamCopies> seam_copies;
};

struct RemoteExchangeOp {
  LayoutImpl* layout;
  int remote_process;
  int local_block;
  int remote_local_block;
  int buffer_id;
  int send_tag;
  int recv_tag;
  std::tuple<int, int, int> offset;
  std::tuple<int, int, int> peer_offset;
};

std::mutex g_local_exchange_mutex;
std::condition_variable g_local_exchange_cv;
//! every same-process map below is keyed first by the Mesh (S-L1:
//! LayoutOptions::mesh_id), so a second Mesh in the process never meets it
std::map<LocalExchangeKey, LocalExchangeState> g_local_exchange_states;
std::mutex g_process_comm_mutex;

//! same-process pieces of one x1 column, posted by its blocks (gather_x1)
struct ColumnBoard {
  int posted = 0;
  int taken = 0;
  bool full = false;
  std::map<int, torch::Tensor> pieces;
};
//! (mesh, process, column x, column y)
std::map<std::tuple<int64_t, int, int, int>, ColumnBoard> g_column_boards;

//! same-process x1 reference anchors in flight (take_x1_anchor), keyed by
//! (mesh, process, receiving block rank)
std::map<std::tuple<int64_t, int, int>, torch::Tensor> g_x1_anchors;

//! same-process block-to-block messages in flight (post_to_local_block),
//! keyed by (mesh, process, sender block rank, receiver block rank, tag)
using MailKey = std::tuple<int64_t, int, int, int, int>;
std::map<MailKey, torch::Tensor> g_local_mail;

//! every same-process wait; throws once a block job of the Mesh failed
template <class Ready>
bool local_wait(std::unique_lock<std::mutex>& lock, Ready ready,
                std::chrono::minutes cap = std::chrono::hours(24 * 365),
                std::condition_variable& cv = g_local_exchange_cv) {
  bool done = cv.wait_for(lock, cap, [&]() {
    return ready() || (g_local_job_failed && g_local_job_failed());
  });
  TORCH_CHECK(!done || ready(), "same-process wait left: a block job failed");
  return done;
}

// Only blocked calls register here. The exchange mutex protects registration,
// notification and removal, including when a worker exits on failure.
struct MailWaiters {
  std::multimap<MailKey, std::condition_variable*> blocked;

  template <class Ready>
  bool wait(std::unique_lock<std::mutex>& lock, MailKey const& key,
            Ready ready) {
    if (ready()) return true;
    std::condition_variable cv;
    auto entry = blocked.emplace(key, &cv);
    auto remove = c10::make_scope_exit([&] { blocked.erase(entry); });
    return local_wait(lock, ready, std::chrono::minutes(5), cv);
  }

  void notify_one(MailKey const& key) {
    auto entry = blocked.find(key);
    if (entry != blocked.end()) entry->second->notify_one();
  }

  void wake_on_failure() {
    for (auto& entry : blocked) entry.second->notify_one();
  }
};

MailWaiters g_waiting_senders, g_waiting_receivers;

std::pair<int, int> exchange_dz_bounds(LayoutImpl const& layout,
                                       SyncOptions const& opts) {
  if (layout.num_exchange_buffers() < 27) return {0, 0};
  return {opts.dz_min(), opts.dz_max()};
}

LocalExchangeKey make_local_exchange_key(LayoutImpl const& layout,
                                         SyncOptions const& opts) {
  return LocalExchangeKey{
      layout.options->mesh_id(),
      layout.options->process_rank(),
      layout.options->blocks_per_process(),
      opts.dim(),
      opts.phyid(),
      opts.type(),
      opts.intra_panel_only(),
      opts.cross_panel_only(),
      opts.skip_corner(),
      opts.interpolate(),
      layout.options->type(),
      layout.options->device(),
  };
}

}  // namespace

thread_local std::function<bool()> g_local_job_failed;
void wake_local_exchanges() {
  std::lock_guard<std::mutex> lock(g_local_exchange_mutex);
  g_local_exchange_cv.notify_all();
  g_waiting_receivers.wake_on_failure();
  g_waiting_senders.wake_on_failure();
}

void clear_local_exchange(int64_t mesh_id) {
  std::lock_guard<std::mutex> lock(g_local_exchange_mutex);
  auto drop = [&](auto& m) {
    for (auto it = m.begin(); it != m.end();)
      it = std::get<0>(it->first) == mesh_id ? m.erase(it) : std::next(it);
  };
  drop(g_local_mail), drop(g_x1_anchors), drop(g_column_boards);
  for (auto it = g_local_exchange_states.begin();
       it != g_local_exchange_states.end();)
    it = it->first.mesh_id == mesh_id ? g_local_exchange_states.erase(it)
                                      : std::next(it);
}
std::string exchange_buffer_key(SyncOptions const& opts,
                                Variables const& vars) {
  std::ostringstream key;
  key << opts.dim() << ':' << opts.phyid() << ':' << opts.type() << ':'
      << opts.intra_panel_only() << ':' << opts.cross_panel_only() << ':'
      << opts.skip_corner() << ':' << opts.interpolate();
  for (auto const& [name, _] : vars) {
    key << ':' << name;
  }
  return key.str();
}

bool buffer_matches(torch::Tensor const& buffer, torch::Tensor const& source) {
  return buffer.defined() && buffer.sizes() == source.sizes() &&
         buffer.scalar_type() == source.scalar_type() &&
         buffer.device() == source.device();
}

void ensure_like(torch::Tensor& buffer, torch::Tensor const& source) {
  if (!buffer_matches(buffer, source)) buffer = torch::empty_like(source);
}

void LayoutImpl::for_each_direction(
    SyncOptions const& opts,
    std::function<void(int, int, int)> const& fn) const {
  auto [dz_min, dz_max] = exchange_dz_bounds(*this, opts);
  for (int dz = dz_min; dz <= dz_max; ++dz)
    for (int dy = opts.dy_min(); dy <= opts.dy_max(); ++dy)
      for (int dx = opts.dx_min(); dx <= opts.dx_max(); ++dx) {
        if (dz == 0 && dy == 0 && dx == 0) continue;
        if (opts.skip_corner() &&
            std::abs(dz) + std::abs(dy) + std::abs(dx) > 1 &&
            !(dz == 0 && corner_rule() == CornerRule::diagonal))
          continue;
        fn(dy, dx, dz);
      }
}

bool LayoutImpl::_skips_direction(MeshBlockImpl const* pmb,
                                  std::tuple<int, int, int> offset) const {
  auto [dy, dx, dz] = offset;
  return pmb->options->is_physical_boundary(dy, dx, dz);
}

bool LayoutImpl::_in_phase(std::tuple<int, int, int> iloc, int nb,
                           SyncOptions const& opts) const {
  if (!opts.cross_panel_only() && !opts.intra_panel_only()) return true;
  bool same_panel = std::get<2>(iloc) == panel_of(nb);
  return opts.cross_panel_only() ? !same_panel : same_panel;
}

LayoutOptionsImpl::LayoutOptionsImpl() {
  backend(get_env("BACKEND", default_backend()));

  // These enrionment variables will be set by torch.distributed.launch
  // Override by them if they are present
  auto process_rank_env = get_env("PROCESS_RANK", get_env("RANK", "0"));
  auto process_world_size_env =
      get_env("PROCESS_WORLD_SIZE", get_env("WORLD_SIZE", "1"));
  auto world_size_env = get_env("WORLD_SIZE", process_world_size_env);
  int process_world_size_value = std::stoi(process_world_size_env);
  int world_size_value = std::stoi(world_size_env);
  master_addr(get_env("MASTER_ADDR", "127.0.0.1"));
  auto master_port_env = std::getenv("MASTER_PORT");
  if (master_port_env) {
    master_port(std::stoi(master_port_env));
  } else {
    TORCH_CHECK(process_world_size_value == 1 && world_size_value == 1,
                "MASTER_PORT must be set for multi-process runs "
                "(PROCESS_WORLD_SIZE=",
                process_world_size_value, ", WORLD_SIZE=", world_size_value,
                ") so all ranks rendezvous on the same TCPStore");
    master_port(random_master_port());
  }
  process_rank(std::stoi(process_rank_env));
  rank(std::stoi(get_env("RANK", process_rank_env)));
  local_rank(std::stoi(get_env("LOCAL_RANK", "0")));
  process_world_size(process_world_size_value);
  world_size(world_size_value);
  device_id(std::stoi(get_env("DEVICE_ID", "-1")));
  device(get_env("DEVICE", "cpu"));
}

LayoutOptions LayoutOptionsImpl::from_yaml(std::string const& filename,
                                           bool verbose) {
  auto op = LayoutOptionsImpl::create();
  auto node = YAML::LoadFile(filename)["distribute"];
  if (!node) return op;
  read_layout_rows(*op, node, "distribute", verbose);

  if (op->verbose()) report_input(SINFO(LayoutOptions), "distribute", node);

  return op;
}

std::shared_ptr<LayoutImpl> LayoutImpl::create(LayoutOptions const& options,
                                               MeshBlockImpl* p,
                                               std::string const& name) {
  (void)name;

  std::shared_ptr<LayoutImpl> pl;
  if (options->type() == "slab") {
    pl = std::make_shared<SlabLayoutImpl>(options, p);
  } else if (options->type() == "cubed") {
    pl = std::make_shared<CubedLayoutImpl>(options, p);
  } else if (options->type() == "cubed-sphere") {
    pl = std::make_shared<CubedSphereLayoutImpl>(options, p);
  } else {
    TORCH_CHECK(false, "Unsupported layout type: ", options->type());
  }

  return pl;
}

LayoutImpl::~LayoutImpl() = default;

void LayoutImpl::_prepare_local_exchange(MeshBlockImpl const* pmb,
                                         SyncOptions const& opts) {
  if (options->blocks_per_process() <= 1) return;
  // Mesh::to can move a block after its layout was constructed.
  auto device = pmb->pcoord->x2v.device();
  if (options->device() == "cuda")
    device = torch::Device(pmb->options->device_str());

#ifdef USE_CUDA
  std::optional<c10::cuda::CUDAStream> current_stream;
  if (device.is_cuda()) {
    current_stream.emplace(c10::cuda::getCurrentCUDAStream(device.index()));
  }
#endif

  auto key = make_local_exchange_key(*this, opts);
  int expected = options->blocks_per_process();
  std::unique_lock<std::mutex> lock(g_local_exchange_mutex);
  auto& state = g_local_exchange_states[key];
  int generation = state.generation;
  int local = options->local_block_index(options->rank());
  state.layouts.resize(expected);
  state.grids.resize(expected);
  auto grid = std::make_tuple(options->px(), options->py(), options->pz(),
                              options->periodic_x(), options->periodic_y(),
                              options->periodic_z());
  if (state.layouts.at(local) != this || state.grids[local] != grid) {
    state.layouts[local] = this;
    state.grids[local] = grid;
    state.plan.reset();
  }
  bool cpu = device.is_cpu();

#ifdef USE_CUDA
  if (current_stream) {
    if (state.arrival_events.size() != expected) {
      state.arrival_events.resize(expected);
    }
    auto& arrival_event = state.arrival_events.at(local);
    if (!arrival_event) {
      arrival_event = std::make_shared<at::cuda::CUDAEvent>();
    }
    arrival_event->record(*current_stream);
    if (!state.completion_event) {
      state.completion_event = std::make_shared<at::cuda::CUDAEvent>();
    }
  }
#endif

  state.arrived += 1;
  if (state.arrived == expected) {
    lock.unlock();
    std::exception_ptr error;
#ifdef USE_CUDA
    auto completion_event = state.completion_event;
#endif
    try {
#ifdef USE_CUDA
      if (current_stream) {
        for (auto const& event : state.arrival_events) {
          TORCH_CHECK(event != nullptr,
                      "missing CUDA arrival event for local exchange");
          event->block(*current_stream);
        }
      }
#endif
      if (!state.plan) state.plan.emplace(state.layouts, opts);
      if (!cpu) {
        state.plan->copy_device(state.layouts, device, state.seam_copies);
      }
#ifdef USE_CUDA
      if (current_stream && completion_event) {
        completion_event->record(*current_stream);
      }
#endif
    } catch (...) {
      error = std::current_exception();
    }
    lock.lock();
    state.error = error;
    state.ready = true;
    state.released = expected;
    g_local_exchange_cv.notify_all();
  } else {
    local_wait(lock,
               [&]() { return state.ready && state.generation == generation; });
  }

#ifdef USE_CUDA
  if (state.error == nullptr && state.completion_event && current_stream) {
    auto completion_event = state.completion_event;
    lock.unlock();
    completion_event->block(*current_stream);
    lock.lock();
  }
#endif

  if (cpu && !state.error) {
    lock.unlock();
    std::exception_ptr copy_error;
    try {
      state.plan->visit(local, this, [](auto dst, auto src) {
        TORCH_CHECK(src.device().is_cpu() && dst.device().is_cpu(),
                    "local CPU exchange requires CPU halo buffers");
        dst.copy_(src);
      });
    } catch (...) {
      copy_error = std::current_exception();
    }
    lock.lock();
    if (copy_error && !state.error) state.error = copy_error;
  }

  // Every receiver must finish reading its peers before any sender repacks.
  state.released -= 1;
  if (state.released == 0) {
    state.arrived = 0;
    state.ready = false;
    state.completed_error = std::exchange(state.error, nullptr);
    state.generation += 1;
    g_local_exchange_cv.notify_all();
  } else {
    local_wait(lock, [&]() { return state.generation != generation; });
  }
  if (state.completed_error) std::rethrow_exception(state.completed_error);
}

std::tuple<int, int, int> LayoutImpl::_remap_exchange_offset(
    std::tuple<int, int, int> iloc, int dy, int dx, int dz) const {
  int dx_sgn = 1;
  int dy_sgn = 1;
  int dz_sgn = 1;

  if (options->periodic_x() && options->px() == 2 && std::get<0>(iloc) == 0) {
    dx_sgn = -1;
  }

  if (options->periodic_y() && options->py() == 2 && std::get<1>(iloc) == 0) {
    dy_sgn = -1;
  }

  if (options->periodic_z() && options->pz() == 2 && std::get<2>(iloc) == 0) {
    dz_sgn = -1;
  }

  return {dy_sgn * dy, dx_sgn * dx, dz_sgn * dz};
}

std::tuple<int, int, int> LayoutImpl::_peer_exchange_offset(
    int peer_rank, int target_rank, SyncOptions const& opts,
    std::tuple<int, int, int> offset) const {
  (void)peer_rank;
  (void)target_rank;
  (void)opts;
  auto [dy, dx, dz] = offset;
  return {-dy, -dx, -dz};
}

void LayoutImpl::serialize(MeshBlockImpl const* pmb, Variables& vars,
                           SyncOptions const& opts) {
  if (options->verbose()) {
    SINFO(Layout) << "serializing data into send buffers\n";
  }

  // Get my logical location
  auto iloc = loc_of(options->rank());

  auto& cache = pmb->exchange_buffer_cache[exchange_buffer_key(opts, vars)];
  cache.send.resize(num_exchange_buffers());
  cache.recv.resize(num_exchange_buffers());

  for_each_direction(opts, [&](int dy, int dx, int dz) {
    std::tuple<int, int, int> offset(dy, dx, dz);
    if (_skips_direction(pmb, offset)) return;
    int nb = neighbor_rank(iloc, offset);
    if (nb < 0) return;  // no neighbor

    // Get the interior part for this direction
    auto sub = pmb->part(offset, PartOptions().exterior(false));

    // Copy data from mesh to send buffer
    int bid = get_buffer_id(offset);
    int count = 0;
    auto& cached_send = cache.send[bid];
    auto& cached_recv = cache.recv[bid];
    cached_send.resize(vars.size());
    cached_recv.resize(vars.size());
    for (auto& [name, var] : vars) {
      auto source = var.index(sub);
      ensure_like(cached_send[count], source);
      cached_send[count].copy_(source);
      ensure_like(cached_recv[count], cached_send[count]);
      count++;
    }
    pmb->send_bufs[bid] = cached_send;
    pmb->recv_bufs[bid] = cached_recv;
  });
}

void LayoutImpl::launch_exchange(MeshBlockImpl const* pmb,
                                 SyncOptions const& opts,
                                 std::vector<CommWorkPtr>& works) {
  _prepare_local_exchange(pmb, opts);

  exchange_remote(pmb, opts, works);
}

void LayoutImpl::exchange_remote(MeshBlockImpl const* pmb,
                                 SyncOptions const& opts,
                                 std::vector<CommWorkPtr>& works) {
  TORCH_CHECK(owner() != nullptr,
              "[Layout:exchange_remote] layout has no owning MeshBlock");
  TORCH_CHECK(pmb != nullptr,
              "[Layout:exchange_remote] MeshBlock pointer is null");

  if (options->verbose()) {
    SINFO(Layout) << "performing communication\n";
  }

  // Get my rank
  auto rank = options->rank();

  // Get my logical location
  auto iloc = loc_of(rank);

  std::vector<RemoteExchangeOp> remote_ops;

  // the order of the first block is swapped for a periodic axis of two blocks
  // (_remap_exchange_offset); a cubed-sphere sync keeps this phase's peers
  for_each_direction(opts, [&](int dy_, int dx_, int dz_) {
    auto offset = _remap_exchange_offset(iloc, dy_, dx_, dz_);
    auto [dy, dx, dz] = offset;
    if (_skips_direction(pmb, offset)) return;
    int nb = neighbor_rank(iloc, offset);
    if (nb < 0) return;  // no neighbor
    if (!_in_phase(iloc, nb, opts)) return;

    int r = get_buffer_id(offset);
    int remote_process = options->owner_process_rank(nb);
    bool is_remote = remote_process != options->process_rank();

    if (is_remote) {
      int remote_local_block = options->local_block_index(nb);
      int local_block = options->local_block_index(rank);
      auto peer_offset = _peer_exchange_offset(nb, rank, opts, offset);
      int send_id =
          make_comm_tag(remote_local_block, peer_offset, opts.phyid());
      int recv_id = make_comm_tag(local_block, offset, opts.phyid());
      remote_ops.push_back({this, remote_process, local_block,
                            remote_local_block, r, send_id, recv_id, offset,
                            peer_offset});
    } else if (nb == rank) {  // self-send
      // the reversed direction is the receiving slot only on a flat layout;
      // across a cubed-sphere seam the peer's offset is rotated
      // (_peer_exchange_offset), so this copy would fill the wrong ghosts
      TORCH_CHECK(dynamic_cast<CubedSphereLayoutImpl const*>(this) == nullptr,
                  "exchange_remote: cubed-sphere block ", rank,
                  " is its own neighbour in direction (", dy, ",", dx, ",", dz,
                  "); a self-send across a panel seam is unsupported, since "
                  "its receiving slot is not the reversed direction");
      int r1 = get_buffer_id(std::tuple<int, int, int>(-dy, -dx, -dz));
      for (int n = 0; n < pmb->recv_bufs[r].size(); ++n)
        pmb->recv_bufs[r1][n].copy_(pmb->send_bufs[r][n]);
    }
  });

  if (remote_ops.empty()) return;
  TORCH_CHECK(has_process_group(),
              "[Layout:exchange_remote] remote communication requires an "
              "initialized process group");

  // P1: a capture's warm-ups and capture pass reach no other rank (it meets
  // this one once per stage, at the replay): the ghosts they fill are thrown
  // away, so they take this block's own packed cells, which are valid states
  if (in_capture_rehearsal()) {
    // only inside a cut: a captured local copy would never reach the rank
    refuse_in_segment_capture("an exchange with another rank");
    for (auto const& op : remote_ops) {
      auto const& sends = pmb->send_bufs[op.buffer_id];
      auto const& recvs = pmb->recv_bufs[op.buffer_id];
      for (size_t n = 0; n < sends.size(); ++n) recvs[n].copy_(sends[n]);
    }
    return;
  }

  std::lock_guard<std::mutex> lock(g_process_comm_mutex);
  bool coalescing = comm->supports_coalescing();
  if (coalescing) {
    comm->start_coalescing();
  }
  for (auto const& op : remote_ops) {
    exchange_each_var(*comm, pmb->send_bufs[op.buffer_id],
                      pmb->recv_bufs[op.buffer_id], op.remote_process,
                      op.send_tag, op.recv_tag, works);
  }
  if (coalescing) {
    auto coalesced_work = comm->end_coalescing();
    if (coalesced_work) {
      works.push_back(coalesced_work);
    }
  }
}

void exchange_each_var(ProcessGroupContext const& comm,
                       std::vector<torch::Tensor>& sends,
                       std::vector<torch::Tensor>& recvs, int peer,
                       int send_tag, int recv_tag,
                       std::vector<CommWorkPtr>& works) {
  TORCH_CHECK(sends.size() <= 32768,
              "too many variables in one exchange: ", sends.size());
  for (int n = 0; n < sends.size(); ++n) {
    std::vector<torch::Tensor> send = {sends[n]}, recv = {recvs[n]};
    auto send_work = comm.send(send, peer, send_tag + n * 65536);
    if (send_work) works.push_back(send_work);
    auto recv_work = comm.recv(recv, peer, recv_tag + n * 65536);
    if (recv_work) works.push_back(recv_work);
  }
}

void LayoutImpl::deserialize(MeshBlockImpl const* pmb, Variables& vars,
                             SyncOptions const& opts) const {
  if (options->verbose()) {
    SINFO(Layout) << "deserializing data from receive buffers\n";
  }

  // Get my logical location
  auto iloc = loc_of(options->rank());

  for_each_direction(opts, [&](int dy, int dx, int dz) {
    std::tuple<int, int, int> offset(dy, dx, dz);
    if (_skips_direction(pmb, offset)) return;
    int nb = neighbor_rank(iloc, offset);
    if (nb < 0) return;  // no neighbor

    // Get the exterior (ghost zone) part for this direction
    auto sub = pmb->part(offset, PartOptions().exterior(true));

    // Copy data from receive buffer to mesh ghost zones
    int bid = get_buffer_id(offset);
    int count = 0;
    for (auto& [name, var] : vars) {
      var.index_put_(sub, pmb->recv_bufs[bid][count++]);
    }
  });
}

void LayoutImpl::fill_corners(MeshBlockImpl const* pmb, Variables& vars) const {
  // Under CornerRule::diagonal the exchange already wrote every corner that
  // has a diagonal neighbour (a periodic image included); the others, and
  // every corner under CornerRule::synthesized, are 0.5 * (edge + edge).
  auto iloc = loc_of(options->rank());
  auto synthesize = [&](int dy, int dx) {
    std::tuple<int, int, int> corner(dy, dx, 0);
    if (corner_rule() == CornerRule::diagonal &&
        !_skips_direction(pmb, corner) && neighbor_rank(iloc, corner) >= 0)
      return;
    auto sub = pmb->part(corner, PartOptions().exterior(true));
    auto sub_x2 = pmb->part({0, dx, 0}, PartOptions().exterior(true));
    auto sub_x3 = pmb->part({dy, 0, 0}, PartOptions().exterior(true));
    for (auto& [name, var] : vars) {
      auto var_x2 = var.index(sub_x2).select(-3, dy < 0 ? 0 : -1).unsqueeze(-3);
      auto var_x3 = var.index(sub_x3).select(-2, dx < 0 ? 0 : -1).unsqueeze(-2);
      var.index_put_(sub, 0.5 * (var_x2 + var_x3));
    }
  };
  synthesize(-1, -1);
  synthesize(-1, 1);
  synthesize(1, -1);
  synthesize(1, 1);
}

void LayoutImpl::finalize(MeshBlockImpl const* pmb, Variables& vars,
                          SyncOptions const& opts,
                          std::vector<CommWorkPtr>& works) {
  // Wait for all operations to complete
  for (auto& work : works) {
    if (work) {
      work->wait();
    }
  }
  // Deserialize received data into ghost zones
  deserialize(pmb, vars, opts);

  // Corners are synthesized from the edge strips, so neither half of a split
  // sync may do it; `exchange` calls fill_corners once, after both.
  if (opts.skip_corner() && !opts.cross_panel_only() &&
      !opts.intra_panel_only()) {
    fill_corners(pmb, vars);
  }

  // Completed point-to-point work is sufficient; a global barrier would
  // serialize otherwise independent exchanges.
  works.clear();
}

torch::Tensor LayoutImpl::gather_x1(torch::Tensor const& piece) {
  refuse_in_segment_capture("the x1 column gather");
  int pz = options->pz();
  if (pz <= 1) return piece;
  auto [rx, ry, rz] = loc_of(options->rank());
  int proc = options->process_rank();
  int bpp = std::max(1, options->blocks_per_process());
  int me = options->local_block_index(options->rank());
  std::vector<torch::Tensor> pieces(pz);
  pieces[rz] = piece.contiguous();
#ifdef USE_CUDA
  // the other blocks read this piece on their own streams
  if (piece.is_cuda()) c10::cuda::getCurrentCUDAStream().synchronize();
#endif

  // a remote piece is one contiguous tensor per message (Gloo)
  std::vector<int> local;
  std::vector<std::vector<torch::Tensor>> bufs;
  bufs.reserve(2 * pz);
  std::vector<CommWorkPtr> works;
  for (int k = 0; k < pz; ++k) {
    int nb = rank_of({rx, ry, k});
    int owner = options->owner_process_rank(nb);
    if (owner == proc) {
      local.push_back(k);
      continue;
    }
    TORCH_CHECK(has_process_group(),
                "[Layout:gather_x1] a remote column piece requires an "
                "initialized process group");
    int peer = options->local_block_index(nb);
    pieces[k] = torch::empty_like(pieces[rz]);  // blocks split x1 evenly
    std::lock_guard<std::mutex> lock(g_process_comm_mutex);
    bufs.push_back({pieces[rz]});  // tag: sender, receiver; above exchange tags
    auto send = comm->send(bufs.back(), owner, (1 << 24) + me * bpp + peer);
    if (send) works.push_back(send);
    bufs.push_back({pieces[k]});
    auto recv = comm->recv(bufs.back(), owner, (1 << 24) + peer * bpp + me);
    if (recv) works.push_back(recv);
  }

  int nlocal = local.size();
  if (nlocal > 1) {
    std::unique_lock<std::mutex> lock(g_local_exchange_mutex);
    auto& board = g_column_boards[{options->mesh_id(), proc, rx, ry}];
    local_wait(lock, [&]() { return !board.full; });
    board.pieces[rz] = pieces[rz];
    if (++board.posted == nlocal) {
      board.full = true;
      g_local_exchange_cv.notify_all();
    } else {
      local_wait(lock, [&]() { return board.full; });
    }
    for (int k : local) pieces[k] = board.pieces.at(k);
  }
  for (auto& work : works) work->wait();

  auto column = torch::cat(pieces, -1);
#ifdef USE_CUDA
  // done reading the other blocks' pieces before the board lets them go
  if (column.is_cuda()) c10::cuda::getCurrentCUDAStream().synchronize();
#endif
  if (nlocal > 1) {
    std::lock_guard<std::mutex> lock(g_local_exchange_mutex);
    auto& board = g_column_boards[{options->mesh_id(), proc, rx, ry}];
    if (++board.taken == nlocal) {
      board = ColumnBoard();
      g_local_exchange_cv.notify_all();
    }
  }
  return column;
}

// A seam can be one-way (a flux owner sends and its peer only receives).
// Submit every remote side of the block in one group, retaining the distinct
// block and side tags. Do not hold the process lock during work or waits.
void Exchange::post_remote(std::vector<SeamSide*>& remote, int tag,
                           std::vector<CommWorkPtr>& pending) const {
  auto layout = pmb_->get_layout();
  TORCH_CHECK(layout->has_process_group(),
              "[Exchange:seam] a remote block requires a process group");
  auto& comm = *layout->comm;
  auto opts = layout->options;
  int bpp = std::max(1, opts->blocks_per_process());
  TORCH_CHECK(bpp <= 16, "[Exchange:seam] at most 16 blocks per process");
  int me = opts->local_block_index(opts->rank());
  std::lock_guard<std::mutex> lock(g_process_comm_mutex);
  bool grouped = comm.supports_coalescing();
  if (grouped) comm.start_coalescing();
  for (auto* s : remote) {
    int peer = opts->local_block_index(s->peer);
    int proc = opts->owner_process_rank(s->peer);
    if (s->send.defined()) {
      std::vector<torch::Tensor> buf{s->send};
      int id = tag + s->peer_side + (me * bpp + peer) * 0x10000;
      if (auto w = comm.send(buf, proc, id)) pending.push_back(w);
    }
    if (s->take) {
      std::vector<torch::Tensor> buf{s->recv};
      int id = tag + s->side + (peer * bpp + me) * 0x10000;
      if (auto w = comm.recv(buf, proc, id)) pending.push_back(w);
    }
  }
  if (grouped) {
    if (auto w = comm.end_coalescing()) pending.push_back(w);
  }
}

CommWorkPtr LayoutImpl::send_to_block(std::vector<torch::Tensor>& tensors,
                                      int block_rank, int tag) {
  refuse_in_segment_capture("a send to a block");
  TORCH_CHECK(has_process_group(),
              "[Layout:send_to_block] a remote block requires an initialized "
              "process group");
  int bpp = std::max(1, options->blocks_per_process());
  TORCH_CHECK(bpp <= 16,
              "[Layout:send_to_block] at most 16 blocks per process");
  int me = options->local_block_index(options->rank());
  int peer = options->local_block_index(block_rank);
  std::lock_guard<std::mutex> lock(g_process_comm_mutex);
  return comm->send(tensors, options->owner_process_rank(block_rank),
                    tag + (me * bpp + peer) * 0x10000);
}

CommWorkPtr LayoutImpl::recv_from_block(std::vector<torch::Tensor>& tensors,
                                        int block_rank, int tag) {
  refuse_in_segment_capture("a receive from a block");
  TORCH_CHECK(has_process_group(),
              "[Layout:recv_from_block] a remote block requires an "
              "initialized process group");
  int bpp = std::max(1, options->blocks_per_process());
  TORCH_CHECK(bpp <= 16,
              "[Layout:recv_from_block] at most 16 blocks per process");
  int me = options->local_block_index(options->rank());
  int peer = options->local_block_index(block_rank);
  std::lock_guard<std::mutex> lock(g_process_comm_mutex);
  return comm->recv(tensors, options->owner_process_rank(block_rank),
                    tag + (peer * bpp + me) * 0x10000);
}

torch::Tensor LayoutImpl::take_x1_anchor(int above, torch::Tensor const& like,
                                         int tag) {
  refuse_in_segment_capture("the x1 anchor take");
  if (above < 0) return torch::Tensor();
  if (!is_local_block(above)) {
    std::vector<torch::Tensor> rbuf = {torch::empty_like(like)};
    recv_from_block(rbuf, above, tag)->wait();
    return rbuf[0];
  }
  // the block above runs on another thread of this process (Mesh advances
  // local blocks together); a caller stepping them one by one must go top
  // down, or this would wait forever
  std::tuple<int64_t, int, int> key = {
      options->mesh_id(), options->process_rank(), options->rank()};
  std::unique_lock<std::mutex> lock(g_local_exchange_mutex);
  bool posted = local_wait(
      lock, [&]() { return g_x1_anchors.count(key); }, std::chrono::minutes(5));
  TORCH_CHECK(posted, "[Layout:take_x1_anchor] block ", options->rank(),
              " waited 5 min for the x1 reference of block ", above,
              " above it in this process; local blocks must run concurrently "
              "or from the x1 top down");
  auto anchor = g_x1_anchors.at(key);
  g_x1_anchors.erase(key);
#ifdef USE_CUDA
  // written on the poster's stream, freed after use on this one
  if (anchor.is_cuda()) anchor.record_stream(c10::cuda::getCurrentCUDAStream());
#endif
  return anchor;
}

void LayoutImpl::pass_x1_anchor(int below, torch::Tensor const& face, int tag) {
  refuse_in_segment_capture("the x1 anchor pass");
  if (below < 0) return;
  if (!is_local_block(below)) {
    std::vector<torch::Tensor> sbuf = {face.contiguous()};
    send_to_block(sbuf, below, tag)->wait();
    return;
  }
  auto posted = face.contiguous();
#ifdef USE_CUDA
  // the block below reads this face on its own stream
  if (posted.is_cuda()) c10::cuda::getCurrentCUDAStream().synchronize();
#endif
  std::lock_guard<std::mutex> lock(g_local_exchange_mutex);
  g_x1_anchors[{options->mesh_id(), options->process_rank(), below}] = posted;
  g_local_exchange_cv.notify_all();
}

void LayoutImpl::post_to_local_block(int block_rank, torch::Tensor const& t,
                                     int tag) {
  refuse_in_segment_capture("a post to a local block");
  TORCH_CHECK(is_local_block(block_rank), "[Layout:post_to_local_block] block ",
              block_rank, " is not in this process");
  auto posted = t.contiguous();
#ifdef USE_CUDA
  // the receiving block reads this tensor on its own stream
  if (posted.is_cuda()) c10::cuda::getCurrentCUDAStream().synchronize();
#endif
  MailKey key = {options->mesh_id(), options->process_rank(), options->rank(),
                 block_rank, tag};
  std::unique_lock<std::mutex> lock(g_local_exchange_mutex);
  // one message per (sender, receiver, tag) in flight: wait for the previous
  // one to be taken
  bool free = g_waiting_senders.wait(lock, key,
                                     [&] { return !g_local_mail.count(key); });
  TORCH_CHECK(free, "[Layout:post_to_local_block] block ", options->rank(),
              " waited 5 min for block ", block_rank,
              " to take its previous message, tag ", tag);
  g_local_mail[key] = posted;
  g_waiting_receivers.notify_one(key);
}

torch::Tensor LayoutImpl::take_from_local_block(int block_rank, int tag) {
  refuse_in_segment_capture("a take from a local block");
  TORCH_CHECK(is_local_block(block_rank),
              "[Layout:take_from_local_block] block ", block_rank,
              " is not in this process");
  MailKey key = {options->mesh_id(), options->process_rank(), block_rank,
                 options->rank(), tag};
  std::unique_lock<std::mutex> lock(g_local_exchange_mutex);
  bool posted = g_waiting_receivers.wait(
      lock, key, [&] { return g_local_mail.count(key); });
  TORCH_CHECK(posted, "[Layout:take_from_local_block] block ", options->rank(),
              " waited 5 min for block ", block_rank, ", tag ", tag,
              "; local blocks must run concurrently");
  auto t = g_local_mail.at(key);
  g_local_mail.erase(key);
  g_waiting_senders.notify_one(key);
#ifdef USE_CUDA
  // written on the poster's stream, freed after use on this one
  if (t.is_cuda()) t.record_stream(c10::cuda::getCurrentCUDAStream());
#endif
  return t;
}

void LayoutImpl::_init_process_group() {
  if (!use_process_group()) return;
  comm = ProcessGroupContext::create(options);
}

}  // namespace snap
