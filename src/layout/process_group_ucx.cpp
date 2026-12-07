#include <commux/process_group_ucx.hpp>
#include <cstdlib>
#include <iostream>

#include "layout.hpp"
#include "process_group.hpp"

namespace snap {
namespace {

void set_default_env(char const* name, char const* value) {
  if (std::getenv(name) == nullptr) {
    setenv(name, value, /*overwrite=*/0);
  }
}

}  // namespace

void ProcessGroupContext::_init_ucx() {
  // commux owns CUDA stream synchronization. In particular, grouped point-to-
  // point operations are flushed after one stream synchronization at
  // endCoalescing(); synchronizing each buffer here would defeat that batching.
  set_default_env("COMMUX_COALESCE", "1");
  set_default_env("COMMUX_GROUP", "1");
  if (options_->device() == "cpu") {
    set_default_env("UCX_TLS", "^cuda_copy,cuda_ipc,gdr_copy");
  }
  ucx_ = c10::make_intrusive<commux::ProcessGroupUCX>(
      store, options_->process_rank(), options_->process_world_size());
  _configure_ucx_progress(options_, /*shared=*/false);
  owns_process_group_ = true;
}

void ProcessGroupContext::_configure_ucx_progress(LayoutOptions const& opts,
                                                  bool shared) {
  bool active = opts->device() == "cuda" && opts->blocks_per_process() == 1;
  // A cached worker can serve several meshes. Keep its default timed once a
  // multi-block or CPU layout shares it, regardless of mesh creation order.
  if (shared && active) return;
  auto& group = static_cast<commux::ProcessGroupUCX&>(*ucx_);
  bool previous = group.active_progress();
  group.set_active_progress_default(active);
  if (opts->verbose() && (!shared || previous != group.active_progress())) {
    std::cout << "[Process " << opts->process_rank() << "] UCX progress mode: "
              << (group.active_progress() ? "busy polling" : "timed wait")
              << "\n";
  }
}

}  // namespace snap
