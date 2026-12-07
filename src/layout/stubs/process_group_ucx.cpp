#include <snap/layout/process_group.hpp>
#include <stdexcept>

namespace snap {

void ProcessGroupContext::_init_ucx() {
  throw std::runtime_error(
      "backend=ucx requested, but snapy was built without UCX support");
}

void ProcessGroupContext::_configure_ucx_progress(LayoutOptions const&, bool) {}

}  // namespace snap
