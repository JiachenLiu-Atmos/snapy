#include <gtest/gtest.h>

#include <cstdlib>
#include <snap/layout/layout.hpp>
#include <snap/layout/process_group.hpp>
#include <string>

TEST(UCX, shared_worker_progress_default) {
  // Only group setup and a host barrier are needed to test the layout hint.
  auto opts = snap::LayoutOptionsImpl::create();
  ASSERT_EQ(opts->process_world_size(), 2);
  opts->backend("ucx").device("cuda").verbose(true).blocks_per_process(1);
  const char* forced = std::getenv("COMMUX_ACTIVE_PROGRESS");
  const bool single_active = !forced || std::string(forced) == "1";

  testing::internal::CaptureStdout();
  auto single = snap::ProcessGroupContext::create(opts);
  auto log = testing::internal::GetCapturedStdout();
  EXPECT_NE(log.find(single_active ? "UCX progress mode: busy polling"
                                   : "UCX progress mode: timed wait"),
            std::string::npos);

  auto multi_opts = std::make_shared<snap::LayoutOptionsImpl>(*opts);
  multi_opts->blocks_per_process(3);
  testing::internal::CaptureStdout();
  auto multi = snap::ProcessGroupContext::create(multi_opts);
  log = testing::internal::GetCapturedStdout();
  EXPECT_EQ(single, multi);
  EXPECT_EQ(log.find("UCX progress mode: timed wait") != std::string::npos,
            forced == nullptr);

  testing::internal::CaptureStdout();
  auto reused = snap::ProcessGroupContext::create(opts);
  log = testing::internal::GetCapturedStdout();
  EXPECT_EQ(reused, multi);
  EXPECT_EQ(log.find("UCX progress mode:"), std::string::npos);
}
