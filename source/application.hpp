#pragma once

#include "graphics_internal.hpp"

namespace application {

bool initialize(const char* executable_path);
void shutdown();

void update();
void render(const graphics::internal::FrameData& fd);

} // namespace application
