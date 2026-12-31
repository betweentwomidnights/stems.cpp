#pragma once

#include "separator.h"

namespace st {

std::unique_ptr<Separator> load_stem_fission(const std::string& path, const char* device, int threads);

} // namespace st
