#pragma once

// The safetensors reader, from campello_weights.
// This header makes its names available in campello_llm.

#include <campello_llm/weights_file.hpp>
#include <campello_weights/safetensors_reader.hpp>

namespace systems::leal::campello_llm
{

    using campello_weights::SafetensorsFile;
    using campello_weights::loadSafetensorsFromMemory;
    using campello_weights::loadSafetensorsFromFile;

} // namespace systems::leal::campello_llm
