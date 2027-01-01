#pragma once

// The GGUF reader, from campello_weights.
// This header makes its names available in campello_llm.

#include <campello_llm/weights_file.hpp>
#include <campello_weights/gguf_reader.hpp>

namespace systems::leal::campello_llm
{

    using campello_weights::GgufValueType;
    using campello_weights::GgufValue;
    using campello_weights::GgufFile;
    using campello_weights::loadGgufFromMemory;
    using campello_weights::loadGgufFromFile;
    using campello_weights::GgufTensorInfo;
    using campello_weights::GgufFileInfo;
    using campello_weights::loadGgufInfoFromFile;

} // namespace systems::leal::campello_llm
