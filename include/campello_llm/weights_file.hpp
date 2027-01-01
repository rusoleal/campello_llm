#pragma once

// What weights files have in common, from campello_weights.
// This header makes its names available in campello_llm.

#include <campello_weights/weights_file.hpp>

namespace systems::leal::campello_llm
{

    using campello_weights::WeightDType;
    using campello_weights::weightDTypeSize;
    using campello_weights::TensorInfo;
    using campello_weights::WeightsFile;

} // namespace systems::leal::campello_llm
