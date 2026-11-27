#ifndef LLMDEPLOY_NVTX_RANGE_H_
#define LLMDEPLOY_NVTX_RANGE_H_

// NVTX push/pop range for Nsight Systems timeline profiling.
// RAII: the range is closed even if the scope exits via exception.
#include <nvtx3/nvToolsExt.h>

class NvtxRange {
 public:
  explicit NvtxRange(const char* name) { nvtxRangePushA(name); }
  ~NvtxRange() { nvtxRangePop(); }

  NvtxRange(const NvtxRange&) = delete;
  NvtxRange& operator=(const NvtxRange&) = delete;
};

#endif  // LLMDEPLOY_NVTX_RANGE_H_
