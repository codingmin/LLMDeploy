#ifndef LLMDEPLOY_MODEL_DEPLOY_HELPER_H_
#define LLMDEPLOY_MODEL_DEPLOY_HELPER_H_

#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

class ModelDeployHelper {
 public:
  ModelDeployHelper() = delete;

  static std::vector<float> PreprocessImage(const std::string& image_path,const int target_h,
                                            const int target_w);

  static std::vector<float> PreprocessImage(const cv::Mat& input, const int target_h, const int target_w,
                                            const bool normalize = true);
};
#endif
