#ifndef LLMDEPLOY_I_MODEL_DEPLOY_H_
#define LLMDEPLOY_I_MODEL_DEPLOY_H_

#include <string>
#include <vector>

class IModelDeploy {
 public:
  IModelDeploy() = default;
  virtual ~IModelDeploy() = default;

  virtual void LoadModel(const std::string& model_path) = 0;

  virtual std::vector<float> Inference(const std::vector<float>& input_image) = 0;
};
#endif
