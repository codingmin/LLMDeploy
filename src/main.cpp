#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "deploy/IModelDeploy.h"
#include "deploy/LabelString.h"
#include "deploy/ModelDeployHelper.h"
#include "deploy/ModelDeployTensorRT.h"

int main(int argc, char* argv[]) {
  if (argc != 2) {
    std::cout << "Usage: " << argv[0] << " <path_to_onnx_model_file>" << std::endl;
    return 1;
  }
  const std::string model_path = argv[1];

  try {
    std::cout << "Loading model from: " << model_path << std::endl;

    std::shared_ptr<IModelDeploy> model_deploy = std::make_shared<ModelDeployTensorRT>();
    model_deploy->LoadModel(model_path);

    // 单张图片推理: 预处理 -> 推理 -> 输出预测类别
    const std::vector<float> preprocessed_image =
        ModelDeployHelper::PreprocessImage("fishOne.jpg", 224, 224);
    const std::vector<float> result =
        model_deploy->Inference(preprocessed_image, nvinfer1::Dims{4, {1, 3, 224, 224}});
    const int max_index = ModelDeployHelper::GetMaxValueIndex(result);
    std::cout << "Predicted class index: " << max_index << "; predicted class name: "
              << imagenet_zh_labels[max_index] << std::endl;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << std::endl;
    return 1;
  } catch (...) {
    std::cerr << "error: unknown exception" << std::endl;
    return 1;
  }

  return 0;
}
