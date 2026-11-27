import onnx
import numpy as np

model = onnx.load("model.onnx")
total_params = 0
for init in model.graph.initializer:
    # 每个权重tensor元素数量
    cnt = np.prod(init.dims)
    total_params += cnt
print(f"总参数量：{total_params:,}  ({total_params/1e6:.2f} M)")
