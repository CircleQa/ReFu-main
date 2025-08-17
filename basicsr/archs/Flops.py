import torch
import torch.nn as nn
from torchvision.models import resnet50
from basicsr.archs.BCMablation_arch import BCMnumber
from basicsr.archs.underwaterabalationnew_arch import abalation_new
import time
from thop import profile, clever_format
import numpy as np

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")


model = abalation_new().to(device)
model.eval()  # 设置为评估模式
print("模型已创建并移至设备")

# 2. 创建模拟输入数据 (根据你的模型输入尺寸调整)
batch_size = 1
input_shape = (3, 256, 256)  # 标准ResNet输入尺寸
dummy_input = torch.randn(batch_size, *input_shape).to(device)
print(f"创建模拟输入: 尺寸 {dummy_input.shape}")

# 3. 计算FLOPs和参数数量
def calculate_flops(model, input_tensor):
    flops, params = profile(model, inputs=(input_tensor,), verbose=False)
    flops, params = clever_format([flops, params], "%.3f")
    return flops, params

flops, params = calculate_flops(model, dummy_input)
print(f"FLOPs: {flops}, 参数数量: {params}")

# 4. 测量推理时间
def measure_inference_time(model, input_tensor, repetitions=100):
    # 预热 - 让GPU达到稳定状态
    for _ in range(10):
        _ = model(input_tensor)

    # 同步GPU
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # 测量时间
    timings = []
    with torch.no_grad():
        for _ in range(repetitions):
            start_time = time.perf_counter()
            _ = model(input_tensor)

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            end_time = time.perf_counter()
            timings.append(end_time - start_time)

    # 计算统计信息
    mean_time = np.mean(timings) * 1000  # 转换为毫秒
    std_time = np.std(timings) * 1000
    fps = 1000 / mean_time if mean_time > 0 else float('inf')

    return mean_time, std_time, fps

# 测量推理时间
mean_time, std_time, fps = measure_inference_time(model, dummy_input)
print("\n推理时间统计:")
print(f"- 平均时间: {mean_time:.4f} ± {std_time:.4f} ms")
print(f"- FPS: {fps:.2f} (每秒帧数)")
print(f"- 批量大小: {batch_size}")

# 5. 不同批量大小的性能分析
print("\n不同批量大小的性能分析:")
batch_sizes = [1, 2, 4, 8, 16, 32]
results = []

for bs in batch_sizes:
    try:
        # 创建新输入
        dummy_input = torch.randn(bs, *input_shape).to(device)

        # 测量时间
        mean_time, std_time, fps = measure_inference_time(model, dummy_input)

        # 计算FLOPs
        flops, _ = calculate_flops(model, dummy_input)

        results.append((bs, mean_time, fps, flops))
        print(f"批量 {bs:2d} | 时间: {mean_time:7.3f} ms | FPS: {fps:7.1f} | FLOPs: {flops}")
    except RuntimeError as e:
        print(f"批量 {bs} 失败: {str(e)} (可能是内存不足)")

# 打印结果表格
print("\n性能汇总:")
print("批量大小 | 推理时间(ms) | FPS     | FLOPs")
print("-" * 50)
for bs, t, fps, flops in results:
    print(f"{bs:8d} | {t:10.3f} | {fps:7.1f} | {flops}")
