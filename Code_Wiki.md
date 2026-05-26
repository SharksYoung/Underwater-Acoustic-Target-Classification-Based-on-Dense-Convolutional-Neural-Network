# Underwater Acoustic Target Classification - Code Wiki

## 1. 项目概述

### 1.1 项目简介
这是一个基于密集卷积神经网络（Dense CNN）的水下声学目标分类项目。该项目直接使用原始时域音频信号作为网络输入，通过特征重用优化分类精度，在低信噪比条件下仍能保持良好性能。

- **论文**：[Underwater Acoustic Target Classification Based on Dense Convolutional Neural Network](https://ieeexplore.ieee.org/document/9229102)
- **引用格式**：V. -S. Doan, T. Huynh-The and D. -S. Kim, "Underwater Acoustic Target Classification Based on Dense Convolutional Neural Network," in IEEE Geoscience and Remote Sensing Letters, doi: 10.1109/LGRS.2020.3029584.

### 1.2 主要特性
- 直接使用原始时域音频信号作为输入，无需时频转换
- 密集连接的CNN架构，充分利用所有前层特征图
- 在0 dB SNR条件下达到98.85%的分类准确率
- 计算效率高，适合实际应用部署

## 2. 项目结构

```
/workspace/
├── README.md               # 项目说明文档
├── SoundNetTraining.m      # 主训练脚本
├── readFcnMatFile.m        # 数据读取辅助函数
└── UATC-DenseNet.mat       # 预训练模型和网络架构
```

## 3. 核心模块说明

### 3.1 主训练脚本 - SoundNetTraining.m

**文件路径**：[SoundNetTraining.m](file:///workspace/SoundNetTraining.m)

**功能**：
- 加载预训练网络架构
- 设置数据存储和划分
- 配置训练参数
- 执行模型训练
- 评估模型性能并生成混淆矩阵

**关键函数与流程**：

| 行号 | 代码段 | 功能说明 |
|------|--------|----------|
| 1 | `load UATC-DenseNet.mat` | 加载预训练网络架构和权重 |
| 2-3 | 定义目标类别 | 包括噪声和11种目标类型（T01-T11） |
| 6-7 | `imageDatastore` | 创建数据存储，从目录读取.mat文件 |
| 9 | `splitEachLabel` | 按7:3比例划分训练集和测试集 |
| 12,15 | `ReadFcn = @readFcnMatFile` | 设置自定义数据读取函数 |
| 21-36 | `trainingOptions` | 配置SGDM优化器的训练参数 |
| 43 | `trainNetwork` | 执行网络训练 |
| 47-48 | `save` | 保存训练好的模型 |
| 55 | `classify` | 对测试集进行预测 |
| 58 | 计算准确率 | 统计预测正确的比例 |
| 61-74 | `confusionmat` 和 `confusionchart` | 生成并可视化混淆矩阵 |

**训练参数配置**：

| 参数 | 值 | 说明 |
|------|-----|------|
| 优化器 | sgdm | 随机梯度下降带动量 |
| 批次大小 | 64 | 每批次样本数 |
| 最大迭代次数 | 40 | 训练周期数 |
| 初始学习率 | 0.001 | 起始学习速率 |
| 学习率下降 | 每5个周期下降10倍 | 使用piecewise策略 |
| L2正则化 | 0.0001 | 权重衰减系数 |
| 执行环境 | gpu | 优先使用GPU加速 |

### 3.2 数据读取函数 - readFcnMatFile.m

**文件路径**：[readFcnMatFile.m](file:///workspace/readFcnMatFile.m)

**功能**：
- 自定义数据读取函数，用于imageDatastore
- 从.mat文件中加载声学信号数据

**函数定义**：
```matlab
function I = readFcnMatFile(filename)
    I = load(filename);
    I = I.s;
end
```

**说明**：该函数读取.mat文件并提取其中的变量`s`，假设`s`包含原始时域音频信号。

### 3.3 模型文件 - UATC-DenseNet.mat

**文件路径**：[UATC-DenseNet.mat](file:///workspace/UATC-DenseNet.mat)

**包含内容**：
- `lgraph_1`：网络层图对象，定义了DenseNet架构
- 预训练权重（可选）

## 4. 目标类别

项目支持12个类别（1个噪声类 + 11个目标类）：

| 类别名称 | 说明 |
|----------|------|
| Noise | 环境噪声 |
| T01 | 目标类型1 |
| T02 | 目标类型2 |
| T03 | 目标类型3 |
| T04 | 目标类型4 |
| T05 | 目标类型5 |
| T06 | 目标类型6 |
| T07 | 目标类型7 |
| T08 | 目标类型8 |
| T09 | 目标类型9 |
| T10 | 目标类型10 |
| T11 | 目标类型11 |

## 5. 数据准备

### 5.1 数据集获取
数据集下载链接：https://mega.nz/folder/q1tgjJCA#GO8yhqz0s5Jm1pf18Vz9qA

### 5.2 数据格式
- 数据存储格式：MATLAB .mat文件
- 数据结构：每个.mat文件包含变量`s`，存储原始时域音频信号
- 目录结构：按类别分子文件夹存储

```
Dataset/
├── Noise/
│   ├── sample1.mat
│   ├── sample2.mat
│   └── ...
├── T01/
│   ├── sample1.mat
│   └── ...
├── T02/
│   └── ...
└── ...
```

## 6. 运行方式

### 6.1 环境要求
- MATLAB（建议R2019b或更高版本）
- Deep Learning Toolbox
- Parallel Computing Toolbox（可选，用于GPU加速）
- 支持CUDA的NVIDIA GPU（可选，加速训练）

### 6.2 执行步骤

1. **准备数据集**
   - 下载数据集并解压到`/workspace/Dataset/`目录
   - 确保目录结构符合要求

2. **运行训练脚本**
   ```matlab
   cd /workspace
   SoundNetTraining
   ```

3. **训练控制**
   - 设置`trainNow = true`开始训练
   - 设置`trainNow = false`跳过训练，直接加载已有模型

4. **查看结果**
   - 训练过程显示`training-progress`图
   - 训练完成后显示混淆矩阵
   - 准确率输出到命令行
   - 训练好的模型保存为`SoundTrainedNet_new<timestamp>.mat`

## 7. 网络架构

项目采用DenseNet（密集连接网络）架构，核心特点：
- 每层都接收所有前面层的输出作为输入
- 特征图在通道维度上拼接
- 大幅减少参数数量，提高特征利用率
- 缓解梯度消失问题

## 8. 性能指标

| 指标 | 数值 |
|------|------|
| 0 dB SNR准确率 | 98.85% |
| 训练集比例 | 70% |
| 测试集比例 | 30% |
| 分类类别数 | 12 |

## 9. 依赖关系

```
SoundNetTraining.m
├── readFcnMatFile.m (数据读取)
└── UATC-DenseNet.mat (网络架构)
```

## 10. 常见问题

### 10.1 GPU不可用
将`ExecutionEnvironment`从`'gpu'`改为`'cpu'`：
```matlab
'ExecutionEnvironment','cpu'
```

### 10.2 内存不足
减小`MiniBatchSize`：
```matlab
batchSize = 32;  % 或更小
```

### 10.3 数据集路径错误
确保`Dataset`目录与`SoundNetTraining.m`在同一级目录，或修改`imageDatastore`的路径参数。

## 11. 参考文献

- Doan, V. S., Huynh-The, T., & Kim, D. S. (2020). Underwater Acoustic Target Classification Based on Dense Convolutional Neural Network. IEEE Geoscience and Remote Sensing Letters.
