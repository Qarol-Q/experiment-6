## 实验六：基于 Inception-v3 的 Fashion-MNIST 迁移学习分类

实验环境： Windows / Python 3.x / PyTorch / Torchvision / NumPy / Matplotlib

### 一、实验目的

1.掌握 PyTorch 深度学习框架的基本使用方法，包括张量操作、模型构建、优化器设置与训练流程。

2.理解迁移学习（Transfer Learning）的基本思想，学会加载 torchvision 官方预训练模型，并替换分类器以适配新任务。

3.掌握 Fashion-MNIST 数据集的加载、预处理与数据子集抽样方法，理解 Inception-v3 对输入图像尺寸、通道数和归一化的要求。

4.掌握模型训练与测试循环的编写，正确计算损失与分类准确率，并绘制训练过程曲线。

5.分析预训练模型在小样本数据上的迁移学习性能，理解辅助分类器（Auxiliary Classifier）的作用。

### 二、实验内容与步骤

#### 2.1 导入依赖包与设备配置

导入 PyTorch 相关库，并根据当前环境自动选择 GPU 或 CPU 运行。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import Subset, DataLoader

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

#### 2.2 数据预处理与子集抽样

Fashion-MNIST 原始图像为 28×28 单通道灰度图，而 Inception-v3 要求输入为 299×299、3 通道图像。因此对训练集和测试集进行如下预处理：

1.Resize(299)：缩放到 299×299；

2.Grayscale(num_output_channels=3)：将灰度图复制为 3 通道；

3.ToTensor()：转换为 PyTorch 张量；

4.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])：使用 ImageNet 均值方差归一化，以匹配预训练权重的输入分布。

```python
transform = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

train_full = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
test_full  = datasets.FashionMNIST('data', train=False, download=True, transform=transform)
```

为验证小样本条件下的迁移学习能力，采用固定随机种子从完整数据集中抽取 1/100 的子集：

```python
n = 100
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full)//n, replace=False)
test_idx  = rng.choice(len(test_full),  len(test_full)//n,  replace=False)

train_loader = DataLoader(Subset(train_full, train_idx), batch_size=16, shuffle=True)
test_loader  = DataLoader(Subset(test_full,  test_idx),  batch_size=16, shuffle=False)
```

#### 2.3 加载预训练 Inception-v3 并修改分类器

加载 torchvision 官方预训练 Inception-v3，将主分类器 fc 和辅助分类器 AuxLogits.fc 的输出类别数由 1000 改为 10，以适配 Fashion-MNIST 的 10 类任务。

```python
model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT, aux_logits=True)
model.fc = nn.Linear(model.fc.in_features, 10)
model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, 10)
model = model.to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-4)
```

##### 2.4 模型训练

每个 epoch 将模型设为训练模式，遍历训练集，计算主分类器交叉熵损失，并加入辅助分类器损失（权重 0.4），反向传播更新参数。

```python
model.train()
for x, y in train_loader:
    x, y = x.to(device), y.to(device)
    optimizer.zero_grad()
    out = model(x)
    logits, aux = out.logits, out.aux_logits
    loss = F.cross_entropy(logits, y) + 0.4 * F.cross_entropy(aux, y)
    loss.backward()
    optimizer.step()
```

#### 2.5 模型测试与准确率计算

每个 epoch 结束后将模型设为评估模式，在测试集上计算平均损失与分类准确率：

```python
model.eval()
correct, total, total_loss = 0, 0, 0.0
with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        logits = out.logits if hasattr(out, "logits") else out
        total_loss += F.cross_entropy(logits, y).item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)

acc = correct / total
avg_loss = total_loss / total
```

#### 2.6 保存结果与绘制曲线

训练结束后，使用 Matplotlib 绘制测试损失曲线和测试准确率曲线，并保存为图片。

```python
import matplotlib.pyplot as plt

plt.plot(range(1, epochs+1), losses, marker='o')
plt.xlabel('Epoch'); plt.ylabel('Test Loss'); plt.grid(True)
plt.savefig('loss_curve.png', dpi=200)

plt.plot(range(1, epochs+1), accs, marker='o')
plt.xlabel('Epoch'); plt.ylabel('Test Accuracy'); plt.grid(True)
plt.savefig('acc_curve.png', dpi=200)
```

### 三、实验结果与分析

1. 训练过程分析
2. 
实验中每个 epoch 输出训练损失、训练准确率、测试损失和测试准确率。以 10 个 epoch 为例，可观察到以下现象：

第 1 个 epoch 结束后，测试准确率即可达到较高水平，说明 ImageNet 预训练权重提供了良好的通用特征提取能力；

随着 epoch 增加，训练损失持续下降，测试损失整体下降后趋于平稳；

训练准确率通常高于测试准确率，在小样本（600 张训练样本）条件下存在一定过拟合趋势。

将终端输出填入下表：

Epoch	Train Loss	Train Acc	Test Loss	Test Acc
1				
2				
3				
4				
5				
6				
7				
8				
9				
10				
测试损失曲线与测试准确率曲线如下图所示（请插入实际运行生成的 loss_curve.png 与 acc_curve.png）：

【此处插入 loss_curve.png】

【此处插入 acc_curve.png】

#### 2. 测试结果分析
迁移学习效果明显：仅使用 600 张训练样本，Inception-v3 在 10 个 epoch 内即可取得较好的测试准确率，说明预训练权重有效迁移了 ImageNet 的通用视觉特征；

数据预处理的重要性：将灰度图复制为 3 通道并使用 ImageNet 均值方差归一化，使输入分布与预训练权重匹配，否则模型性能会明显下降；

辅助分类器的作用：加入 0.4 × AuxLoss 后，浅层特征得到额外监督，有助于小样本条件下的稳定训练；

小样本的局限：训练样本仅 600 张，测试样本仅 100 张，测试准确率存在一定波动，增大数据比例（如 n=10 或 n=1）可进一步提升并稳定准确率；

与从零训练对比：若将 weights 设为 None，从随机初始化开始训练，在相同小样本条件下收敛速度与最终准确率都会显著低于迁移学习方案。

### 四、实验小结与心得
#### 1. 技术收获
深刻理解了迁移学习的完整流程：加载预训练模型 → 替换分类器 → 数据预处理匹配输入要求 → 微调训练 → 测试评估。掌握了 Inception-v3 训练模式与测试模式返回类型不同（InceptionOutputs 与 Tensor）的处理方法，以及辅助分类器损失的加入方式。

认识了数据预处理对预训练模型的重要性：输入尺寸、通道数和归一化方式必须与预训练权重保持一致，否则会破坏特征分布，导致性能下降。同时修正了参考代码中准确率分母使用 len(test_loader) 的错误，理解了按样本数累计计算准确率的正确做法。

#### 2. 实践体会
迁移学习的成败很大程度上取决于预训练模型与原任务的领域相似度。Fashion-MNIST 与 ImageNet 虽同属图像分类，但灰度服饰图像与自然彩色图像差异较大，因此仍需要一定量的微调。本次实验仅取 1/100 数据，属于极小样本场景，若在工程实践中使用，应适当扩大数据量，并引入数据增强、权重衰减、早停等策略以抑制过拟合。

此外，Inception-v3 参数量较大，在 CPU 上训练速度较慢，使用 GPU 可显著缩短训练时间。后续可尝试冻结卷积层仅训练分类器、或使用更轻量的 MobileNet、ResNet 等模型进行对比实验，以进一步分析不同骨干网络在迁移学习中的表现差异。

