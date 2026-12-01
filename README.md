# 当代人工智能作业三CIFAR-10图像分类实验

学号：10245501427 姓名：陈禹航

基于PyTorch构建了一个包含3层卷积结构的卷积神经网络(CNN)模型，完成了CIFAR-10数据集的10分类任务。在基础的三层CNN模型之上，进行了多项创新与探索，包括通道注意力机制改进、模型可解释性分析（Grad-CAM）以及数据增强鲁棒性测试等。

 1. 环境与依赖

 适用平台: Windows/Linux/macOS
 
 Python版本: 3.10
 
 安装命令: 
 
  在终端中运行以下命令安装所需依赖库：
  
  pip install torch torchvision matplotlib scikit-learn seaborn tqdm numpy opencv-python-headless grad-cam
  
  2. 数据与目录

输入数据: CIFAR-10官方数据集（代码将自动下载并解压）。

数据放置位置: 运行后自动生成在当前目录的./data文件夹中。

目录结构:

cifar10_project/

├── data/                       #CIFAR-10数据集存放目录 (自动生成)（因为文件太大github不支持上传，所以这个文件夹没上传到github仓库中）

├── model.py                    #模型（3层CNN）网络结构定义

├── train.py                    #模型训练与评估脚本

├── train_with_attention.py     #带SE-Block注意力机制的训练对比脚本

├── gradcam.py                  #模型可解释性 (Grad-CAM热力图) 脚本

├── test_augmentation.py        #数据增强鲁棒性测试脚本

├── plot_comparison.py          #双模型收敛对比图绘制脚本

├── baseline_cnn.pth            #训练好的模型权重文件

├── training_curves.png         #模型训练曲线图

├── confusion_matrix.png        #模型混淆矩阵图

├── gradcam_result.png          #Grad-CAM可视化结果图

└── attention_comparison.png    #注意力机制与基础模型前5轮收敛对比图

3. 运行顺序

检查数据: 首次运行train.py时会自动检查并下载数据。

训练与基础评估:

python train.py
（输出：控制台打印训练过程、测试准确率、误分类top10错误对等，并保存权重和两个可视化图表）

数据增强对比实验（加分项）:

python test_augmentation.py
（输出：控制台打印原图与增强干扰图下的准确率对比）

模型可解释性分析（加分项）:

python gradcam.py
（输出：生成gradcam_result.png热力图）

注意力机制对比实验（加分项）:

python train_with_attention.py
（带SE-Block的模型进行5轮训练，输出测试准确率）

生成注意力机制与基础模型前5轮对比图（加分项）:

python plot_comparison.py

（根据真实数据生成attention_comparison.png，展示改进模型的优势）

4. 实验配置

数据划分: 从官方50000张训练集中随机划分出5000张作为验证集，剩余45000张作为训练集；官方10000张测试集仅用于最终评估。

随机种子: 固定seed=42，确保数据划分、初始化及训练结果完全可复现。

模型结构与关键参数:

网络架构: 3层卷积（通道数32->64->128），每层包含Conv2d+BatchNorm+ReLU+MaxPool，全连接层前使用Dropout(0.5)。

优化参数: 优化器Adam (lr=1e-3)，Batch Size=64，Epoch=30，损失函数CrossEntropyLoss。

探索提升方向时的改进模型 (Attention):

在第三层卷积后引入SE-Block通道注意力模块。

对比实验采用相同数据划分，仅训练5轮。

5. 结果与提交

评估指标:

测试集总准确率 (Test Accuracy): 78.38%

表现较好的类别：car (88.8%), ship (87.7%)。

表现较差的类别：cat (62.2%), dog (68.1%)。

架构改进对比结果:加入SE-Block的模型在仅训练5轮时，测试集准确率即达到75.68%。

鲁棒性干扰测试:原始测试集准确率: 78.38%->水平翻转:77.87%->随机裁剪: 58.47%。

图表位置:

训练曲线图：training_curves.png

混淆矩阵图：confusion_matrix.png

Grad-CAM热力图：gradcam_result.png

注意力机制与基础模型前5轮对比图：attention_comparison.png

最终预测文件及格式: 模型权重文件为baseline_cnn.pth（PyTorch字典格式）。

6. 复现与限制

核验方法与预期输出: 

运行代码后，终端能完整打印训练与测试指标，并在根目录生成所有预期的.png图表，主要在于运行train.py，预期在终端看到Epoch 1-30的输出，最终准确率应稳定在78%左右，并在根目录生成相关图表。

已知限制:

过拟合现象：从曲线图看出，第15轮后验证集准确率停滞，而训练集继续上升，模型出现明显过拟合。

空间不变性差：通过test_augmentation.py测试发现，对测试图进行随机裁剪后，准确率从78.38%断崖式下跌至58.47%，说明模型严重依赖绝对像素位置。

特征提取不聚焦：混淆矩阵显示猫狗互相误判极高（cat->dog139次），Grad-CAM显示模型注意力容易分散到背景上，导致特征提取失败。
