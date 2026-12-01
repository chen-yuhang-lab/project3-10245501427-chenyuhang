import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
from model import BaselineCNN

device = torch.device('cpu')
net = BaselineCNN().to(device)
net.load_state_dict(torch.load('baseline_cnn.pth', map_location=device))
net.eval()
transform_clean = transforms.Compose([
    transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
transform_flip = transforms.Compose([
    transforms.RandomHorizontalFlip(p=1.0), # 强制全部翻转
    transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
transform_crop = transforms.Compose([
    transforms.RandomCrop(32, padding=4), # 随机裁剪
    transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

def evaluate(transform, name):
    testset = datasets.CIFAR10(root='./data', train=False, download=False, transform=transform)
    testloader = DataLoader(testset, batch_size=64, shuffle=False, num_workers=0)
    
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = net(inputs)
            _, preds = outputs.max(1)
            total += labels.size(0)
            correct += preds.eq(labels).sum().item()
    acc = correct / total
    print(f"【{name}】 测试集准确率: {acc:.4f}")

print("开始对比数据增强对现有模型的影响...")
evaluate(transform_clean, "原始测试集 (无增强)")
evaluate(transform_flip, "水平翻转后的测试集")
evaluate(transform_crop, "随机裁剪后的测试集")