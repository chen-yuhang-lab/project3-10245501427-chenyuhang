import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import matplotlib.pyplot as plt
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from model import BaselineCNN
device = torch.device('cpu')
net = BaselineCNN().to(device)
net.load_state_dict(torch.load('baseline_cnn.pth', map_location=device))
net.eval()
target_layers = [net.conv3]
cam = GradCAM(model=net, target_layers=target_layers)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
testset = datasets.CIFAR10(root='./data', train=False, download=False, transform=transform)
classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
indices = [10, 100, 200] 

fig, axes = plt.subplots(2, 3, figsize=(12, 8))
for i, idx in enumerate(indices):
    img_tensor, label = testset[idx]
    input_tensor = img_tensor.unsqueeze(0)
    output = net(input_tensor)
    pred = output.argmax(dim=1).item()
    grayscale_cam = cam(input_tensor=input_tensor, targets=None)
    grayscale_cam = grayscale_cam[0, :]
    img_np = img_tensor.numpy().transpose(1, 2, 0) * 0.5 + 0.5
    img_np = np.clip(img_np, 0, 1)
    
    visualization = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)
    axes[0, i].imshow(img_np)
    axes[0, i].set_title(f"True: {classes[label]}\nPred: {classes[pred]}")
    axes[0, i].axis('off')
    
    axes[1, i].imshow(visualization)
    axes[1, i].set_title("Grad-CAM")
    axes[1, i].axis('off')

plt.tight_layout()
plt.savefig('gradcam_result.png', dpi=200)
print("已生成 Grad-CAM 图，保存在 gradcam_result.png")