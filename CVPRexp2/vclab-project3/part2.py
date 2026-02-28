# ---------------------------------------------------------------------------- #
# An implementation of https://arxiv.org/pdf/1512.03385.pdf                    #
# See section 4.2 for the model architecture on CIFAR-10                       #
# Some part of the code was referenced from below                              #
# https://github.com/pytorch/vision/blob/master/torchvision/models/resnet.py   #
# ---------------------------------------------------------------------------- #

import torch
import torch.nn as nn
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torch.utils.data import sampler

NUM_TRAIN = 49000

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Hyper-parameters
num_epochs = 80
batch_size = 100
learning_rate = 0.001

# Image Augmentation modules
'''
transform = transforms.Compose([
     transforms.Pad(4),
     transforms.RandomHorizontalFlip(),
     transforms.RandomCrop(32),
     transforms.ToTensor()])

import torchvision.transforms as transforms

# 这里的每一个元素就是一个“增强方法”
transform = transforms.Compose([
    # 1. 随机裁剪并缩回原大小
    transforms.RandomResizedCrop(32, scale=(0.8, 1.0)),
    # 2. 随机水平翻转
    transforms.RandomHorizontalFlip(p=0.5),
    # 3. 随机垂直翻转
    transforms.RandomVerticalFlip(p=0.05),
    # 4. 随机旋转
    transforms.RandomRotation(15),
    # 5. 亮度、对比度、饱和度、色调随机变化
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    # 6. 随机灰度化
    transforms.RandomGrayscale(p=0.1),
    # 7. 随机仿射变换（平移、缩放、错切）
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), shear=10),
    # 8. 随机透视变换
    transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
    # 10. 高斯模糊
    transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0)),
    transforms.ToTensor(),
     # 9. 随机擦除
    transforms.RandomErasing(p=0.5, scale=(0.02,0.33), ratio=(0.3,3.3)),
])
'''
transform = transforms.Compose([
    transforms.ToTensor()])

# CIFAR-10 dataset
train_dataset = torchvision.datasets.CIFAR10(root='./vclab/datasets',
                                             train=True,
                                             transform=transform,
                                             download=True)
val_dataset = torchvision.datasets.CIFAR10(root='./vclab/datasets',
                                           train = True,
                                           download = True,
                                           transform = transform)
test_dataset = torchvision.datasets.CIFAR10(root='./vclab/datasets',
                                            train=False,
                                            transform=transforms.ToTensor())

# Data loader
train_loader = DataLoader(dataset=train_dataset,
                          batch_size=batch_size,
                          sampler=sampler.SubsetRandomSampler(range(NUM_TRAIN)))
loader_val = DataLoader(val_dataset,
                        batch_size=64,
                        sampler=sampler.SubsetRandomSampler(range(NUM_TRAIN, 50000)))
test_loader = DataLoader(dataset=test_dataset,
                         batch_size=batch_size,
                         shuffle=False)

# Define your model
#model = models.swin_t().to(device)
#model = models.AlexNet().to(device)
def get_regnet_cifar():
    # 加载一个轻量级的 RegNet (Y系列自带注意力机制)
    model = models.regnet_y_400mf(weights=None)
    
    # --- 关键适配：修改 Stem 层 ---
    # 原始 RegNet 的 stem 是 32x32 瞬间下采样到 8x8 (stride 2 + stride 2)
    # 对于小图，我们要保留分辨率
    model.stem[0] = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)
    
    # --- 修改分类头 ---
    model.fc = nn.Linear(model.fc.in_features, 10)
    
    return model

model = get_regnet_cifar().to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)


# For updating learning rate
def update_lr(optimizer, lr):
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


# Train the model
total_step = len(train_loader)
curr_lr = learning_rate
for epoch in range(num_epochs):
    for i, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (i + 1) % 100 == 0:
            print("Epoch [{}/{}], Step [{}/{}] Loss: {:.4f}"
                  .format(epoch + 1, num_epochs, i + 1, total_step, loss.item()))

    # Decay learning rate
    if (epoch + 1) % 20 == 0:
        curr_lr /= 3
        update_lr(optimizer, curr_lr)

# Test the model
model.eval()
with torch.no_grad():
    correct = 0
    total = 0
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    print('Accuracy of the model on the test images: {} %'.format(100 * correct / total))

# Save the model checkpoint
torch.save(model.state_dict(), 'resnet.ckpt')