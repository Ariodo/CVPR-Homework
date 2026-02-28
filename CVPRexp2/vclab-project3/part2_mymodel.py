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
import torch.nn.functional as F

NUM_TRAIN = 49000

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Hyper-parameters
num_epochs = 80
batch_size = 100
learning_rate = 0.001

# Image Augmentation modules
#transform = transforms.Compose([
#    transforms.Pad(4),
#    transforms.RandomHorizontalFlip(),
#    transforms.RandomCrop(32),
#    transforms.ToTensor()])
#transform = transforms.Compose([
    #transforms.ToTensor()])
from imgaug import augmenters as iaa
import numpy as np

class ImgAugTransform:
    def __init__(self):
        self.aug = iaa.Sequential([
            iaa.Sometimes(0.5, iaa.GaussianBlur(sigma=(0, 0.5))), # 50% 概率模糊
            iaa.Fliplr(0.5), # 水平翻转
            iaa.Affine(rotate=(-20, 20)), # 旋转
            iaa.AddToHueAndSaturation(value=(-10, 10)), # 色调饱和度变化
            iaa.CropAndPad(percent=(-0.05, 0.1), pad_mode="constant", pad_cval=0) # 裁剪与填充
        ])
      
    def __call__(self, img):
        img = np.array(img) # PIL 转 NumPy
        img = self.aug.augment_image(img) # 进行增强
        return img

imgaug_loader = ImgAugTransform()

train_transform = transforms.Compose([
    imgaug_loader,           
    transforms.ToTensor(),   
])

# 测试集通常不需要增强，只需转为 Tensor 和 标准化
test_transform = transforms.Compose([
    transforms.ToTensor(),
])

# CIFAR-10 dataset
train_dataset = torchvision.datasets.CIFAR10(root='./vclab/datasets',
                                             train=True,
                                             transform=train_transform,
                                             download=True)
val_dataset = torchvision.datasets.CIFAR10(root='./vclab/datasets',
                                           train = True,
                                           download = True,
                                           transform = test_transform)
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

class InceptionResnetBlock(nn.Module):
    def __init__(self, in_channel,c1,c2,c3,c4):
        super().__init__()
        # 定义主路径的卷积层（为了简单，这里保持维度不变）
        self.conv_1 = nn.Conv2d(in_channel, c1, kernel_size=1)
        self.p_2 = nn.Conv2d(in_channel, c2[0], kernel_size=1)
        self.conv_2 = nn.Conv2d(c2[0], c2[1], kernel_size=3,padding=1)
        self.p_3 = nn.Conv2d(in_channel, c3[0], kernel_size=1)
        self.conv_3 = nn.Conv2d(c3[0], c3[1], kernel_size=5,padding=2)
        self.max_pool = nn.MaxPool2d(kernel_size=3,stride=1,padding=1) 
        self.p_4 = nn.Conv2d(in_channel, c4, kernel_size=1)
        self.reduction = nn.Conv2d(c1 + c2[1] + c3[1] + c4, in_channel, kernel_size=1)
        self.bn = nn.BatchNorm2d(in_channel)
        #self.bn = nn.BatchNorm2d(c1 + c2[1] + c3[1] + c4)
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, x):
        identity = x

        o1 = F.relu(self.conv_1(x)) 
        o2 = F.relu(self.conv_2(F.relu(self.p_2(x)))) 
        o3 = F.relu(self.conv_3(F.relu(self.p_3(x)))) 
        o4 = F.relu(self.p_4(self.max_pool(x))) 

        out = self.reduction(torch.cat((o1, o2, o3, o4), dim=1))
        #out = torch.cat((o1, o2, o3, o4), dim=1)EA
        out = self.bn(out)
        out = self.dropout(out)
        out += identity
        return out

# Define your model
#model = models.resnet18().to(device)
#model = models.wide_resnet50_2().to(device)
model = nn.Sequential(
    nn.Conv2d(in_channels=3,out_channels=64,kernel_size=3,stride = 1,padding=1), 
    nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.Dropout2d(p=0.2), 
    
    nn.Conv2d(in_channels=64,out_channels=64,kernel_size=3,stride = 1,padding=1),
    nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.Dropout2d(p=0.2), 

    nn.Conv2d(in_channels=64,out_channels=64,kernel_size=3,stride = 1,padding=1),
    nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.Dropout2d(p=0.2), 

    InceptionResnetBlock(64,12,(24,48),(12,24),24), 
    nn.Conv2d(in_channels=64,out_channels=64,kernel_size=3,stride = 1,padding=1), 
    nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.Dropout2d(p=0.3),

    nn.Conv2d(in_channels=64,out_channels=64,kernel_size=3,stride = 1,padding=1),
    nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.Dropout2d(p=0.2), 

    nn.Conv2d(in_channels=64,out_channels=64,kernel_size=3,stride = 1,padding=1),
    nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.Dropout2d(p=0.2), 

    InceptionResnetBlock(64,12,(24,48),(12,24),24),  
    nn.Dropout2d(p=0.3),

    nn.AdaptiveAvgPool2d((1,1)),  
    nn.Flatten(),
    nn.Dropout(p=0.5),
    nn.Linear(64, 10)
).to(device)
#optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
#scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)


# For updating learning rate
def update_lr(optimizer, lr):
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

def check_accuracy_part34(loader, model):
    #if loader.dataset.train:
        #print('Checking accuracy on validation set')
    #else:
        #print('Checking accuracy on test set')
    num_correct = 0
    num_samples = 0
    model.eval()  # set model to evaluation mode
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device=device)  # move to device, e.g. GPU
            y = y.to(device=device, dtype=torch.long)
            scores = model(x)
            _, preds = scores.max(1)
            num_correct += (preds == y).sum()
            num_samples += preds.size(0)
        acc = float(num_correct) / num_samples
        print('Got %d / %d correct (%.2f)\n' % (num_correct, num_samples, 100 * acc))
        return acc

# Train the model
total_step = len(train_loader)
curr_lr = learning_rate
best_val_acc = -1
best_model = None
history = {
        'loss_history': [],
        'train_acc_history': [],
        'val_acc_history': []
         }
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
            history['loss_history'].append(loss.item())
            _, preds = torch.max(outputs.data, 1)
            num_correct = (preds == labels).sum()
            num_samples = preds.size(0)
            train_acc = float(num_correct) / num_samples
            print("train_acc: "+str(train_acc))
            val_acc = check_accuracy_part34(loader_val, model)
            if val_acc>best_val_acc:
                best_val_acc = val_acc
                best_model = model
            history['train_acc_history'].append(train_acc)
            history['val_acc_history'].append(val_acc)
    # Decay learning rate
    if (epoch + 1) % 20 == 0:
        curr_lr /= 3
        update_lr(optimizer, curr_lr)
torch.save(best_model.state_dict(), 'best_model_weights.pth')

import matplotlib.pyplot as plt

plt.subplot(3, 1, 1)
plt.plot(history['loss_history'])
plt.title('training loss')
plt.xlabel('Iteration')
plt.ylabel('Loss')

plt.subplot(3, 1, 2)
plt.plot(history['train_acc_history'])
plt.title('Classification accuracy in training')
plt.xlabel('Report iteration')
plt.ylabel('Classification accuracy')

plt.subplot(3, 1, 3)
plt.plot(history['val_acc_history'])
plt.title('Classification accuracy in validation')
plt.xlabel('Report iteration')
plt.ylabel('Classification accuracy')

plt.tight_layout()
plt.show()

# Test the model
best_model.eval()
with torch.no_grad():
    correct = 0
    total = 0
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = best_model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    print('Accuracy of the model on the test images: {} %'.format(100 * correct / total))

# Save the model checkpoint
torch.save(model.state_dict(), 'resnet.ckpt')