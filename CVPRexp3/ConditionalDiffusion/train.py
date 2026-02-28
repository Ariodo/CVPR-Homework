import torch.nn as nn
import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import torchvision
import torchvision.datasets as datasets
from model import ConditionalDiffusion, train
from os.path import join
from utils import MnistDataloader
from array import array
import random
from torch.utils.data import Dataset, DataLoader, random_split, TensorDataset


input_path = r"C:\Users\wangy\Desktop\CVPRexp3\dataset"
training_images_filepath = join(input_path, 'train-images-idx3-ubyte')
training_labels_filepath = join(input_path, 'train-labels-idx1-ubyte')
test_images_filepath = join(input_path, 't10k-images-idx3-ubyte')
test_labels_filepath = join(input_path, 't10k-labels-idx1-ubyte')
mnist_dataloader = MnistDataloader(training_images_filepath,training_labels_filepath,test_images_filepath,test_labels_filepath)
(x_train, y_train), (x_test, y_test) = mnist_dataloader.load_data()
x_train_tensor = torch.from_numpy(x_train).float() / 255.0
x_train_tensor = (x_train_tensor - 0.5) / 0.5
y_train_tensor = torch.from_numpy(y_train).long()
# 3. 增加“通道”维度
x_train_tensor = x_train_tensor.unsqueeze(1) 
train_dataset = TensorDataset(x_train_tensor, y_train_tensor)

# -- split -- #
train_size = int(0.8 * len(train_dataset))
val_size = len(train_dataset) - train_size
torch.manual_seed(42) 
train_subset, val_subset = random_split(train_dataset, [train_size, val_size])
batch_size = 64
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)  
val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)          
# 测试：打印各数据集大小
print(f"原始训练集大小：{len(train_dataset)}")
print(f"划分后训练集大小：{len(train_subset)}")
print(f"划分后验证集大小：{len(val_subset)}")
#print(f"测试集大小：{len(Dataset(x_test, y_test))}")

# -- training process -- #
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ConditionalDiffusion().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
criterion = nn.MSELoss()
EPOCHS = 100
import os
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
log_dir = os.path.join("ConditionalDiffusion\logs", datetime.now().strftime("%Y%m%d-%H%M%S"))
writer = SummaryWriter(log_dir=log_dir)
train(model, train_loader, val_loader, EPOCHS, optimizer, criterion, device, writer)


    