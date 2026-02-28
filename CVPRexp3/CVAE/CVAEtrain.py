import torch.nn as nn
import torch
import torch.nn.functional as F
import torch.optim as optim
from utils import MnistDataloader
from array import array
import numpy as np
import torchvision
import torchvision.datasets as datasets

# 自动下载MNIST并保存到指定路径
#mnist_path = "C:\\Users\\wangy\\Desktop\\CVPRexp3\\dataset"
#train_set = datasets.MNIST(root=mnist_path, train=True, download=True)
#test_set = datasets.MNIST(root=mnist_path, train=False, download=True)

class CVAE(nn.Module):
    def __init__(self, input_dim, latent_dim, label_dim=10):
        super(CVAE, self).__init__()
        # --- Encoder --- 
        self.fc1 = nn.Linear(input_dim + label_dim, 400)
        self.fc2 = nn.Linear(400, 400)
        self.fc_mu = nn.Linear(400, latent_dim)
        self.fc_logvar = nn.Linear(400, latent_dim)
        
        # --- Decoder --
        self.fc3 = nn.Linear(latent_dim + label_dim, 400)
        self.fc4 = nn.Linear(400, input_dim)

    def encode(self, x, c):
        inputs = torch.cat([x, c], dim=1) 
        h1 = F.relu(self.fc1(inputs))
        h2 = F.relu(self.fc2(h1))
        return self.fc_mu(h2), self.fc_logvar(h2)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, c):
        inputs = torch.cat([z, c], dim=1)
        h3 = F.relu(self.fc3(inputs))
        return torch.sigmoid(self.fc4(h3))

    def forward(self, x, c):
        mu, logvar = self.encode(x.view(-1, 784), c)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, c), mu, logvar

def loss_function(recon_x, x, mu, logvar):
    BCE = F.binary_cross_entropy(recon_x, x.view(-1, 784), reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD

def to_one_hot(labels, num_classes=10):
    one_hot = F.one_hot(labels.to(torch.long), num_classes=num_classes).float()
    OH = one_hot.to(DEVICE)
    return OH

def sample_and_save(model, epoch, device, writer):

    latent_dim = 400
    size = 28
    model.eval()
    batch_size = 10  # 对应 0-9 十个数字
    # 准备 0, 1, 2, ..., 9 的标签
    labels = torch.arange(0, 10).to(device)
    one_hot_num = to_one_hot(labels)
    z = torch.randn(batch_size, latent_dim).to(DEVICE)
    with torch.no_grad(): 
        x = model.decode(z, one_hot_num)
    x = (x.clamp(0, 1))
    x = x.reshape(batch_size,1, size, size)
    # 制作图片网格
    grid = torchvision.utils.make_grid(x, nrow=5)
    writer.add_image("Generation/0-9_Digits", grid, epoch)
    print(f"Epoch {epoch}: 生成图像已上传至 TensorBoard")

from os.path import join
import random
from torch.utils.data import Dataset, DataLoader, random_split, TensorDataset

if __name__ =="__main__":
    input_path = r"C:\Users\wangy\Desktop\CVPRexp3\dataset"
    training_images_filepath = join(input_path, 'train-images-idx3-ubyte')
    training_labels_filepath = join(input_path, 'train-labels-idx1-ubyte')
    test_images_filepath = join(input_path, 't10k-images-idx3-ubyte')
    test_labels_filepath = join(input_path, 't10k-labels-idx1-ubyte')
    mnist_dataloader = MnistDataloader(training_images_filepath,training_labels_filepath,test_images_filepath,test_labels_filepath)
    (x_train, y_train), (x_test, y_test) = mnist_dataloader.load_data()
    train_dataset = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    _,h,w = x_train.shape

    # -- split -- #
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    torch.manual_seed(42) 
    train_subset, val_subset = random_split(train_dataset, [train_size, val_size])
    batch_size = 64
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)  
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)    
    # 测试：打印各数据集大小
    print(f"原始训练集大小：{len(train_dataset)}")
    print(f"划分后训练集大小：{len(train_subset)}")
    print(f"划分后验证集大小：{len(val_subset)}")
    #print(f"测试集大小：{len(Dataset(x_test, y_test))}")
    import os
    from datetime import datetime
    from torch.utils.tensorboard import SummaryWriter
    log_dir = os.path.join("CVAE\logs", datetime.now().strftime("%Y%m%d-%H%M%S"))
    writer = SummaryWriter(log_dir=log_dir)

    # -- training process -- #
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CVAE(h*w, 400).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    EPOCHS = 100
    best_val_loss = torch.tensor(torch.inf)  # 基础写法
    best_model = None
    history = {"train_loss":[], "val_loss":[]}
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_train_loss  = 0
        for batch_idx, (data, labels) in enumerate(train_loader):
            data = (data.float()/255.0).to(DEVICE) 
            one_hot_labels = to_one_hot(labels)
            
            optimizer.zero_grad()
            recon_batch, mu, logvar = model(data, one_hot_labels)
            
            loss = loss_function(recon_batch, data, mu, logvar)
            total_train_loss += loss.item()
            loss.backward()
            optimizer.step()
            if(batch_idx%100==0):
                step = (epoch - 1) * len(train_loader) + batch_idx
                writer.add_scalar("Loss/train", loss.item(), step)
                #history["train_loss"].append(loss.item())
        
        sum_loss = 0
        model.eval()
        with torch.no_grad():
            for(X_val, y_val) in val_loader:
                X_val = (X_val.float()/255.0).to(DEVICE)
                y_val = y_val.to(DEVICE)
                one_hot_labels = to_one_hot(y_val)
                mu, logvar = model.encode( X_val.view(-1, 784), one_hot_labels)
                recon_batch = model.decode(mu, one_hot_labels)
                val_loss = F.binary_cross_entropy(recon_batch, X_val.view(-1, 784), reduction='sum')
                sum_loss += val_loss
        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = sum_loss / len(val_loader)  
        print(f"Epoch: {epoch} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")
        writer.add_scalar("Loss/val", avg_val_loss, epoch)
        #history["val_loss"].append(avg_val_loss)
        if(avg_val_loss < best_val_loss):
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(),'best_model_weights.pth')
            print(f"Model modified")
        else:
            print(f"Epoch: {epoch} | Model modified")
        
        sample_and_save(model, epoch, DEVICE, writer)

    '''
    import matplotlib.pyplot as plt

    plt.subplot(2, 1, 1)
    plt.plot(history['train_loss'])
    plt.title('training loss')
    plt.xlabel('Report iter')
    plt.ylabel('Loss')

    plt.subplot(2, 1, 2)
    plt.plot(history['val_loss'])
    plt.title('validation loss')
    plt.xlabel('Report iteration')
    plt.ylabel('Classification accuracy')

    plt.tight_layout()
    plt.show()
    '''

        