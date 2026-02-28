import torch.nn as nn
import torch
import torch.nn.functional as F
from utils import MnistDataloader
import matplotlib.pyplot as plt
import os
import random
from torch.utils.data import Dataset, DataLoader, random_split, TensorDataset
import torch.optim as optim
# z = torch.randn(batch_size, latent_dim).to(DEVICE)

class Generator(nn.Module):
    def __init__(self, output_dim=784, latent_dim=100, num_classes=10):
        super(Generator, self).__init__()
        self.fc1 = nn.Linear(latent_dim * 2, 128 * 7 * 7)
        self.label_emb = nn.Embedding(num_classes, latent_dim)
        #self.fc_label10 = nn.Linear(latent_dim, 1*10*10)
        self.fc_label13 = nn.Linear(latent_dim, 1*14*14)
        self.fc_label28 = nn.Linear(latent_dim, 1*28*28)
        self.trans_conv1 = nn.ConvTranspose2d(128,64,4,2,1)
        self.trans_conv2 = nn.ConvTranspose2d(64+1,32,4,2,1)
        self.conv3 = nn.Conv2d(32+1,1,1,1)
        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(32)
        self.bn3 = nn.BatchNorm2d(1)

    def forward(self, x, tag):
        tag = self.label_emb(tag)
        #tag_10 = self.fc_label10(tag).view(-1,10,10)
        x1 = torch.cat([x,tag], dim=-1)
        x = self.fc1(x1).view(-1,128,7,7)
        h1 = F.leaky_relu(self.bn1(self.trans_conv1(x)), 0.2)
        tag_13 = self.fc_label13(tag).view(-1,1,14,14)
        x2 = torch.cat([h1,tag_13], dim=1)
        h2 = F.leaky_relu(self.bn2(self.trans_conv2(x2)), 0.2)
        tag_28 = self.fc_label28(tag).view(-1,1,28,28)
        x3 = torch.cat([h2,tag_28], dim=1)
        out = F.tanh(self.conv3(x3))
        return out

class Discriminator(nn.Module):
    def __init__(self, input_dim=784, latent_dim=100, num_classes=10):
        super(Discriminator, self).__init__()
        self.label_emb = nn.Embedding(num_classes, latent_dim)
        self.fc_label10 = nn.Linear(latent_dim, 1*7*7)
        self.fc_label13 = nn.Linear(latent_dim, 1*14*14)
        self.fc_label28 = nn.Linear(latent_dim, 1*28*28)
        self.conv1 = nn.Conv2d(2,128,2,2)
        self.conv2 = nn.Conv2d(128+1,64,2,2)
        self.conv3 = nn.Conv2d(64+1,32,1,1)
        self.drop1 = nn.Dropout2d(0.5) 
        self.drop2 = nn.Dropout2d(0.5) 
        self.drop3 = nn.Dropout1d(0.5) 
        self.bn1 = nn.BatchNorm2d(128)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(32)
        self.fc = nn.Linear(7*7*32,1)

    def forward(self, x, tag):
        tag = self.label_emb(tag)
        tag_28 = self.fc_label28(tag).view(-1,1,28,28)
        x1 = torch.cat([x,tag_28], dim=1)
        h1 = self.drop1(F.leaky_relu(self.bn1(self.conv1(x1)), 0.2))
        tag_13 = self.fc_label13(tag).view(-1,1,14,14)
        x2 = torch.cat([h1,tag_13], dim=1)
        h2 = self.drop2(F.leaky_relu(self.bn2(self.conv2(x2)), 0.2))
        tag_10 = self.fc_label10(tag).view(-1,1,7,7)
        x3 = torch.cat([h2,tag_10], dim=1)
        h3 = self.drop3(torch.flatten(F.leaky_relu(self.bn3(self.conv3(x3)), 0.2),1))
        out = self.fc(h3)
        return out
import torchvision
def sample_and_save(gen, dis, epoch, device, writer):
    gen.eval()
    dis.eval()
    batch_size = 10  # 对应 0-9 十个数字
    # 准备 0, 1, 2, ..., 9 的标签
    fixed_tags_10 = torch.arange(0, 10).to(device)
    fixed_z_10 = torch.randn(10, 100).to(DEVICE)    
    with torch.no_grad():
        x = generator(fixed_z_10, fixed_tags_10)        
    x = (x.clamp(-1, 1) + 1) / 2
    
    # 制作图片网格
    grid = torchvision.utils.make_grid(x, nrow=5)
    writer.add_image("Generation/0-9_Digits", grid, epoch)
    print(f"Epoch {epoch}: 生成图像已上传至 TensorBoard")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.BCEWithLogitsLoss()
fixed_z_10 = torch.randn(10, 100).to(DEVICE)
fixed_tags_10 = torch.arange(0, 10).to(DEVICE)
def train(train_loader, val_loader, opt_gen, opt_dis, epoch, writer):
    for e in range(1,epoch+1):
        for batch_idx, (X_train,y_train) in enumerate(train_loader):
            generator.train()
            discriminator.train()
            # data
            batch_size = y_train.shape[0]
            real_pic = X_train.to(DEVICE).float()
            tag = y_train.to(DEVICE).int()
            z = torch.randn(batch_size, 100).to(DEVICE)
            fake_pic = generator(z,tag)

            # Dis_loss&modify
            d_real = discriminator(real_pic,tag)
            loss_real = criterion(d_real, torch.full((batch_size, 1), 0.9).to(DEVICE))
            random_offset = torch.randint(1, 10, (batch_size,), device=tag.device)
            fake_tag = (tag + random_offset) % 10
            d_fake1 = discriminator(real_pic,fake_tag).to(DEVICE)
            d_fake2 = discriminator(fake_pic.detach(),tag)
            loss_fake1 = criterion(d_fake1, torch.zeros(batch_size,1).to(DEVICE))
            loss_fake2 = criterion(d_fake2, torch.full((batch_size, 1), 0.1).to(DEVICE))
            loss_dis = (loss_real+loss_fake1+loss_fake2)/3
            #loss_dis = (loss_real+loss_fake2)/2 
            opt_dis.zero_grad()
            loss_dis.backward()
            opt_dis.step()

            # Gen_loss&modify
            time = 2
            for _ in range(time):
                z = torch.randn(batch_size, 100).to(DEVICE) 
                new_fake_pic = generator(z, tag)
                d_gen = discriminator(new_fake_pic, tag)
                loss_gen = criterion(d_gen, torch.ones(batch_size,1).to(DEVICE))
                opt_gen.zero_grad()
                loss_gen.backward()
                opt_gen.step()

            if(batch_idx%100==0):
                step = (epoch - 1) * len(train_loader) + batch_idx
                writer.add_scalar("Loss/discriminator", loss_dis.item(), step)
                writer.add_scalar("Loss/generator", loss_gen.item(), step)
        print(f"GenLoss:{loss_gen.item()} DisLoss:{loss_dis.item()}")

        if(e%1==0):
            generator.eval()
            discriminator.eval()
            sample_and_save(generator, discriminator, e, DEVICE, writer)
            #with torch.no_grad():
                # 原有的 val 逻辑...
                #sample_pics = generator(fixed_z_10, fixed_tags_10)     
            # 拼接并保存 (Agg 后端下不会有 Bitmap 报错)
            #fig, axes = plt.subplots(1, 10, figsize=(15, 2))
            #for idx in range(10):
                #img = sample_pics[idx].cpu().squeeze().numpy()
                #axes[idx].imshow(img, cmap='gray')
                #axes[idx].set_title(f"Label: {idx}")
                #axes[idx].axis('off')         
            #plt.draw()             # 渲染图像
            #plt.pause(1)           # 暂停 3 秒，期间图像窗口是活跃的          
            #plt.savefig(f"CGAN/output_imgs3/family_photo_epoch_{e}.png")
            #plt.close(fig) # 记得关闭以防内存溢出  
            torch.save(generator.state_dict(),f'CGAN/pth/best_generator_weights_epoch_{e}.pth')        
    return generator

if __name__ == '__main__':
    
    # -- data -- #
    from torchvision import transforms
    my_transforms = transforms.Compose([
    transforms.ToTensor(),                # 将 PIL 图像或 numpy 数组转为 [0, 1] 的 Tensor
    transforms.Normalize((0.5,), (0.5,))  # 核心：(x - mean) / std -> (x - 0.5) / 0.5
    ])
    input_path = "dataset"
    training_images_filepath = os.path.join(input_path, 'train-images-idx3-ubyte')
    training_labels_filepath = os.path.join(input_path, 'train-labels-idx1-ubyte')
    test_images_filepath = os.path.join(input_path, 't10k-images-idx3-ubyte')
    test_labels_filepath = os.path.join(input_path, 't10k-labels-idx1-ubyte')
    mnist_dataloader = MnistDataloader(training_images_filepath,training_labels_filepath,test_images_filepath,test_labels_filepath)
    (x_train, y_train), (x_test, y_test) = mnist_dataloader.load_data()
    x_train_tensor = torch.from_numpy(x_train).float() / 255.0
    x_train_tensor = (x_train_tensor - 0.5) / 0.5
    y_train_tensor = torch.from_numpy(y_train).long()
    # 3. 增加“通道”维度
    x_train_tensor = x_train_tensor.unsqueeze(1) 
    train_dataset = TensorDataset(x_train_tensor, y_train_tensor)
    
    # -- split -- #
    #train_size = int(0.8 * len(train_dataset))
    #val_size = len(train_dataset) - train_size
    #torch.manual_seed(42) 
    #train_subset, val_subset = random_split(train_dataset, [train_size, val_size])
    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)  
    #val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)       
    print(f"原始训练集大小：{len(train_dataset)}")

    # -- training process -- #
    epoch = 100
    import os
    from datetime import datetime
    from torch.utils.tensorboard import SummaryWriter
    log_dir = os.path.join("CGAN\logs", datetime.now().strftime("%Y%m%d-%H%M%S"))
    writer = SummaryWriter(log_dir=log_dir)
    generator = Generator().to(DEVICE)
    discriminator = Discriminator().to(DEVICE)
    optimizer1 = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    #optimizer2 = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))weight_decay=1e-5
    optimizer2 = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    Gen = train(train_loader,None,optimizer1,optimizer2,epoch, writer)
    #torch.save(Gen.state_dict(),'CGAN/best_generator_weights.pth')

