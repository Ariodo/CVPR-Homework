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
        self.label_emb = nn.Embedding(num_classes, latent_dim)
        self.fc1 = nn.Linear(2*latent_dim,4*latent_dim)
        self.fc2 = nn.Linear(4*latent_dim,4*latent_dim)
        self.fc3 = nn.Linear(4*latent_dim,4*latent_dim)
        self.fc4 = nn.Linear(4*latent_dim,output_dim)

    def forward(self, x, tag):
        x1 = x
        x2 = self.label_emb(tag)
        x = torch.cat([x1,x2], dim=-1)
        h1 = F.leaky_relu(self.fc1(x), 0.2)
        h2 = F.leaky_relu(self.fc2(h1), 0.2)
        h3 = F.leaky_relu(self.fc3(h2), 0.2)
        out = F.tanh(self.fc4(h3))
        return out

class Discriminator(nn.Module):
    def __init__(self, input_dim=784, latent_dim=100, num_classes=10):
        super(Discriminator, self).__init__()
        self.label_emb = nn.Embedding(num_classes, latent_dim)
        self.fc1 = nn.Linear(input_dim,4*latent_dim)
        self.fc2 = nn.Linear(4*latent_dim,latent_dim)
        self.fc3 = nn.Linear(latent_dim*2,latent_dim)
        self.fc4 = nn.Linear(latent_dim,1)
        self.drop = nn.Dropout(0.4)

    def forward(self, x, tag):
        h1 = F.leaky_relu(self.fc1(x),0.2)
        h2 = F.leaky_relu((self.fc2(h1)),0.2)
        x2 = self.label_emb(tag)
        x = torch.cat([h2,x2], dim=-1)
        h3 = F.leaky_relu(self.fc3(x), 0.2)
        out = self.fc4(h3)
        return out

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.BCEWithLogitsLoss()
def train(train_loader,opt_gen,opt_dis,epoch):
    for e in range(1,epoch+1):
        for batch_idx, (X_train,y_train) in enumerate(train_loader):
            generator.train()
            discriminator.train()
            # data
            batch_size = y_train.shape[0]
            real_pic = X_train.view(-1,784).to(DEVICE).float()
            tag = y_train.to(DEVICE).int()
            z = torch.randn(batch_size, 100).to(DEVICE)
            fake_pic = generator(z,tag)

            # Dis_loss&modify
            d_real = discriminator(real_pic,tag)
            loss_real = criterion(d_real, torch.full((batch_size, 1), 0.9).to(DEVICE))
            random_offset = torch.randint(1, 10, (batch_size,), device=tag.device)
            fake_tag = (tag + random_offset) % 10
            #d_fake1 = discriminator(real_pic,fake_tag).to(DEVICE)
            d_fake2 = discriminator(fake_pic.detach(),tag)
            #loss_fake1 = criterion(d_fake1, torch.zeros(batch_size,1).to(DEVICE))
            loss_fake2 = criterion(d_fake2, torch.full((batch_size, 1), 0.1).to(DEVICE))
            #loss_dis = (loss_real+loss_fake1+loss_fake2)/3
            loss_dis = (loss_real+loss_fake2)/2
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

            if(batch_idx%50==0):
                # show, cmap='gray'
                print(f"Epoch: {e} Gen_loss: {loss_gen} Dis_loss: {loss_dis}")
                with torch.no_grad():
                    picture = fake_pic.view(-1,28,28)
                    pic = ((picture[30].detach().cpu().numpy())+1)/2
                    '''
                    plt.figure(figsize=(4, 4))
                    plt.title(f"Label: {tag[30].item()}")
                    plt.imshow(pic, cmap='gray')
                    plt.axis('off')
                    plt.draw()             # 渲染图像
                    plt.pause(0.1)           # 暂停 3 秒，期间图像窗口是活跃的
                    plt.close()            # 3 秒后自动关闭当前窗口
                    '''
                    # 2. 创建一个画布
                    fig = plt.figure(figsize=(4, 4))
                    plt.imshow(pic, cmap='gray')
                    plt.title(f"Label: {tag[0].item()}") # 添加标题
                    plt.axis('off')                      # 关闭坐标轴
                    
                    # 3. 创建保存路径
                    if not os.path.exists('output_imgs'):
                        os.makedirs('output_imgs')
                        
                    # 4. 使用 savefig 保存整个画布
                    # bbox_inches='tight' 可以去除四周多余的白边
                    plt.savefig(f'output_imgs/epoch_{e}_batch_{batch_idx}.png', bbox_inches='tight')
                    
                    # 5. 极其重要：保存后必须关闭 fig，否则会内存泄漏（Fail to allocate bitmap）
                    plt.close(fig)

    return generator

def test(generator):
    num = input("What number do you want?")
    batch_size = 9
    tag = (torch.ones(batch_size)*int(num)).int()
    size = 28
    z = torch.randn(batch_size, 100)
    generator.eval()
    with torch.no_grad():
        output = generator(z,tag)
    generated_imgs = output.numpy()  
    generated_imgs = (generated_imgs+1) /2   
    generated_imgs = generated_imgs.reshape(batch_size, size, size)

    # -- visualize -- #
    fig, axes = plt.subplots(3, 3, figsize=(9, 9), squeeze=False)
    idx = 0
    for i in range(3):
        for j in range(3):
            img = generated_imgs[idx] # 去除通道维度，变为[28,28]
            axes[i,j].imshow(img, cmap="gray")
            axes[i,j].axis("off")
            idx += 1
    plt.tight_layout()
    #plt.savefig("cvae_generated_imgs.png")
    plt.show()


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
    # 3. 增加“通道”维度：MNIST 需要是 (N, C, H, W)，即 (N, 1, 28, 28)
    x_train_tensor = x_train_tensor.unsqueeze(1) 
    # 4. 直接使用现成的 TensorDataset 类
    train_dataset = TensorDataset(x_train_tensor, y_train_tensor)

    _,h,w = x_train.shape
    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)     
    print(f"原始训练集大小：{len(train_dataset)}")

    # -- training process -- #
    epoch = 100
    generator = Generator().to(DEVICE)
    discriminator = Discriminator().to(DEVICE)
    optimizer1 = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizer2 = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    Gen = train(train_loader,optimizer1,optimizer2,epoch)
    torch.save(Gen.state_dict(),'best_generator2_weights.pth')
    
    # -- test -- #
    model = Generator()
    dct = torch.load("best_generator_weights.pth")
    model.load_state_dict(dct)
    test(model)


    
        




