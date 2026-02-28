import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.utils.tensorboard import SummaryWriter
import os
from datetime import datetime
from utils import get_diffusion_params, add_noise

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        # t 是形状为 [BatchSize] 的张量，代表时间步
        device = t.device
        half_dim = self.dim // 2
        
        # 计算公式中的分母部分：10000^(2i/d)
        # 我们在 log 空间计算以提高数值稳定性
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        
        # 计算 t * embeddings
        # t[:, None] 形状变为 [BatchSize, 1], embeddings 形状 [half_dim]
        # 相乘后变为 [BatchSize, half_dim]
        embeddings = t[:, None] * embeddings[None, :]
        
        # 拼接 sin 和 cos
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        
        return embeddings

class Block(nn.Module):
    def __init__(self, in_channel, out_channel, emb_dim=512, groups=32, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channel, out_channel, 3,1,1)
        self.gn = nn.GroupNorm(groups, out_channel, affine=False)
        self.embedding_layer = nn.Linear(emb_dim, out_channel * 2) # 生成 gamma 和 beta
        self.conv2 = nn.Conv2d(out_channel, out_channel, 3,1,1)
        self.act = nn.SiLU()
        self.shortcut = nn.Conv2d(in_channel, out_channel, 1) if in_channel != out_channel else nn.Identity()

    def forward(self, x, cond):
        x1 = self.conv1(x)
        # GN Block
        x1 = self.gn(x1)
        params = self.embedding_layer(cond) 
        gamma, beta = params.chunk(2, dim=1) # 劈成两半
        x1 = x1 * (1 + gamma.unsqueeze(-1).unsqueeze(-1)) + beta.unsqueeze(-1).unsqueeze(-1)
        x2 = self.conv2(self.act(x1))
        x_out = self.shortcut(x) + x2
        return x_out

class ConditionalDiffusion(nn.Module):
    def __init__(self, emb_dim=512):
        super().__init__()
        self.label_emb = nn.Embedding(10, emb_dim)
        self.time_mlp = nn.Sequential(
            SinusoidalEmbedding(dim=256), # 把标量 t 转为向量
            nn.Linear(256, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim)
        )
        self.block1 = Block(in_channel=1, out_channel=128, emb_dim=512, groups=32, num_classes=10)
        self.down1 = nn.Conv2d(128, 128, 4, 2, 1)
        #self.bn1 = nn.BatchNorm2d(128)
        self.block2 = Block(in_channel=128, out_channel=256, emb_dim=512, groups=32, num_classes=10)
        self.down2 = nn.Conv2d(256, 256, 4, 2, 1)
        #self.bn2 = nn.BatchNorm2d(256)
        self.block3 = Block(in_channel=256, out_channel=512, emb_dim=512, groups=32, num_classes=10)
        self.up1 = nn.ConvTranspose2d(512, 256, 4, 2, 1)
        #self.bn3 = nn.BatchNorm2d(512)
        self.block4 = Block(in_channel=512, out_channel=256, emb_dim=512, groups=32, num_classes=10)
        self.up2 = nn.ConvTranspose2d(256, 128, 4, 2, 1)
        #self.bn4 = nn.BatchNorm2d(256)
        self.block5 = Block(in_channel=256, out_channel=128, emb_dim=512, groups=32, num_classes=10)
        #self.bn5 = nn.BatchNorm2d(128)
        self.act = nn.SiLU()
        self.conv = nn.Conv2d(128, 1, 1, 1)

    def forward(self, x, label, t):
        cond = self.time_mlp(t) + self.label_emb(label)
        o1 = self.block1(x, cond)
        h1 = self.act(self.down1(o1))
        o2 = self.block2(h1, cond)
        h2 = self.act(self.down2(o2))
        o3 = self.block3(h2, cond)
        h3 = self.act(self.up1(o3))
        h3 = torch.cat([h3, o2], dim=1)
        o4 = self.block4(h3, cond)
        h4 = self.act(self.up2(o4))
        h4 = torch.cat([h4, o1], dim=1)
        o5 = self.block5(h4, cond)
        out = self.conv(o5)
        return out

def train(model, train_loader, val_loader, Epochs, optimizer, criterion, device, writer): 

    BETAS, ALPHAS, ALPHAS_BAR = get_diffusion_params(1000, 'cosine', device)
    best_loss = float('inf')
    
    for epoch in range(1,Epochs+1):
        model.train()
        num = 0
        total_train_loss  = 0
        for batch_idx, (X_train, label) in enumerate(train_loader):
            X_0, label = X_train.to(device), label.to(device)
            batch_size = X_0.shape[0]
            t = torch.randint(0,1000, (batch_size,), device=device)
            noise_true = torch.randn_like(X_0).to(device)
            alpha = ALPHAS_BAR[t].view(batch_size, 1, 1, 1)
            X_t = add_noise(X_0, alpha, noise_true)
            noise_pred = model(X_t, label, t)
            optimizer.zero_grad()
            loss = criterion(noise_pred, noise_true)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
            if batch_idx % 100 == 0:
                step = (epoch - 1) * len(train_loader) + batch_idx
                writer.add_scalar("Loss/train", loss.item(), step)

        model.eval()
        total_val_loss  = 0
        for batch_idx, (X_val, label) in enumerate(val_loader):
            with torch.no_grad():
                X_0, label = X_val.to(device), label.to(device)
                batch_size = X_0.shape[0]
                t = torch.randint(0,1000, (batch_size,), device=device)
                noise_true = torch.randn_like(X_0).to(device)
                alpha = ALPHAS_BAR[t].view(batch_size, 1, 1, 1)
                X_t = add_noise(X_0, alpha, noise_true)
                noise_pred = model(X_t, label, t)
                loss = criterion(noise_pred, noise_true)
                total_val_loss += loss.item()
        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = total_val_loss / len(val_loader)  
        print(f"Epoch: {epoch} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")
        
        if(avg_val_loss<best_loss):
            best_loss = avg_val_loss
            torch.save( model.state_dict(), "ConditionalDiffusion/best_model.pth")
            print("Model Modified")
        else:
            print("Model Remained")
        
        writer.add_scalar("Loss/val", avg_val_loss, epoch)
        noise_grid_true = (noise_true[:8] + 1) / 2
        noise_grid_pred = (noise_pred[:8] + 1) / 2
        
        writer.add_images("Visual/True_Noise", noise_grid_true, epoch)
        writer.add_images("Visual/Pred_Noise", noise_grid_pred, epoch)

        sample_and_save(model, epoch, device, writer)

    writer.close()

import torchvision

def sample_and_save(model, epoch, device, writer):
    model.eval()
    batch_size = 10  # 对应 0-9 十个数字
    # 准备 0, 1, 2, ..., 9 的标签
    labels = torch.arange(0, 10).to(device)
    BETAS, ALPHAS, ALPHAS_BAR = get_diffusion_params(1000, 'cosine', device)
    # 1. 从纯高斯噪声开始 [10, 1, 28, 28]
    x = torch.randn(batch_size, 1, 28, 28).to(device)
    
    # 2. 迭代去噪过程
    # 使用 tqdm 可以看到进度条，1000 步还是挺慢的
    for t_idx in reversed(range(1000)):
        t_tensor = torch.full((batch_size,), t_idx, device=device, dtype=torch.long)
        
        with torch.no_grad():
            # 模型预测噪声
            noise_pred = model(x, labels, t_tensor)
            
        # 提取系数 (假设已经在全局定义了 ALPHAS 等)
        alpha = ALPHAS[t_idx]
        alpha_bar = ALPHAS_BAR[t_idx]
        beta = BETAS[t_idx]
        
        # 注入随机噪声 (Langevin Dynamics)
        if t_idx > 0:
            z = torch.randn_like(x)
        else:
            z = 0
            
        # 执行你推导的公式 (注意：为了稳定，噪声项系数常用 sqrt(beta))
        # X_{t-1} = 1/sqrt(a) * (X_t - (1-a)/sqrt(1-ab)*noise_pred) + sigma * z
        sigma_t = torch.sqrt(beta)
        x = (1 / torch.sqrt(alpha)) * (
            x - (1 - alpha) / torch.sqrt(1 - alpha_bar) * noise_pred
        ) + sigma_t * z
    
    # 3. 后处理：将 [-1, 1] 映射到 [0, 1] 以便保存
    x = (x.clamp(-1, 1) + 1) / 2
    
    # 制作图片网格
    grid = torchvision.utils.make_grid(x, nrow=5)
    writer.add_image("Generation/0-9_Digits", grid, epoch)
    print(f"Epoch {epoch}: 生成图像已上传至 TensorBoard")




