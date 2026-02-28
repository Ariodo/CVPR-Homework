import numpy as np
import struct
from array import array
import torch
import math

def get_cosine_schedule_with_warmup(timesteps, s=0.008):
    """
    余弦调度函数
    s: 偏移量，防止 t=0 附近的 beta 太小
    """
    steps = timesteps + 1
    # 计算公式中的 t/T
    x = torch.linspace(0, timesteps, steps)
    
    # 计算 alpha_bar: f(t) = cos(((t/T + s) / (1 + s)) * (pi / 2))^2
    alphas_bar = torch.cos(((x / timesteps + s) / (1 + s)) * (math.pi / 2)) ** 2
    
    # 归一化，确保 f(0) = 1
    alphas_bar = alphas_bar / alphas_bar[0]
    
    # 从 alphas_bar 反推 betas
    # beta_t = 1 - (alpha_bar_t / alpha_bar_{t-1})
    betas = 1 - (alphas_bar[1:] / alphas_bar[:-1])
    
    # 剪裁 betas，防止数值溢出（通常限制在 0.999 以内）
    return torch.clip(betas, 0.0001, 0.999)

def add_noise(X_0, alpha, noise):
    X = X_0*torch.sqrt(alpha)+torch.sqrt(1-alpha)*noise
    return X

def get_diffusion_params(timesteps=1000, schedule_type='cosine', device='cuda'):
    if schedule_type == 'linear':
        betas = torch.linspace(0.0001, 0.02, timesteps)
    elif schedule_type == 'cosine':
        betas = get_cosine_schedule_with_warmup(timesteps)
    else:
        raise ValueError("Unknown schedule type")

    betas = betas.to(device)
    alphas = 1.0 - betas
    alphas_bar = torch.cumprod(alphas, dim=0)
    
    return betas, alphas, alphas_bar

class MnistDataloader():
    def __init__(self, train_img_path, train_label_path, test_img_path, test_label_path):
        self.train_img_path = train_img_path
        self.train_label_path = train_label_path
        self.test_img_path = test_img_path
        self.test_label_path =  test_label_path
    
    def read_image_label(self, img_filepath, label_filepath):
        # 读取标签
        with open(label_filepath, 'rb') as f:
            magic, size = struct.unpack(">II", f.read(8))
            labels = np.frombuffer(f.read(), dtype=np.uint8)

        # 读取图像
        with open(img_filepath, 'rb') as f:
            magic, size, rows, cols = struct.unpack(">IIII", f.read(16))
            # 直接将剩下的数据读入 numpy array
            img_data = np.frombuffer(f.read(), dtype=np.uint8)
            # 重新整理形状：(图片数量, 高, 宽)
            images = img_data.reshape(size, rows, cols)

        return images, labels

    def load_data(self):
        x_train, y_train = self.read_image_label(self.train_img_path,self.train_label_path)
        x_test, y_test = self.read_image_label(self.test_img_path,self.test_label_path)
        return (x_train, y_train), (x_test, y_test)




