import torch
import matplotlib.pyplot as plt
from utils import get_diffusion_params, add_noise
from model import ConditionalDiffusion

def test(model):
    num = input("What number do you want?")
    batch_size = 9
    labels = (torch.ones(batch_size)*int(num)).int()
    BETAS, ALPHAS, ALPHAS_BAR = get_diffusion_params(1000, 'cosine', 'cpu')
    x = torch.randn((batch_size,1,28,28))
    
    model.eval() 
    for t_idx in reversed(range(1000)):
        t_tensor = torch.full((batch_size,), t_idx, device='cpu', dtype=torch.long)
        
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
    generated_imgs = x.numpy()  

    # -- visualize -- #
    fig, axes = plt.subplots(3, 3, figsize=(3, 3), squeeze=False)
    idx = 0
    for i in range(3):
        for j in range(3):
            img = generated_imgs[idx][0] # 去除通道维度，变为[28,28]
            axes[i,j].imshow(img, cmap="gray")
            axes[i,j].axis("off")
            idx += 1
    plt.tight_layout()
    plt.savefig("cdiffusion"+num+".png")
    plt.show()



model = ConditionalDiffusion()
dct = torch.load(r"C:\Users\wangy\Desktop\CVPRexp3\ConditionalDiffusion\best_model.pth")
model.load_state_dict(dct)
test(model)