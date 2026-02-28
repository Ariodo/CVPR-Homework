from CVAEtrain import CVAE
import torch
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# -- data -- #
def to_one_hot(labels, num_classes=10):
    one_hot = F.one_hot(labels.to(torch.long), num_classes=num_classes).float()
    OH = one_hot.to(DEVICE)
    return OH
num = int(input("What number do you want?"))
num = torch.tensor(num).unsqueeze(0)
one_hot_num = to_one_hot(num)
one_hot_num = one_hot_num.repeat(9,1)

# -- model -- #
size = 28
batch_size = 9
latent_dim = 400
model = CVAE(size*size, latent_dim).to(DEVICE)
dct = torch.load("CVAE/best_model_weights.pth")
model.load_state_dict(dct)
model.eval()
z = torch.randn(batch_size, latent_dim).to(DEVICE)
with torch.no_grad(): 
    output = model.decode(z, one_hot_num)
generated_imgs = output.cpu().numpy()  
generated_imgs = generated_imgs * 255  
generated_imgs = generated_imgs.astype("uint8")  
generated_imgs = generated_imgs.reshape(batch_size, size, size)

# -- visualize -- #
import matplotlib.pyplot as plt
fig, axes = plt.subplots(3, 3, figsize=(3, 3), squeeze=False)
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