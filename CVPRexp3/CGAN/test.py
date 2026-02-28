from model import Generator
import torch
import matplotlib.pyplot as plt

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
    fig, axes = plt.subplots(3, 3, figsize=(3, 3), squeeze=False)
    idx = 0
    for i in range(3):
        for j in range(3):
            img = generated_imgs[idx] # 去除通道维度，变为[28,28]
            axes[i,j].imshow(img, cmap="gray")
            axes[i,j].axis("off")
            idx += 1
    plt.tight_layout()
    plt.savefig("cgan_generated_imgs"+num+".png")
    plt.show()



model = Generator()
dct = torch.load(r"CGAN\pth\best_generator_weights_epoch_38.pth")
model.load_state_dict(dct)
test(model)