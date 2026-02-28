import numpy as np
import matplotlib.pyplot as plt
import math

def creatdots(N=12,s=1.2,theta = 36/180*math.pi,tx = 16,ty = -13,n_loss = 1,m=1):
    # original dots
    F = np.random.randint(-100,100,size=(2,N))

    # affine transform
    Ts = np.array([[s,0,0],
                [0,s,0],
                [0,0,1]])
    si = math.sin(theta)
    cs = math.cos(theta)
    Tr = np.array([[cs,-si,0],
                [si,cs,0],
                [0,0,1]])
    Tt =  np.array([[1,0,tx],
                    [0,1,ty],
                    [0,0,1]])
    t = np.ones((1,N))
    F_t = np.concatenate([F,t],axis = 0)
    T = Ts@Tr@Tt
    F_affine = T@F_t

    # add noise and away dots
    noise = np.random.normal(0, 0.02, (2,N))
    F_withnoise = F_affine[:2,:] + noise
    loss_idx = np.random.choice(range(N), size=n_loss, replace=False)
    idx = [i for i in range(N) if i not in loss_idx]
    away = np.random.randint(-100, 100, size=(2,m))
    F_trans = np.concatenate([F_withnoise[:,idx], away], axis=1)
    
    return F, F_trans

if __name__ =='__main__':
    F,F_trans = creatdots(N=12,s=0.2,theta = 36/180*math.pi,tx = 16,ty = -13,n_loss = 1,m=0)
    plt.figure(figsize=(8, 4))
    plt.scatter(F[0,:],F[1,:],c='b',label='original dots')
    plt.scatter(F_trans[0,:],F_trans[1,:],c='r',marker='x', s=50, label='transformed dots')
    plt.legend()
    plt.show()
    