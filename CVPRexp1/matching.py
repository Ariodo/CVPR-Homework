
import numpy as np
import matplotlib.pyplot as plt
import math
from sklearn.neighbors import NearestNeighbors

def creatdots(N,s,theta,tx,ty,n_loss,m):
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

def RANSAC(time,F,F_t):
    max_in = 0
    T_win = np.zeros((3,3))
    N1 = len(F[0])
    one1 = np.ones((1,N1))
    F = np.concatenate([F,one1],axis=0)
    TF = F
    N2 = len(F_t[0])
    one2 = np.ones((1,N2))
    F_t = np.concatenate([F_t,one2],axis=0)
    
    for i in range(time):
        idx1 = np.random.choice(range(N1), size=3, replace=False)
        idx2 = np.random.choice(range(N2), size=3, replace=False)
        dots1 = F[:,idx1]
        dots2 = F_t[:,idx2]
        T = dots2@np.linalg.inv(dots1)
        FF_t = T@F
        n_in = 0
        for i in range(N1):
            dist = np.linalg.norm(F_t - FF_t[:, i:i+1], axis=0)
            if np.min(dist) < 0.06:
                n_in += 1
        if(n_in>max_in):
            max_in = n_in
            T_win = T
            TF = FF_t
    print("RANSAC算法"+str(time)+"次随机采样下，最佳变换有"+str(max_in)+"个内点,变换矩阵为:")
    print(T_win)
    return T_win, TF

def ICP(F_origin, F_target, max_iterations=15000, tolerance=1e-15000, dist_threshold=5000):
    N = F_origin.shape[1]
    src_h = np.vstack([F_origin, np.ones((1, N))]) 
    T_total = np.eye(3) 
    prev_error = float('inf')

    for i in range(max_iterations):
        # transform
        current_F = (T_total @ src_h)[:2, :] 

        # nearest pairs 
        neigh = NearestNeighbors(n_neighbors=1)
        neigh.fit(F_target.T) 
        distances, indices = neigh.kneighbors(current_F.T)
        distances, indices = distances.ravel(), indices.ravel()
        # outliers
        keep = distances < dist_threshold
        if np.sum(keep) < 3: break
        P = current_F[:, keep]           # 当前点
        Q = F_target[:, indices[keep]]   # 目标点
        
        # eliminate t
        mu_p = np.mean(P, axis=1, keepdims=True)
        mu_q = np.mean(Q, axis=1, keepdims=True)
        A = P - mu_p
        B = Q - mu_q
        # SVD4R
        H = A @ B.T
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[1, :] *= -1
            R = Vt.T @ U.T
        #s       
        s = np.sum(S) / np.sum(A**2) 
        t = mu_q - s * R @ mu_p      
        # t
        T_i = np.eye(3)
        T_i[:2, :2] = s * R
        T_i[:2, 2] = t.ravel()
        
        # T->T'
        T_total = T_i @ T_total

        curr_error = np.mean(distances[keep])
        if abs(prev_error - curr_error) < tolerance:
            break
        prev_error = curr_error

    F_final = (T_total @ src_h)[:2, :]
    #print("ICP算法最佳变换误差为:"+str(curr_error)+",变换矩阵为:")
    print(T_total)
    return T_total, F_final

if __name__ =='__main__':
    F,F_t = creatdots(N=15,s=1.5,theta = 30/180*math.pi,tx = 110,ty = 60,n_loss = 3,m=4)
    T_best_R, TF_R = RANSAC(15000,F,F_t)
    T_best_I, TF_I = ICP(F, F_t)

    plt.figure(figsize=(14, 6))

    # --- RANSAC 结果 ---
    plt.subplot(1, 2, 1)
    plt.scatter(F[0,:], F[1,:], c='black', alpha=0.2, label='Source (F)')
    plt.scatter(F_t[0,:], F_t[1,:], c='blue', alpha=0.4, label='Target (F_t)')
    plt.scatter(TF_R[0,:], TF_R[1,:], c='red', marker='x', s=50, label='RANSAC Predicted')
    plt.title(f"RANSAC Registration")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # --- ICP 结果 ---
    plt.subplot(1, 2, 2)
    plt.scatter(F[0,:], F[1,:], c='black', alpha=0.2, label='Source (F)')
    plt.scatter(F_t[0,:], F_t[1,:], c='blue', alpha=0.4, label='Target (F_t)')
    plt.scatter(TF_I[0,:], TF_I[1,:], c='red', marker='x', s=50, label='ICP Predicted')
    plt.title(f"ICP Registration")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout() # 自动调整间距
    plt.show()

    # 打印对比矩阵（可选，用于报告数据分析）
    print("--- RANSAC 变换矩阵 ---")
    print(T_best_R)
    print("\n--- ICP 变换矩阵 ---")
    #print(T_best_I)