import matplotlib.pyplot as plt
import numpy as np

# ---------- 数据 ----------
Train_Loss_1 = [10.2255, 9.5281, 7.9924, 7.0569, 6.5697, 6.1793, 5.8847, 5.6881, 5.5511, 5.4184, 5.3194, 5.2275, 5.1434, 5.0773, 4.9862, 4.9334, 4.8709, 4.7964, 4.7510]
Val_MSE_1 = [1.306, 0.9451, 0.6691, 0.5891, 0.5027, 0.4491, 0.4495, 0.4237, 0.3863, 0.3852, 0.3631, 0.3588, 0.3521, 0.3415, 0.3601, 0.3376, 0.3310, 0.3200, 0.3159]

Train_Loss_2 = [8.2497, 7.0481, 6.4779, 6.0955, 5.8269, 5.6634, 5.5278, 5.4108, 5.3172, 5.2225, 5.1382, 5.0752, 5.0007, 4.9399, 4.8764, 4.8224, 4.7711, 4.7226, 4.6925]
Val_MSE_2 = [0.6185, 0.5159, 0.4433, 0.4137, 0.3905, 0.3695, 0.3585, 0.3566, 0.3381, 0.3331, 0.3395, 0.3232, 0.3123, 0.3114, 0.3047, 0.3018, 0.3018, 0.2940, 0.2992]

Train_Loss_3 = [3.6264, 2.4168, 2.0589, 1.8628, 2.1802, 2.0892, 2.0207, 1.9630, 1.9164, 1.8778, 1.8434, 1.8134, 1.7885, 1.7641, 1.7422, 1.7224, 1.7062, 1.6907, 1.6747]
Val_MSE_3 = [0.4477, 0.3722, 0.3248, 0.3024, 0.2907, 0.2702, 0.2684, 0.2647, 0.2584, 0.2475, 0.2482, 0.2444, 0.2458, 0.2396, 0.2334, 0.2368, 0.2348, 0.2321, 0.2291]

epochs = np.arange(len(Train_Loss_1))  # 0~18

# ---------- 绘图 ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# ----- 左图：Train Loss 对比 -----
ax1.plot(epochs, Train_Loss_1, 'o-', color='tab:red', label='Train Loss 1')
ax1.plot(epochs, Train_Loss_2, 'o-', color='tab:orange', label='Train Loss 2')
ax1.plot(epochs, Train_Loss_3, 'o-', color='tab:blue', label='Train Loss 3')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training Loss Comparison')
ax1.legend()
ax1.grid(True, alpha=0.3)

# ----- 右图：Val MSE 对比 -----
ax2.plot(epochs, Val_MSE_1, 'o-', color='tab:red', label='Val MSE 1')
ax2.plot(epochs, Val_MSE_2, 'o-', color='tab:orange', label='Val MSE 2')
ax2.plot(epochs, Val_MSE_3, 'o-', color='tab:blue', label='Val MSE 3')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('MSE')
ax2.set_title('Validation MSE Comparison')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('loss_mse_comparison.png', dpi=150)
plt.show()
