import numpy as np
import matplotlib.pyplot as plt
TIME_SEG_T1 = 0.67
TIME_SEG_T2 = 0.33

# Define the functions for Signal-to-Noise Ratio (SNR) for three scales
def snr_scale1(t):
    return (t - TIME_SEG_T1) * (1 - TIME_SEG_T1) / (1-t)    # Adjusted scale

def snr_scale2(t):
    return (t - TIME_SEG_T2) / (1 - TIME_SEG_T2) / (1-t)  # Adjusted scale

def snr_scale3(t):
    return t / (1-t) # Adjusted scale

# Generate data
epsilon = 1e-5 # for stability
x1 = np.linspace(TIME_SEG_T2, 1 - epsilon, 500)  # t from 0 to 1
x2 = np.linspace(TIME_SEG_T1, 1 - epsilon, 500)  # t from 0 to 1
x3 = np.linspace(epsilon, 1 - epsilon, 500)  # t from 0 to 1
real_x1 = np.linspace(TIME_SEG_T1, 1 - epsilon, 500)  # t from 0 to 1
real_x2 = np.linspace(TIME_SEG_T2, TIME_SEG_T1, 500)  # t from 0 to 1
real_x3 = np.linspace(epsilon, TIME_SEG_T2, 500)  # t from 0 to 1

y1 = snr_scale1(x1)
y2 = snr_scale2(x2)
y3 = snr_scale3(x3)
real_y1 = snr_scale1(real_x1)
real_y2 = snr_scale2(real_x2)
real_y3 = snr_scale3(real_x3)


# Plot
plt.figure(figsize=(8, 5))
plt.plot(x1, y1, linestyle="--", color="blue", alpha=0.7)
plt.plot(x2, y2, linestyle="--", color="green", alpha=0.7)
plt.plot(x3, y3, linestyle="--", color="red", alpha=0.7)

plt.plot(real_x1, real_y1, label="SNR Scale 1", color="blue")
plt.plot(real_x2, real_y2, label="SNR Scale 2", color="green")
plt.plot(real_x3, real_y3, label="SNR Scale 3", color="red")
plt.title("SNR vs. t for Multiple Scales", fontsize=14)
plt.xlabel("t (time)", fontsize=12)
plt.ylabel("SNR", fontsize=12)
plt.xlim(0, 1)
plt.ylim(0, 45)
plt.grid(True, linestyle="--", alpha=0.7)
plt.legend(fontsize=12)
plt.show()

plt.savefig('./snr_vs_t.png', dpi=800)