import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib.pyplot as plt
from accelerate import Accelerator

# Dummy model
model = nn.Linear(10, 1)
optimizer = optim.AdamW(model.parameters(), lr=2e-4)

# CosineAnnealingLR: T_max = total number of epochs
T_max = 500
scheduler = CosineAnnealingLR(optimizer, T_max=T_max, eta_min=1e-6)
# Initialize Accelerator
accelerator = Accelerator()
model, optimizer = accelerator.prepare(model, optimizer)

# Track LR per epoch
lrs = []

for epoch in range(T_max):
    optimizer.step()  # dummy step
    scheduler.step()
    current_lr = scheduler.get_lr()[0]
    lrs.append(current_lr)
    print(f"Epoch {epoch+1:03d}: lr = {current_lr:.6f}")

if accelerator.is_main_process:
    # Plot
    plt.plot(range(1, T_max+1), lrs)
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('Cosine Annealing LR Schedule')
    plt.grid(True)

    # Save the plot
    plt.savefig("cosine_lr_schedule.png", dpi=300, bbox_inches='tight')
    plt.close()  # optional: close the plot to avoid displaying in some environments