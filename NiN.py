import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import datasets, transforms
import random
import matplotlib.pyplot as plt
import os
import struct

current_dir = os.path.dirname(os.path.abspath(__file__))

device = torch.device('cuda')

seed = 42
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
random.seed(seed)

transform = transforms.Compose([
    transforms.RandomAffine(degrees=5, translate=(0.15, 0.15)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

data_dir = os.path.join(current_dir, 'data')
train_set = datasets.MNIST(root=data_dir, train=True,  download=True, transform=transform)
test_set  = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)

train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
test_loader  = DataLoader(test_set,  batch_size=128, shuffle=False)


def NiN_block(in_channels, out_channels, kernel_size, strides, padding):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, strides, padding),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=1),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=1),
        nn.ReLU()
    )
    

class NiN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            NiN_block(1, 16, kernel_size=3, strides=1, padding=0),
            nn.MaxPool2d(3, stride=2),
            NiN_block(16, 32, kernel_size=3, strides=1, padding=1),
            nn.MaxPool2d(3, stride=2),
            NiN_block(32, 64, kernel_size=3, strides=1, padding=1),
            nn.Dropout(0.5),
            NiN_block(64, 10, kernel_size=3, strides=1, padding=1),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
    
    def forward(self, x):
        return self.net(x)


model = NiN().to(device)

loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=5e-4)

num_epoches = 15
def train_loop(model, dataloader, loss_function, optimizer):
    model.train()
    num_batches = len(dataloader)
    size = len(dataloader.dataset)
    train_loss = 0
    train_acc = 0
    for batch, (x, y) in enumerate(dataloader):
        optimizer.zero_grad()
        
        x = x.to(device) 
        y = y.to(device)
        logits = model(x)
        loss = loss_function(logits, y)
        
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        train_acc += (logits.argmax(1) == y).float().sum().item()
     
    return train_loss / num_batches, train_acc / size

def test_loop(model, dataloader, loss_function):
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, test_acc = 0, 0
    
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            test_loss += loss_function(logits, y).item()
            test_acc += (logits.argmax(1) == y).float().sum().item()
    
    test_loss /= num_batches
    test_acc /= size
    print(f"Epoch [{epoch + 1}/{num_epoches}]  test_loss: {test_loss:>8f}  test_acc: {(100*test_acc):>0.1f}%")
    return  test_loss, test_acc
    
train_losses, train_accs, test_losses, test_accs = [], [], [], []
for epoch in range(num_epoches):
    train_loss,train_acc = train_loop(model, train_loader, loss_function, optimizer)
    test_loss, test_acc = test_loop(model, test_loader, loss_function)
    train_losses.append(train_loss)
    train_accs.append(train_acc)
    test_losses.append(test_loss)
    test_accs.append(test_acc)
    
    
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(train_losses, label='train_loss', color='red')
ax1.plot(test_losses, label='test_loss', color='blue')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Loss')
ax1.legend()

ax2.plot(train_accs, label='train_acc', color='red')
ax2.plot(test_accs, label='test_acc', color='royalblue')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy')
ax2.set_title('Accuracy')
ax2.legend()

plt.tight_layout()
plt.show()


model_path = os.path.join(current_dir, 'NiN_model.pth')
torch.save(model.state_dict(), model_path)
print(f"Model saved to {model_path}")


param_file = os.path.join(current_dir, 'NiN_weights.bin')
with open(param_file, 'wb') as f:
    state_dict = model.state_dict()
    for name, param in state_dict.items():
        data = param.detach().cpu().numpy().flatten()
        for v in data:
            f.write(struct.pack('f', float(v)))
        print(f"Saved: {name}, shape={list(param.shape)}, elements={len(data)}")

print(f"\nC weights saved to {param_file}")


total = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total}")
