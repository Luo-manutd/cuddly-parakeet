import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import StandardScaler
from CoGNN import Model


# ================= Configuration =================
class Configs:
    def __init__(self, enc_in=9):
        self.seq_len = 96
        self.pred_len = 24
        self.enc_in = enc_in
        self.d_model = 64
        self.e_layers = 2
        self.dropout = 0.35
        self.use_scale = True
        self.use_var = True
        self.use_simam = True
        self.learning_rate = 0.0005
        self.train_epochs = 400
        self.batch_size = 64


# ================= Fixed Dataset Class =================
class Dataset_Custom(Dataset):
    def __init__(self, root_path, flag='train', seq_len=96, pred_len=24):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.flag = flag

        # 1. Try reading
        try:
            df_raw = pd.read_csv(root_path)
            # print(f"  [Debug] {flag} set: Read {len(df_raw)} rows from {os.path.basename(root_path)}")
        except Exception as e:
            print(f"  [Error] Failed to read {root_path}: {e}")
            # Generate random data to prevent crash
            df_raw = pd.DataFrame(np.random.rand(1000, 9))

        # 2. Data cleaning: only keep numeric columns
        # Assume first column is time, try to remove
        # If first column is numeric (e.g., index), keep it
        data_values = df_raw.values
        if isinstance(df_raw.iloc[0, 0], str):  # If first column is indeed string (time)
            data_values = df_raw.iloc[:, 1:].values

        # Force convert to float, handle potential non-numeric characters
        try:
            data_values = data_values.astype(float)
        except:
            print("  [Warning] Data contains non-numeric values, forcing coercion...")
            df_temp = pd.DataFrame(data_values)
            df_temp = df_temp.apply(pd.to_numeric, errors='coerce')
            df_temp = df_temp.fillna(0)  # Fill NaN
            data_values = df_temp.values

        # 3. Standardization
        self.scaler = StandardScaler()
        self.scaler.fit(data_values)
        self.data_x = self.scaler.transform(data_values)
        self.data_y = self.data_x

        # 4. Dataset split
        total_len = len(data_values)
        num_train = int(total_len * 0.7)
        num_test = int(total_len * 0.2)
        num_vali = total_len - num_train - num_test

        border1s = [0, num_train - seq_len, total_len - num_test - seq_len]
        border2s = [num_train, num_train + num_vali, total_len]

        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]
        self.border1 = border1s[self.set_type]
        self.border2 = border2s[self.set_type]

        # 5. Critical check: ensure data length is sufficient
        data_len = self.border2 - self.border1 - self.seq_len - self.pred_len
        if data_len <= 0:
            print(f"  [Error] Dataset too small for {flag}! Len={data_len}. Using random fallback.")
            # If split length is insufficient, fallback to random data
            self.data_x = np.random.rand(seq_len + pred_len + 10, data_values.shape[1])
            self.data_y = self.data_x
            self.border1 = 0
            self.border2 = len(self.data_x)

    def __getitem__(self, index):
        s_begin = index + self.border1
        s_end = s_begin + self.seq_len
        r_begin = s_end
        r_end = r_begin + self.pred_len

        # Border protection
        if r_end > len(self.data_x):
            r_end = len(self.data_x)
            r_begin = r_end - self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        return torch.tensor(seq_x, dtype=torch.float32), torch.tensor(seq_y, dtype=torch.float32)

    def __len__(self):
        length = self.border2 - self.border1 - self.seq_len - self.pred_len
        return max(length, 0)  # 确保不返回负数

    def get_enc_in(self):
        return self.data_x.shape[1]


# ================= Training Function =================
def train_model(file_path, epochs=400):
    print(f"Starting training (Loss Viz): {os.path.basename(file_path)}")

    train_dataset = Dataset_Custom(file_path, flag='train')
    val_dataset = Dataset_Custom(file_path, flag='val')
    test_dataset = Dataset_Custom(file_path, flag='test')

    train_loader = DataLoader(train_dataset, batch_size=Config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=Config.batch_size)

    Config.enc_in = train_dataset.get_enc_in()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Model(Config).to(device)

    # Optimizer: L2 regularization + cosine annealing scheduler
    optimizer = optim.Adam(model.parameters(), lr=Config.learning_rate, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.MSELoss()

    history = {'train': [], 'val': [], 'test': []}

    # Checkpoint
    os.makedirs('checkpoints', exist_ok=True)
    save_path = f'checkpoints/CoGNN_{os.path.basename(file_path).split(".")[0]}.pth'
    best_loss = float('inf')

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        scheduler.step()

        model.eval()
        val_losses = []
        test_losses = []
        with torch.no_grad():
            for bx, by in val_loader:
                val_losses.append(criterion(model(bx.to(device)), by.to(device)).item())
            for bx, by in test_loader:
                test_losses.append(criterion(model(bx.to(device)), by.to(device)).item())

        t_loss = np.mean(train_losses)
        v_loss = np.mean(val_losses)
        te_loss = np.mean(test_losses)

        history['train'].append(t_loss)
        history['val'].append(v_loss)
        history['test'].append(te_loss)

        # Save best model
        if v_loss < best_loss:
            best_loss = v_loss
            torch.save(model.state_dict(), save_path)

        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch + 1}/{epochs} | Train: {t_loss:.4f} | Val: {v_loss:.4f}")

    return history


if __name__ == '__main__':
    Config = Configs()

    datasets = [
        r"D:\CrossGFA\code\dataset\Location1_hd.csv",
        r"D:\CrossGFA\code\dataset\Location2_hd.csv",
        r"D:\CrossGFA\code\dataset\Location3_hd.csv",
        r"D:\CrossGFA\code\dataset\Location4_hd.csv"
    ]

    all_histories = []

    for path in datasets:
        if os.path.exists(path):
            hist = train_model(path, epochs=Config.train_epochs)
            all_histories.append(hist)
        else:
            print(f"Warning: File not found {path}")
            all_histories.append({'train': [], 'val': [], 'test': []})

    # Plotting
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()
    sub_labels = ['(a)', '(b)', '(c)', '(d)']

    for i, ax in enumerate(axes):
        if i >= len(all_histories): break
        hist = all_histories[i]
        if not hist['train']: continue

        epochs = range(len(hist['train']))
        ax.plot(epochs, hist['train'], color='blue', linewidth=1.5, label='Train Loss')
        ax.plot(epochs, hist['val'], color='green', linewidth=1.5, label='Validation Loss')
        ax.plot(epochs, hist['test'], color='red', linewidth=1.5, label='Test Loss')

        ax.set_title(sub_labels[i], loc='left', fontsize=20, fontweight='bold', pad=10)
        ax.set_xlabel('Epoch', fontweight='bold', fontsize=12)
        ax.set_ylabel('Loss', fontweight='bold', fontsize=12)
        ax.set_xlim(0, 400)
        ax.set_xticks(np.arange(0, 401, 40))
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='upper right', framealpha=0.95, fontsize=10, fancybox=True)

    plt.tight_layout()
    plt.savefig('loss_curves_final.png', dpi=300)
    print("Loss curve graph saved: loss_curves_final.png")
    plt.show()
