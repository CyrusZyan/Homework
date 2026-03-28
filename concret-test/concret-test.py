# =========================== 1. 导入所需库 ===========================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# 设置随机种子，保证结果可重复
torch.manual_seed(42)
np.random.seed(42)

# =========================== 2. 加载数据集 ===========================
# 读取CSV文件，假设文件与代码在同一目录下
df = pd.read_csv('Concrete_Data_Yeh.csv')

# 查看数据集基本信息
print("数据集形状:", df.shape)
print("前5行数据:\n", df.head())
print("数据统计描述:\n", df.describe())
print("缺失值检查:\n", df.isnull().sum())   # 结果显示无缺失值

# =========================== 3. 特征与目标分离 ===========================
# 前8列是输入特征，最后一列是输出目标（混凝土抗压强度）
X = df.iloc[:, :-1].values   # 特征矩阵 (n_samples, 8)
y = df.iloc[:, -1].values    # 目标向量 (n_samples,)

print("特征维度:", X.shape)
print("目标维度:", y.shape)

# =========================== 4. 相关性分析（特征选择探索）===========================
# 计算所有特征与目标变量的相关系数
correlations = df.corr()['csMPa'].sort_values(ascending=False)
print("\n各特征与混凝土强度的相关系数:\n", correlations)

# 绘制相关性热力图
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title("特征间相关系数热力图")
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
plt.show()

# 注：根据相关系数，age、cement等与强度正相关较强，可后续保留全部特征进行神经网络训练。

# =========================== 5. 数据集划分（前80%训练，后20%测试）==========================
# 严格按照顺序划分，不打乱
split_idx = int(0.8 * len(X))
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

print(f"训练集样本数: {len(X_train)}, 测试集样本数: {len(X_test)}")

# =========================== 6. 数据标准化 ===========================
# 对输入特征进行标准化（零均值，单位方差），使用训练集的统计量转换测试集
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 将numpy数组转换为PyTorch张量
X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

# 创建 DataLoader，方便批量训练
batch_size = 32
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)  # 训练时打乱顺序有助于收敛

# =========================== 7. 定义神经网络模型 ===========================
class ConcreteStrengthNN(nn.Module):
    """
    简单的全连接神经网络，用于回归预测
    结构：输入层(8) -> 隐藏层1(128) -> 隐藏层2(64) -> 隐藏层3(32) -> 输出层(1)
    激活函数使用 ReLU，输出层无激活函数（回归任务）
    """
    def __init__(self, input_dim=8):
        super(ConcreteStrengthNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)          # 回归任务，输出层不应用激活函数
        return x

# 实例化模型、定义损失函数和优化器
model = ConcreteStrengthNN(input_dim=8)
criterion = nn.MSELoss()        # 均方误差损失
optimizer = optim.Adam(model.parameters(), lr=0.001)   # Adam优化器

# 可选：将模型移至GPU（如果可用）
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
print(f"使用设备: {device}")

# =========================== 8. 训练模型 ===========================
num_epochs = 200
train_losses = []   # 记录每个epoch的平均损失

for epoch in range(num_epochs):
    model.train()                 # 切换到训练模式
    epoch_loss = 0.0
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)

        # 前向传播
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)

        # 反向传播与优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * batch_X.size(0)

    avg_loss = epoch_loss / len(X_train)
    train_losses.append(avg_loss)

    # 每20个epoch打印一次损失
    if (epoch+1) % 20 == 0:
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")

# 绘制训练损失曲线
plt.figure(figsize=(8,5))
plt.plot(range(1, num_epochs+1), train_losses, label='Training Loss')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('Training Loss Curve')
plt.legend()
plt.grid(True)
plt.savefig('training_loss.png')
plt.show()

# =========================== 9. 测试集评估 ===========================
model.eval()   # 切换到评估模式
with torch.no_grad():
    y_pred_tensor = model(X_test_tensor.to(device))
    y_pred = y_pred_tensor.cpu().numpy()
    y_true = y_test_tensor.numpy()

# 计算评估指标：均方误差(MSE) 和 决定系数(R²)
mse = mean_squared_error(y_true, y_pred)
r2 = r2_score(y_true, y_pred)
print(f"\n测试集评估结果:")
print(f"均方误差 (MSE): {mse:.4f}")
print(f"决定系数 (R²): {r2:.4f}")

# =========================== 10. 预测结果可视化 ===========================
plt.figure(figsize=(8, 6))
plt.scatter(y_true, y_pred, alpha=0.6, edgecolors='k', label='预测值')
plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2, label='理想线')
plt.xlabel('真实抗压强度 (MPa)')
plt.ylabel('预测抗压强度 (MPa)')
plt.title('神经网络预测值与真实值对比')
plt.legend()
plt.grid(True)
plt.savefig('prediction_scatter.png')
plt.show()

# =========================== 11. 保存模型（可选）===========================
torch.save(model.state_dict(), 'concrete_strength_model.pth')
print("模型已保存为 concrete_strength_model.pth")
