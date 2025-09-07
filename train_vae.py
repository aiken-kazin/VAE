import torch
from torch.utils.data import TensorDataset, DataLoader

# импортируем из другого файла
from vae_model import VAEEmb, train_epochs, evaluate, anomaly_score

# ----- 1. Генерируем фиктивные данные -----
N_train, N_val, N_test = 5000, 1000, 1000
D, L = 768, 16

# "нормальные" данные ~ N(0,1)
X_train = torch.randn(N_train, D)
X_val   = torch.randn(N_val, D)
X_test  = torch.randn(N_test, D)

# искусственно добавим "аномальные" данные в тест
X_anom = torch.randn(200, D) * 5.0   # сильный разброс
X_test = torch.cat([X_test, X_anom], dim=0)

# ----- 2. DataLoader -----
train_dl = DataLoader(TensorDataset(X_train), batch_size=256, shuffle=True)
val_dl   = DataLoader(TensorDataset(X_val), batch_size=256)

# ----- 3. Модель -----
model = VAEEmb(input_dim=D, latent_dim=L, hidden_dims=[256,128])
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

# ----- 4. Обучение -----
train_epochs(model, opt, train_dl, epochs=5)

# ----- 5. Валидация -----
evaluate(model, val_dl)

# ----- 6. Аномалия detection -----
scores_val = anomaly_score(model, X_val)
threshold = torch.quantile(scores_val, 0.95)   # верхние 5% нормальных

scores_test = anomaly_score(model, X_test)
y_pred = (scores_test > threshold).int()

print("Пример скоров:", scores_test[:10])
print("Порог:", threshold.item())
print("Доля аномалий в тесте:", y_pred.float().mean().item())
