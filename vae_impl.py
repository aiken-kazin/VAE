import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader, TensorDataset



class VAEEmb(nn.Module):
    def __init__(self, input_dim=768, latent_dim=16, hidden_dims=[256, 128]):
        super(VAEEmb, self).__init__()

        # --- Encoder ---
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU()
        )

        # два отдельных линейных слоя для mu и logvar
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)

        # --- Decoder ---
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dims[-1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[-1], hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], input_dim)   # возвращаем к исходному размеру
        )

    # ----- 1) Кодировщик: x -> h -> (mu, logvar)
    def encode(self, x):
        h = self.encoder(x)          # (B, 128)
        mu = self.fc_mu(h)           # (B, latent_dim)
        logvar = self.fc_logvar(h)   # (B, latent_dim)
        return mu, logvar
    
    # ----- 2) Репараметризация: z = mu + sigma * eps
    def reparam(self, mu, logvar):
        std = torch.exp(0.5 * logvar)    # sigma = exp(0.5 * logvar), форма (B, latent_dim)
        eps = torch.randn_like(std)      # шум ~ N(0,1), та же форма
        z = mu + std * eps               # (B, latent_dim)
        return z

    # ----- 3) Декодер: z -> x_recon
    def decode(self, z):
        x_recon = self.decoder(z)        # (B, input_dim)
        return x_recon

    # ----- 4) Сквозной проход: x -> (mu, logvar) -> z -> x_recon
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparam(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar
    

def vae_loss(x, x_recon, mu, logvar, beta=1.0):
    """
    x        : исходный эмбеддинг (B,768)
    x_recon  : реконструированный эмбеддинг (B,768)
    mu       : среднее от энкодера (B,latent_dim)
    logvar   : логарифм дисперсии (B,latent_dim)
    beta     : коэффициент для KL (обычно =1)
    """

    # --- Reconstruction loss (MSE) ---
    recon_loss = F.mse_loss(x_recon, x, reduction='mean')

    # --- KL divergence ---
    # формула: -0.5 * Σ (1 + logσ² - μ² - σ²)
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    # Итоговый лосс
    loss = recon_loss + beta * kl_loss
    return loss, recon_loss, kl_loss



# создаём модель и оптимизатор
model = VAEEmb(input_dim=768, latent_dim=16, hidden_dims=[256, 128])
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

def train_step(x_batch):
    """
    x_batch : батч эмбеддингов, форма (B,768)
    """
    model.train()                     # режим обучения
    optimizer.zero_grad()             # обнулить градиенты

    # прямой проход
    x_recon, mu, logvar = model(x_batch)

    # считаем лосс
    loss, recon, kl = vae_loss(x_batch, x_recon, mu, logvar)

    # обратное распространение ошибки
    loss.backward()
    optimizer.step()

    return float(loss), float(recon), float(kl)


# допустим, у тебя уже есть тензор эмбеддингов нормальных звуков:
# X_train: форма (N, 768), dtype=float32
# пример-заглушка (удали у себя):
# X_train = torch.randn(10000, 768)

# train_ds = TensorDataset(X_train)           # каждый элемент = (x,)
# train_dl = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True)


def train_epochs(model, optimizer, train_dl, epochs=10, beta=1.0, device="cpu"):
    model.to(device)
    for epoch in range(1, epochs+1):
        model.train()
        total_loss, total_recon, total_kl, n_batches = 0.0, 0.0, 0.0, 0

        for (xb,) in train_dl:
            xb = xb.to(device)
            optimizer.zero_grad()

            x_rec, mu, logvar = model(xb)
            loss, recon, kl = vae_loss(xb, x_rec, mu, logvar, beta=beta)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_recon += recon.item()
            total_kl += kl.item()
            n_batches += 1

        print(f"Epoch {epoch:03d} | "
              f"loss={total_loss/n_batches:.4f}  "
              f"recon={total_recon/n_batches:.4f}  "
              f"kl={total_kl/n_batches:.4f}")


# Валидация и anomaly score
@torch.no_grad()
def evaluate(model, val_dl, device="cpu"):
    """
    Считаем средние лоссы на валидационном наборе
    """
    model.eval()
    model.to(device)
    total_loss, total_recon, total_kl, n_batches = 0.0, 0.0, 0.0, 0

    for (xb,) in val_dl:
        xb = xb.to(device)
        x_rec, mu, logvar = model(xb)
        loss, recon, kl = vae_loss(xb, x_rec, mu, logvar)

        total_loss  += loss.item()
        total_recon += recon.item()
        total_kl    += kl.item()
        n_batches   += 1

    print(f"Validation | "
          f"loss={total_loss/n_batches:.4f}  "
          f"recon={total_recon/n_batches:.4f}  "
          f"kl={total_kl/n_batches:.4f}")
    
    
# Аномальный скор
@torch.no_grad()
def anomaly_score(model, xb, device="cpu"):
    """
    Возвращает скор аномалии для батча xb
    """
    model.eval()
    xb = xb.to(device)
    x_rec, mu, logvar = model(xb)
    # MSE по признакам, усреднённый по размерности
    scores = torch.mean((xb - x_rec)**2, dim=1)   # (B,)
    return scores.cpu()


# Порог
# допустим, у нас есть валидационные нормальные данные:
# scores_val = anomaly_score(model, X_val)
# threshold = torch.quantile(scores_val, 0.95)   # верхние 5% считаем аномалиями

# # теперь для теста:
# scores_test = anomaly_score(model, X_test)
# y_pred = (scores_test > threshold).int()  # 1 = аномалия, 0 = норм


"""
recon_loss : насколько хорошо модель восстанавливает вход.
kl_loss : насколько распределение q(z|x) близко к стандартному нормальному N(0,1).
loss = recon_loss + kl_loss : баланс между «копировать правильно» и «делать гладкое латентное пространство».
"""




