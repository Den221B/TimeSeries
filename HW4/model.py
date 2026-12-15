"""Глобальная нейросеть для вероятностного прогноза: GRU-энкодер по контексту + MLP-декодер,
прямой прогноз квантилей P10/P50/P90 на все 14 дней сразу (идея MQ-RNN)."""
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from demand import QUANTILES, QCOLS, _long

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.deterministic = True  # воспроизводимость на GPU
torch.backends.cudnn.benchmark = False
Q = torch.tensor(QUANTILES)


class QuantileGRU(nn.Module):
    """Один набор весов на все товары.

    Масштаб: окно делится на s = 1 + среднее контекста, поэтому товары на 1 и на 1000 шт. в день
    выглядят для сети одинаково; log(s) подаётся отдельным признаком, чтобы сеть знала абсолютный уровень.
    Вход энкодера на каждый день контекста: log1p(y/s), день недели, флаг «открыто», log(s).
    Декодер для каждого шага горизонта: последнее состояние GRU + признаки дня + эмбеддинг шага → три числа.
    Квантили не пересекаются по построению: P10 = P50 − softplus(a), P90 = P50 + softplus(b).
    """

    def __init__(self, hidden, layers=1, dropout=0.1, horizon=14, n_cov=8):
        super().__init__()
        self.rnn = nn.GRU(n_cov + 2, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.step = nn.Embedding(horizon, 8)
        self.head = nn.Sequential(nn.Linear(hidden + n_cov + 1 + 8, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, 3))

    def forward(self, z, cov_ctx, cov_fut, log_s):
        B, L = z.shape
        H = cov_fut.shape[1]
        x = torch.cat([torch.log1p(z)[..., None], cov_ctx, log_s.expand(B, L)[..., None]], dim=-1)
        _, h = self.rnn(x)
        steps = self.step.weight[:H].expand(B, H, -1)
        o = self.head(torch.cat([h[-1][:, None].expand(B, H, -1), cov_fut, log_s.expand(B, H)[..., None], steps], -1))
        mid = o[..., 0]
        return torch.stack([mid - F.softplus(o[..., 1]), mid, mid + F.softplus(o[..., 2])], dim=-1)  # (B, H, 3)


class Panel:
    """Панель на устройстве и нарезка окон (товар, начало прогноза): контекст L дней + горизонт H дней."""

    def __init__(self, Y, cov):
        self.index, self.items = Y.index, Y.columns
        self.Y = torch.tensor(Y.to_numpy(np.float32), device=DEVICE)  # NaN до первой продажи
        self.cov = torch.tensor(cov, device=DEVICE)
        self.first = Y.notna().to_numpy().argmax(axis=0)                # индекс первой продажи

    def windows(self, t, i, L, H):
        rows = torch.as_tensor(t, device=DEVICE)[:, None] + torch.arange(-L, H, device=DEVICE)
        y = self.Y[rows, torch.as_tensor(i, device=DEVICE)[:, None]]
        ctx, fut = y[:, :L], y[:, L:]
        s = 1.0 + ctx.mean(dim=1, keepdim=True)
        c = self.cov[rows]
        return ctx / s, c[:, :L], c[:, L:], torch.log(s), fut, s

    def train_pairs(self, L, H, end):
        """Все окна, целиком лежащие в истории до `end` (не включая) и после первой продажи товара."""
        t_max = self.index.get_loc(end) - H
        t, i = [], []
        for j, f in enumerate(self.first):
            ts = np.arange(f + L, t_max + 1)
            t.append(ts)
            i.append(np.full(len(ts), j))
        return np.concatenate(t), np.concatenate(i)

    def eval_pairs(self, items, origins):
        cols = self.items.get_indexer(items)
        t = np.repeat([self.index.get_loc(o) for o in origins], len(cols))
        return t, np.tile(cols, len(origins))


def pinball_loss(pred, y):
    """Средний pinball loss по трём квантилям; закрытые дни (y = 0 при закрытом магазине) маскируются снаружи."""
    d = y[..., None] - pred
    q = Q.to(pred.device)
    return torch.maximum(q * d, (q - 1) * d)


def predict(model, panel, t, i, L, H, batch=4096):
    """Квантили в штуках: (N, H, 3), обрезаны снизу нулём."""
    model.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(t), batch):
            z, cc, cf, ls, _, s = panel.windows(t[b:b + batch], i[b:b + batch], L, H)
            out.append((model(z, cc, cf, ls) * s[..., None]).clamp_min(0))
    return torch.cat(out).cpu().numpy()


def scaled_ql(model, panel, t, i, L, H, scale, is_open):
    """sQL на наборе окон: pinball в штуках / масштаб товара (demand.period_scale), среднее по открытым дням."""
    P = predict(model, panel, t, i, L, H)
    rows = t[:, None] + np.arange(H)
    y = panel.Y.cpu().numpy()[rows, i[:, None]]
    d = y[..., None] - P
    q = np.asarray(QUANTILES)
    pl = np.maximum(q * d, (q - 1) * d).mean(axis=-1) / scale[i][:, None]
    return float(pl[is_open[rows]].mean())


def fit(panel, cfg, L, hidden, train_end, val=None, epochs=None, log=print):
    """Обучение на случайных окнах из истории до train_end.

    val = (t, i, scale, is_open) — окна validation для ранней остановки по sQL; без val учим ровно `epochs` эпох
    (так финальная модель переобучается на train + validation с числом эпох, найденным по validation).
    Возвращает (модель, история по эпохам, лучшая эпоха).
    """
    H = cfg["split"]["horizon"]
    m = cfg["model"]
    torch.manual_seed(m["seed"])
    rng = np.random.default_rng(m["seed"])
    model = QuantileGRU(hidden, m["layers"], m["dropout"], H).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=m["lr"])
    t_all, i_all = panel.train_pairs(L, H, train_end)
    best, best_state, best_epoch, wait, hist = np.inf, None, 0, 0, []
    for epoch in range(1, (epochs or m["max_epochs"]) + 1):
        model.train()
        sel = rng.choice(len(t_all), m["windows_per_epoch"], replace=False)
        losses = []
        for b in range(0, len(sel), m["batch"]):
            k = sel[b:b + m["batch"]]
            z, cc, cf, ls, fut, s = panel.windows(t_all[k], i_all[k], L, H)
            mask = cf[..., 7] > 0                                   # только открытые дни горизонта
            loss = pinball_loss(model(z, cc, cf, ls), fut / s)[mask].mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        row = {"эпоха": epoch, "train_loss": float(np.mean(losses))}
        if val is not None:
            row["val_sQL"] = scaled_ql(model, panel, *val[:2], L, H, val[2], val[3])
            if row["val_sQL"] < best - 1e-5:
                best, best_state, best_epoch, wait = row["val_sQL"], copy.deepcopy(model.state_dict()), epoch, 0
            else:
                wait += 1
        hist.append(row)
        if val is not None and wait >= m["patience"]:
            break
    if val is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = epochs
    log(f"L={L}, hidden={hidden}: эпох {len(hist)}, лучшая {best_epoch}" + (f", val sQL {best:.4f}" if val else ""))
    return model, pd.DataFrame(hist), best_epoch


def forecast(model, panel, items, origins, L, H, is_open):
    """Прогнозы глобальной модели в длинном формате, как у baseline."""
    t, i = panel.eval_pairs(items, origins)
    P = predict(model, panel, t, i, L, H).reshape(len(origins), len(items), H, 3)
    Yv = panel.Y.cpu().numpy()
    op = is_open.to_numpy()
    rows = []
    for k, origin in enumerate(origins):
        o = panel.index.get_loc(origin)
        cols = panel.items.get_indexer(items)
        rows.append(_long(panel.index[o:o + H], items, origin, P[k].transpose(2, 1, 0),
                          Yv[o:o + H][:, cols], op[o:o + H]))
    return pd.concat(rows, ignore_index=True).assign(model="GRU (квантили)")
