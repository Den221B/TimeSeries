"""ДЗ 5: интерпретируемый N-BEATS из NeuralForecast на панели ДЗ 4 — данные в формате библиотеки, обучение,
прогноз с вкладами компонент (уровень, тренд, сезонность), метрики точечного прогноза, графики."""
import logging
import sys
import warnings
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

sys.path.append(str(Path(__file__).resolve().parent.parent / "HW4"))
from demand import DAY  # noqa: E402

from neuralforecast import NeuralForecast  # noqa: E402
from neuralforecast.models import NBEATS  # noqa: E402
from neuralforecast.tsdataset import TimeSeriesDataset  # noqa: E402

for name in ("pytorch_lightning", "lightning_fabric", "lightning"):
    logging.getLogger(name).setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*LeafSpec.*")

COMPONENTS = ["уровень", "тренд", "сезонность"]
TRAINER = dict(enable_progress_bar=False, logger=False, enable_checkpointing=False, enable_model_summary=False,
               deterministic=True)


def load_config(path=Path(__file__).with_name("config.yaml")):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def to_long(Y, is_open, end, min_len=0, mask_closed=False):
    """Панель → длинная таблица NeuralForecast: unique_id, ds, y, available_mask.

    Ряд начинается с первой продажи (раньше товара нет). min_len — минимальная длина ряда к `end`.
    mask_closed=True ставит available_mask = 0 в закрытые дни: они выпадают из loss и статистик масштаба. По умолчанию
    закрытые дни — обычные нули ряда: с маской N-BEATS теряет фазу недели (см. ноутбук, раздел 5.3).
    """
    d = Y.loc[:end].stack().dropna().rename("y").reset_index()
    d.columns = ["ds", "unique_id", "y"]
    d["available_mask"] = d.ds.map(is_open).astype(float) if mask_closed else 1.0
    n = d.groupby("unique_id").ds.transform("size")
    return d[n >= min_len].sort_values(["unique_id", "ds"]).reset_index(drop=True)[
        ["unique_id", "ds", "y", "available_mask"]]


def fit(df, mc, H, max_steps):
    """Интерпретируемый N-BEATS: стек тренда и стек сезонности по одному блоку, loss — MAE, ровно max_steps шагов.

    В каждом блоке MLP: вход L → 256 → 256 → 256 (mlp_units = [[256, 256], [256, 256]] плюс входной слой).
    Базис тренда в NeuralForecast — многочлен степени n_basis (1, x, …, x^n_basis).
    """
    model = NBEATS(
        h=H, input_size=mc["input_size"], stack_types=["trend", "seasonality"], n_blocks=[1, 1],
        mlp_units=[[mc["hidden"]] * 2] * 2, n_basis=mc["n_basis"], n_harmonics=mc["n_harmonics"],
        scaler_type=mc["scaler"], learning_rate=mc["lr"], num_lr_decays=-1, max_steps=max_steps,
        batch_size=mc["batch_series"], windows_batch_size=mc["batch_windows"], random_seed=mc["seed"],
        alias="N-BEATS", **TRAINER)
    nf = NeuralForecast(models=[model], freq="D")
    nf.fit(df=df)
    return nf


def window_shift(hist, L):
    """Сдвиг стандартного скейлера: среднее последних L дней ряда по дням с available_mask = 1."""
    t = hist.groupby("unique_id").tail(L)
    g = t.assign(w=t.y * t.available_mask).groupby("unique_id")
    return g.w.sum() / g.available_mask.sum()


def components(nf, hist, L):
    """Прогноз на H дней после конца истории каждого ряда и вклады компонент, в штуках.

    Сеть работает в нормированной шкале z = (y − μ)/σ окна. В ней прогноз = z_T + тренд + сезонность, где z_T —
    последнее значение окна (уровень Naive1). Обратно: ŷ = μ + σ·(z_T + тренд + сезонность)
    = y_T + σ·тренд + σ·сезонность. Метод decompose() библиотеки применяет μ + σ·(…) к каждой компоненте
    отдельно, и μ входит в сумму трижды; поэтому из тренда и сезонности μ вычитаем, μ считаем по окну сами.
    Возвращает длинную таблицу (товар × шаг): прогноз predict(), сумма компонент decompose() как есть, μ и вклады.
    """
    model = nf.models[0]
    pred = nf.predict(df=hist)
    dataset, uids, _, _ = TimeSeriesDataset.from_df(hist)
    uids = pd.Index(uids)
    parts = model.decompose(dataset=dataset).astype(np.float64)    # (N, 3, H); сеть считает во float32
    N, _, H = parts.shape
    raw = pred.pivot(index="unique_id", columns="ds", values="N-BEATS").reindex(uids).to_numpy(dtype=np.float64)
    mu = window_shift(hist, L).reindex(uids).to_numpy()
    assert raw.shape == (N, H) and np.isfinite(raw).all() and np.isfinite(mu).all(), "порядок рядов разъехался"
    comp = parts.copy()
    comp[:, 1:] -= mu[:, None, None]
    return pd.DataFrame({
        "item": np.repeat(uids.to_numpy(), H), "step": np.tile(np.arange(1, H + 1), N),
        "прогноз_сети": raw.ravel(), "сумма_decompose": parts.sum(axis=1).ravel(), "μ": np.repeat(mu, H),
        **{c: comp[:, k].ravel() for k, c in enumerate(COMPONENTS)},
    })


def rolling_forecast(nf, Y, is_open, items, origins, L, H, mask_closed=False):
    """Прогнозы и вклады для каждого начала прогноза; история — все факты до начала, как в ДЗ 4."""
    out = []
    op = is_open.to_numpy()
    for origin in origins:
        hist = to_long(Y[items], is_open, origin - DAY, mask_closed=mask_closed)
        c = components(nf, hist, L)
        o = Y.index.get_loc(origin)
        dates = Y.index[o:o + H]
        yh = Y.loc[dates].reindex(columns=pd.Index(c.item.unique()))
        c.insert(0, "origin", origin)
        c.insert(2, "date", dates[c.step - 1])
        c.insert(4, "is_open", np.tile(op[o:o + H], len(yh.columns)))
        c.insert(5, "y", yh.to_numpy().T.ravel())
        c["y_T"] = c.item.map(hist.groupby("unique_id").y.last())
        out.append(c)
    fc = pd.concat(out, ignore_index=True)
    fc["p50"] = fc["прогноз_сети"].clip(lower=0).where(fc.is_open, 0.0)  # спрос ≥ 0; закрытый день → 0, как в ДЗ 4
    return fc.assign(model="N-BEATS")


def perturb_last(hist, delta):
    """Прибавить delta (Series по товарам) к последнему дню истории каждого ряда."""
    h = hist.copy()
    last = h.groupby("unique_id").tail(1).index
    h.loc[last, "y"] += h.loc[last, "unique_id"].map(delta).fillna(0).to_numpy()
    return h


def point_metrics(fc, scale, by=("model",)):
    """MAE точечного прогноза (p50), sMAE = |ошибка| / масштаб товара (как в sQL ДЗ 4), объём = Σ прогноз / Σ факт; открытые дни."""
    d = fc[fc.is_open]
    ae = (d.y - d.p50).abs()
    g = d.assign(ae=ae, sae=ae / d.item.map(scale)).groupby(list(by), sort=False)
    m = g.agg(MAE=("ae", "mean"), sMAE=("sae", "mean"), товаров=("item", "nunique"), точек=("y", "size"),
              sp=("p50", "sum"), sy=("y", "sum"))
    return m.assign(объём=m.sp / m.sy).drop(columns=["sp", "sy"])


def plot_cases(Y, is_open, fc, base, cases, history=42):
    """Строка — пример (товар, начало прогноза). Слева история, факт, прогнозы; справа вклады на горизонте."""
    fig, axes = plt.subplots(len(cases), 2, figsize=(15, 2.9 * len(cases)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.6, 1]})
    for r, (title, it, origin) in enumerate(cases):
        f = fc[(fc.item == it) & (fc.origin == origin)]
        b = base[(base.item == it) & (base.origin == origin) & base.is_open]
        hist = Y.loc[origin - history * DAY: origin - DAY, it].where(is_open)
        fo = f[f.is_open]
        ax = axes[r, 0]
        ax.plot(hist.index, hist, "o-", ms=2, lw=0.8, color="gray", label="история")
        ax.plot(fo.date, fo.y, "x", color="k", label="факт")
        ax.plot(fo.date, fo.p50, "o-", ms=3, color="C3", label="N-BEATS")
        ax.plot(b.date, b.p50, "s--", ms=2.5, lw=0.8, color="C0", alpha=0.7, label="baseline P50")
        ax.axvline(origin, color="k", lw=0.6, ls=":")
        ax.set_title(f"{title}: {it}, прогноз от {origin:%d.%m}", fontsize=10)
        ax.set_ylabel("шт. в день")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
        ax = axes[r, 1]
        for c, col in zip(COMPONENTS, ["C2", "C1", "C4"]):
            ax.plot(f.step, f[c], "o-", ms=3, lw=1, color=col, label=c)
        ax.plot(f.step, f["прогноз_сети"], "k-", lw=1.8, alpha=0.6, label="сумма = прогноз")
        for s in f.step[~f.is_open.to_numpy()]:
            ax.axvspan(s - 0.5, s + 0.5, color="gray", alpha=0.15, lw=0)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(range(1, 15))
        ax.set_xlabel("шаг горизонта (серым — закрытый день)")
        ax.set_title("вклады компонент, шт.", fontsize=10)
        if r == 0:
            axes[r, 0].legend(fontsize=8, loc="upper left")
            ax.legend(fontsize=8, loc="upper left", ncol=2)
    fig.tight_layout()
    return fig
