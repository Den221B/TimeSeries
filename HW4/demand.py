"""ДЗ 4: панель дневных рядов по товарам, группы регулярности, вероятностный сезонный наивный baseline, метрики, графики."""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

sys.path.append(str(Path(__file__).resolve().parent.parent / "HW1"))
import retail_ts as rt  # noqa: E402  — загрузка и очистка из ДЗ 1

QUANTILES = (0.1, 0.5, 0.9)
QCOLS = ["p10", "p50", "p90"]
GROUPS = ["частые", "средние", "редкие"]
DAY = pd.Timedelta(days=1)


def load_config(path=Path(__file__).with_name("config.yaml")):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for sec, key in [("data", "end"), ("split", "val_start"), ("split", "test_start")]:
        cfg[sec][key] = pd.Timestamp(cfg[sec][key])
    return cfg


# ---------- данные ----------

def load_panel(end):
    """Панель дневных продаж: строки — календарные дни, столбцы — StockCode, значение — сумма Quantity за день.

    Очистка из ДЗ 1: без отмен в тот же день, списаний, служебных кодов и нулевых цен. Коды в верхнем регистре
    (в данных есть 85099f и 85099F). До первой продажи товара — NaN (товара ещё нет в ассортименте), после — 0
    в дни без продаж. Возвращает (Y, is_open): is_open — магазин работал (был хоть один чек).
    """
    df = rt.load_raw()
    cal = rt.store_calendar(df)
    sales = rt.clean_sales(df).assign(StockCode=lambda d: d.StockCode.str.upper())
    days = cal.index[cal.index <= end]
    Y = (sales[sales.date <= end].groupby(["date", "StockCode"]).Quantity.sum()
         .unstack().reindex(days).fillna(0.0))
    return Y.where(Y.gt(0).cummax()), cal.is_open.reindex(days)


def product_stats(Y, is_open, end):
    """Характеристики товаров по открытым дням от первой продажи до `end` включительно (для групп — только train)."""
    X = Y.loc[:end][is_open.loc[:end]]
    n = X.notna().sum()
    nz = X.gt(0)
    pos = X.where(nz)
    return pd.DataFrame({
        "первая_продажа": Y.notna().idxmax(),
        "дней": n,
        "доля_дней_с_продажами": nz.sum() / n,
        "среднее": X.mean(),                       # шт. в открытый день
        "CV2_ненулевых": (pos.std() / pos.mean()) ** 2,  # разброс размера покупки
        "макс_день_к_среднему": X.max() / X.mean(),
    }).loc[n > 0]


def assign_groups(stats, sparse_max, regular_min):
    """Группа регулярности по доле открытых дней с продажами: редкие / средние / частые."""
    return pd.cut(stats["доля_дней_с_продажами"], [0, sparse_max, regular_min, np.inf],
                  labels=GROUPS[::-1], right=False).astype(str).rename("группа")


def eval_items(Y, stats, val_start, cutoff, min_history, active_days):
    """Товары для оценки на периоде, начинающемся с `cutoff` (validation или test).

    1) первая продажа не позже val_start − min_history: у товара ≥ min_history дней истории в train,
       по которым считается его группа; 2) хотя бы одна продажа за active_days дней до cutoff.
    Всё известно до начала периода.
    """
    s = stats[stats["первая_продажа"] <= val_start - min_history * DAY]
    recent = Y.loc[cutoff - active_days * DAY: cutoff - DAY, s.index]
    return s.index[recent.gt(0).any()]


def period_scale(Y, is_open, cutoff, days=56, floor=1.0):
    """Масштаб для sQL: средний спрос товара в открытый день за `days` дней до начала периода, не меньше `floor`.

    Последние недели, а не весь train: у сезонных товаров (рождественских) спрос в train почти нулевой и резко
    растёт к осени — масштаб по train раздул бы их ошибки в десятки раз. Нижняя граница 1 шт.: для товаров,
    продающихся реже, sQL — это просто pinball в штуках, и один товар не может перевесить сотни других.
    """
    X = Y.loc[cutoff - days * DAY: cutoff - DAY][is_open.loc[cutoff - days * DAY: cutoff - DAY]]
    return X.mean().clip(lower=floor).rename("масштаб")


def make_origins(start, end, horizon, step):
    """Начала прогноза раз в step дней от start, пока весь горизонт помещается в период до end включительно."""
    return list(pd.date_range(start, end - (horizon - 1) * DAY, freq=step * DAY))


def covariates(index, is_open):
    """Известные заранее признаки дня: день недели (one-hot, 7) и флаг «магазин открыт»."""
    dow = np.eye(7, dtype=np.float32)[index.dayofweek]
    return np.column_stack([dow, is_open.to_numpy(np.float32)])


# ---------- baseline ----------

def seasonal_naive(Y, is_open, items, origins, horizon=14, season=7, window=56):
    """Вероятностный сезонный наивный прогноз с недельной сезонностью.

    P50 опирается на значение того же дня недели последней недели перед началом прогноза; для шагов 8–14 —
    той же последней недели. Если тот день был праздником (магазин закрыт), берётся тот же день недели
    неделей раньше. Квантили: к нему прибавляются эмпирические квантили сезонных ошибок
    e_t = y_t − y_{t−7} за последние `window` дней истории (оба дня открыты); для j-й недели горизонта
    квантили ошибок умножаются на √j, как у случайного блуждания. Результат обрезается снизу нулём.
    Закрытые дни календаря (субботы, праздники) → 0.
    """
    V = Y[items].to_numpy(float)
    op = is_open.to_numpy()
    k = np.arange(horizon)
    rows = []
    for origin in origins:
        o = Y.index.get_loc(origin)
        hist, hop = V[o - window:o], op[o - window:o]
        e = hist[season:] - hist[:-season]
        e[~(hop[season:] & hop[:-season])] = np.nan
        q = np.nanquantile(e, QUANTILES, axis=0)               # (3, N)
        ref_idx = o - season + k % season
        while not op[ref_idx][op[o + k]].all():                # опора на закрытый день при открытом целевом
            ref_idx = np.where(op[ref_idx] | ~op[o + k], ref_idx, ref_idx - season)
        ref = V[ref_idx]                                       # (H, N)
        mult = np.sqrt(k // season + 1)[:, None]
        P = np.clip(ref[None] + mult[None] * q[:, None, :], 0, None)  # (3, H, N)
        rows.append(_long(Y.index[o:o + horizon], items, origin, P, V[o:o + horizon], op[o:o + horizon]))
    return pd.concat(rows, ignore_index=True).assign(model="Сезонный наивный")


def _long(dates, items, origin, P, y, is_open):
    """Прогнозы (3, H, N) и факт (H, N) → длинная таблица: товар × дата."""
    H, N = y.shape
    P = np.where(is_open[None, :, None], P, 0.0)
    return pd.DataFrame({
        "origin": origin, "item": np.tile(np.asarray(items), H), "date": np.repeat(dates, N),
        "step": np.repeat(np.arange(1, H + 1), N), "is_open": np.repeat(is_open, N), "y": y.ravel(),
        **{c: P[i].ravel() for i, c in enumerate(QCOLS)},
    })


def round_quantiles(fc):
    """Спрос — целое число штук, а квантиль целочисленной величины — целое число: округляем P10/P50/P90.

    Округление монотонно, поэтому порядок P10 ≤ P50 ≤ P90 сохраняется.
    """
    return fc.assign(**{c: fc[c].round() for c in QCOLS})


# ---------- метрики ----------

def pinball(y, p, q):
    """Pinball loss квантиля q: недопрогноз штрафуется с весом q, перепрогноз — с весом 1 − q."""
    d = y - p
    return np.maximum(q * d, (q - 1) * d)


def metrics(fc, scale, by=("model",)):
    """Метрики по открытым дням (в закрытые дни продаж не бывает, их не оцениваем).

    MAE — по P50; PL10/PL50/PL90 — pinball loss в штуках; coverage — доля фактов в [P10, P90] (цель 80 %);
    ширина — средняя P90 − P10 в штуках; sQL — средний pinball по трём квантилям, делённый на масштаб товара
    (`period_scale`): безразмерная метрика, в которой крупные товары не заслоняют мелкие.
    """
    d = fc[fc.is_open].copy()
    for q, c in zip(QUANTILES, QCOLS):
        d[f"PL{c[1:]}"] = pinball(d.y, d[c], q)
    d["ae"] = (d.y - d.p50).abs()
    d["cov"] = (d.y >= d.p10) & (d.y <= d.p90)
    d["width"] = d.p90 - d.p10
    d["sQL"] = d[["PL10", "PL50", "PL90"]].mean(axis=1) / d.item.map(scale)
    g = d.groupby(list(by), sort=False)
    out = g.agg(MAE=("ae", "mean"), PL10=("PL10", "mean"), PL50=("PL50", "mean"), PL90=("PL90", "mean"),
                coverage=("cov", "mean"), ширина=("width", "mean"), sQL=("sQL", "mean"),
                товаров=("item", "nunique"), точек=("y", "size"))
    out.insert(4, "PL_среднее", out[["PL10", "PL50", "PL90"]].mean(axis=1))
    return out


def comparison(fc, scale, groups):
    """Единая таблица: все товары и каждая группа × модель."""
    d = fc.assign(группа=fc.item.map(groups))
    allp = metrics(d, scale).assign(группа="все").set_index("группа", append=True)
    byg = metrics(d, scale, by=("model", "группа"))
    t = pd.concat([allp, byg]).reorder_levels(["группа", "model"])
    return t.reindex(pd.MultiIndex.from_product([["все", *GROUPS], fc.model.unique()], names=["группа", "model"]))


# ---------- графики ----------

def plot_examples(Y, is_open, items, stats, groups, end, ncols=2):
    """Примеры рядов: открытые дни, закрытые дни не рисуем."""
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 2.6 * nrows), sharex=True, squeeze=False)
    for ax, it in zip(axes.flat, items):
        y = Y.loc[:end, it].where(is_open.loc[:end])
        ax.plot(y.index, y, lw=0.7, color="C0")
        st = stats.loc[it]
        ax.set_title(f"{it} · {groups[it]} · дни с продажами {st['доля_дней_с_продажами']:.0%}", fontsize=10)
        ax.set_ylabel("шт. в день")
    for ax in axes.flat[len(items):]:
        ax.set_visible(False)
    fig.suptitle("Примеры дневных рядов (история до начала test)")
    fig.tight_layout()
    return fig


def plot_distributions(Y, is_open, stats, groups, end, sparse_max, regular_min):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    share = stats["доля_дней_с_продажами"]
    axes[0].hist(share, bins=40, color="C0")
    for x in (sparse_max, regular_min):
        axes[0].axvline(x, color="k", ls="--", lw=1)
    axes[0].set(title="Доля открытых дней с продажами (train)", xlabel="доля дней", ylabel="товаров")
    X = Y.loc[:end][is_open.loc[:end]]
    pos = X.stack()
    pos = pos[pos > 0]
    axes[1].hist(np.log10(pos), bins=60, color="C1")
    axes[1].set(title="Дневной спрос в дни с продажами (train)", xlabel="log10(шт. в день)", ylabel="товаро-дней")
    for g, c in zip(GROUPS, ["C2", "C0", "C3"]):
        m = stats.loc[groups.index[groups == g], "среднее"]
        axes[2].hist(np.log10(m), bins=40, alpha=0.6, label=g, color=c)
    axes[2].set(title="Средний спрос товара по группам (train)", xlabel="log10(шт. в открытый день)", ylabel="товаров")
    axes[2].legend(title="группа")
    fig.tight_layout()
    return fig


def plot_split(Y, is_open, cfg, val_origins, test_origins):
    total = Y.sum(axis=1).where(is_open)
    fig, ax = plt.subplots(figsize=(14, 3.5))
    ax.plot(total.index, total, lw=0.7, color="C0", label="все товары, шт. в день")
    sp = cfg["split"]
    ax.axvspan(sp["val_start"], sp["test_start"] - DAY, color="C1", alpha=0.15, label="validation")
    ax.axvspan(sp["test_start"], total.index[-1], color="C3", alpha=0.15, label="test")
    for o in val_origins + test_origins:
        ax.axvline(o, color="k", lw=0.5, ls=":")
    ax.set(title="Разбиение по времени; пунктир — начала 14-дневных прогнозов", ylabel="шт. в день")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def plot_forecasts(Y, is_open, fc, items, origin, groups, history=42):
    """Строки — товары, столбцы — модели: история, факт, P50 и интервал P10–P90."""
    models = list(fc.model.unique())
    fig, axes = plt.subplots(len(items), len(models), figsize=(7 * len(models), 2.8 * len(items)),
                             squeeze=False, sharex=True, sharey="row")
    for r, it in enumerate(items):
        hist = Y.loc[origin - history * DAY: origin - DAY, it].where(is_open)
        for c, m in enumerate(models):
            ax = axes[r, c]
            f = fc[(fc.model == m) & (fc.item == it) & (fc.origin == origin) & fc.is_open]
            ax.plot(hist.index, hist, "o-", ms=2, lw=0.8, color="gray", label="история")
            ax.fill_between(f.date, f.p10, f.p90, color=f"C{c}", alpha=0.25, label="P10–P90")
            ax.plot(f.date, f.p50, "o-", ms=3, color=f"C{c}", label="P50")
            ax.plot(f.date, f.y, "x", color="k", label="факт")
            ax.axvline(origin, color="k", lw=0.6, ls=":")
            ax.set_title(f"{it} · {groups[it]} · {m}", fontsize=10)
            ax.set_ylabel("шт. в день")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
            if r == 0:
                ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Прогноз от {origin.date()} на 14 дней (субботы — магазин закрыт, не показаны)")
    fig.tight_layout()
    return fig
