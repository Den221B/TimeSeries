"""Иерархические ряды продаж сумок: иерархия, базовые прогнозы моделей ДЗ 2 и их согласование (ДЗ 3)."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent / "HW2"))
import forecast as fc  # noqa: E402  — модели и метрики из ДЗ 2 (подключает retail_ts из ДЗ 1)

rt = fc.rt
TOTAL = "Сумки (3 типа)"
TYPES = {"JUMBO BAG": "JUMBO", "LUNCH BAG": "LUNCH BAG", "CHARLOTTE BAG": "CHARLOTTE BAG"}  # тип → ключ в Description
LEVELS = ["0 · всего", "1 · тип", "2 · товар"]
GROUPS = ["0 · всего", "1 · тип", "2 · товар", "2 · прочие"]  # для метрик нижний уровень делится на товары и «прочие»
TEST_START = "2011-08-15"  # понедельник первой тестовой недели (первое начало прогноза — неделя 15–21.08.2011)


# ---------- данные и иерархия ----------

def load_sales(end="2011-12-01"):
    """Очищенные продажи и календарь магазина из ДЗ 1 (период до 30.11.2011).

    Коды приводятся к верхнему регистру: в данных встречаются 85099F и 85099f — один и тот же товар.
    """
    df = rt.load_raw()
    cal = rt.store_calendar(df)
    sales = rt.clean_sales(df)
    sales = sales[sales.date < end].assign(StockCode=lambda d: d.StockCode.str.upper())
    return sales, cal[cal.index < end]


def build_tree(sales, until=TEST_START, top=3):
    """Справочник товар → тип → нижний узел.

    Тип — по ключевому слову в первом доступном описании товара.
    Отдельный нижний узел получают топ-`top` товаров типа по штукам среди продававшихся каждую неделю —
    **только по данным до `until`** (начала теста), чтобы структура не зависела от будущего.
    Остальные товары, в том числе появившиеся позже, — «<тип>: прочие»: нижний уровень покрывает все продажи типа.
    """
    desc = (sales.dropna(subset=["Description"]).sort_values("InvoiceDate", kind="stable")
            .drop_duplicates("StockCode").set_index("StockCode").Description)
    typ = pd.Series(None, index=desc.index, dtype=object)
    for name, kw in TYPES.items():
        hit = desc.str.contains(kw, regex=False)
        assert not (hit & typ.notna()).any(), f"товар попал в два типа: {kw}"
        typ[hit] = name
    tree = pd.DataFrame({"desc": desc, "type": typ}).dropna()
    hist = (sales[(sales.date < until) & sales.StockCode.isin(tree.index)]
            .assign(week=lambda d: d.date.dt.to_period("W-SUN")))
    tree = tree.join(hist.groupby("StockCode").agg(qty=("Quantity", "sum"), weeks=("week", "nunique")))
    regular = tree[tree.weeks == hist.week.nunique()]
    tops = regular.sort_values("qty", ascending=False).groupby("type").head(top).index
    tree["node"] = np.where(tree.index.isin(tops), tree.index, tree.type + ": прочие")
    return tree.sort_values(["type", "qty"], ascending=[True, False])


def summing_matrix(tree):
    """Матрица суммирования S (узлы × нижние узлы): строка узла — какие нижние ряды в него входят.

    Порядок строк: всего, типы, нижний уровень (последние строки S — единичная матрица).
    """
    b = (tree.drop_duplicates("node").assign(other=lambda d: d.node.str.endswith("прочие"))
         .sort_values(["type", "other"], kind="stable"))
    rows = {TOTAL: np.ones(len(b))}
    rows |= {t: (b.type == t).to_numpy(float) for t in TYPES}
    rows |= {n: (b.node == n).to_numpy(float) for n in b.node}
    return pd.DataFrame(rows, index=b.node.values).T.rename_axis(columns=None)


def node_level(S):
    """Уровень узла по числу нижних рядов в нём."""
    nb = S.shape[1]
    return pd.Series([LEVELS[0] if k == nb else LEVELS[2] if k == 1 else LEVELS[1] for k in S.sum(1)],
                     index=S.index)


def node_group(S):
    """Уровень узла, но нижний уровень разделён на отдельные товары и «прочие» (это разные по природе ряды)."""
    g = node_level(S)
    return g.mask(g.index.str.endswith("прочие"), GROUPS[3])


def children(S):
    """Прямые потомки каждого агрегированного узла."""
    types = node_level(S).loc[lambda l: l == LEVELS[1]].index.tolist()
    return {TOTAL: types} | {t: S.columns[S.loc[t] == 1].tolist() for t in types}


def weekly(sales, key, cal, end="2011-12-01"):
    """Недельные ряды «штук в рабочий день» по группам `key` (StockCode → группа), как в ДЗ 2.

    Дни строятся по 6-дневному календарю магазина: закрытый день — NaN, открытый без продаж — 0.
    Неделя = среднее по рабочим дням; рождественская неделя — NaN; неделя, обрезанная концом периода, отброшена.
    Делитель (число рабочих дней) у всех узлов общий, поэтому средние складываются так же, как суммы.
    """
    idx = pd.bdate_range(cal.index[0], cal.index[-1], freq="C", weekmask=rt.WEEKMASK, name="date")
    s = sales[sales.StockCode.isin(key.index)]
    d = s.groupby(["date", s.StockCode.map(key)]).Quantity.sum().unstack(fill_value=0)
    d = d.reindex(idx, fill_value=0).astype(float)
    d.loc[~cal.is_open.reindex(idx).to_numpy()] = np.nan
    w = d.resample("W-SUN").mean()
    return w[w.index < pd.Timestamp(end)].rename_axis(columns=None)


def aggregate(Yb, S):
    """Все уровни из нижнего: Y = Yb · Sᵀ (столбцы — узлы в порядке строк S)."""
    return Yb[S.columns] @ S.T


def check_hierarchy(sales, tree, cal, S, Y):
    """Проверки иерархии.

    - у каждого товара ровно один родитель-тип;
    - узел = сумма прямых потомков (типы → всего, товары → тип);
    - ряды типов и «всего», посчитанные напрямую из чеков (groupby по типу, без S), совпадают с S · y_нижний:
      каждый товар справочника учтён ровно один раз.
    """
    lv = node_level(S)
    direct = pd.concat([weekly(sales, pd.Series(TOTAL, index=tree.index), cal),
                        weekly(sales, tree.type, cal)], axis=1)
    rows = {node: {"уровень": lv[node], "потомков": len(kids),
                   "max |узел − Σ потомков|": (Y[node] - Y[kids].sum(1, min_count=1)).abs().max(),
                   "max |узел − ряд из чеков|": (Y[node] - direct[node]).abs().max()}
            for node, kids in children(S).items()}
    one_parent = (S.loc[lv == LEVELS[1]].sum(0) == 1).all()
    return pd.DataFrame(rows).T, one_parent


# ---------- согласование ----------

def shrink_cov(E):
    """Ковариация остатков со сжатием к диагонали (Schäfer–Strimmer), как в MinT(shrink).

    Остатков (недель) немного больше числа рядов — выборочная ковариация шумная и плохо обусловлена,
    поэтому внедиагональные элементы сжимаются к нулю с коэффициентом λ, подобранным по данным.
    """
    n = len(E)
    centered = E - E.mean(axis=0)
    W = centered.T @ centered / n
    X = centered / np.sqrt(np.diag(W))
    R = X.T @ X / n
    v = ((X ** 2).T @ X ** 2 - (X.T @ X) ** 2 / n) / (n * (n - 1))
    np.fill_diagonal(v, 0)
    np.fill_diagonal(R, 0)
    strength = np.square(R).sum()
    lam = np.clip(v.sum() / strength, 0, 1) if strength else 1.0
    return lam * np.diag(np.diag(W)) + (1 - lam) * W


def reconcile(yhat, S, method, resid=None, hist=None):
    """Согласование базовых прогнозов yhat (h × узлы) по иерархии S (узлы × нижние).

    Порядок узлов: первая строка S — «всего», последние строки — нижние ряды (единичная матрица).
    BU   — снизу вверх: берём прогнозы нижнего уровня и суммируем.
    TD   — сверху вниз: прогноз «всего» делим по доле каждого нижнего ряда в суммарных продажах на обучении
           (hist; «доли средних»: mean(y_j) / mean(y_всего)).
    OLS / WLS / MinT — оптимальное согласование ỹ = S (Sᵀ W⁻¹ S)⁻¹ Sᵀ W⁻¹ ŷ: ближайшая к ŷ согласованная точка
    в метрике W⁻¹. OLS: W = I; WLS: W = diag(число нижних рядов в узле); MinT: W — ковариация остатков (resid).
    """
    nb = S.shape[1]
    if method == "BU":
        return yhat[:, -nb:] @ S.T
    if method == "TD":
        p = hist[:, -nb:].mean(0) / hist[:, 0].mean()
        return np.outer(yhat[:, 0], p) @ S.T
    W = {"OLS": lambda: np.eye(len(S)), "WLS": lambda: np.diag(S.sum(1)),
         "MinT": lambda: shrink_cov(resid)}[method]()
    weighted_S = np.linalg.solve(W, S)
    G = np.linalg.solve(S.T @ weighted_S, weighted_S.T)
    return yhat @ (S @ G).T


METHODS = ["Базовый", "BU", "TD", "OLS", "WLS", "MinT"]


def base_models(Y, origins, max_pq=2):
    """Базовые модели из ДЗ 2 в форме f(узел, y_train, h) → (прогноз, остатки на обучении).

    ETS — Holt–Winters с затухающим трендом; ARIMA — порядок по AIC для каждого узла на обучении первого начала
    (как в ДЗ 2). Остатки нужны методу MinT.
    """
    first = Y.iloc[:origins[0]].interpolate(limit_direction="both")
    orders = {c: fc.select_arima(first[c].to_numpy(), 1, max_pq, check_convergence=True) for c in Y}
    models = {"ETS": lambda c, y, h: fc.ets(y, h, resid=True),
              "ARIMA": lambda c, y, h: fc.arima(y, h, *orders[c], resid=True, check_convergence=True)}
    return models, orders


def backtest(Y, S, origins, h, model):
    """Скользящее начало (как в ДЗ 2): на каждом начале базовая модель для каждого узла, затем все методы согласования.

    Всё — по обучающей части: Box–Cox λ и параметры модели, остатки для MinT, доли для TD, масштаб MASE.
    """
    Sm, n, nb = S.loc[Y.columns].to_numpy(), Y.shape[1], S.shape[1]
    assert Sm[0].all() and np.allclose(Sm[-nb:], np.eye(nb)), "порядок узлов: «всего» первым, нижние — последними"
    rows = []
    for o in origins:
        train = Y.iloc[:o].interpolate(limit_direction="both")
        base, resid = map(np.column_stack, zip(*(model(c, train[c].to_numpy(), h) for c in Y.columns)))
        scale = np.abs(np.diff(train.to_numpy(), axis=0)).mean(0)
        for method in METHODS:
            yhat = base if method == "Базовый" else reconcile(base, Sm, method, resid, train.to_numpy())
            if not np.isfinite(yhat).all():
                raise ValueError(f"{method}: нечисловой или бесконечный прогноз от {Y.index[o].date()}")
            rows.append(pd.DataFrame({
                "method": method, "node": np.tile(Y.columns, h), "origin": Y.index[o],
                "step": np.repeat(np.arange(1, h + 1), n), "date": np.repeat(Y.index[o:o + h], n),
                "y": Y.to_numpy()[o:o + h].ravel(), "yhat": yhat.ravel(), "scale": np.tile(scale, h)}))
    return pd.concat(rows, ignore_index=True)


def coherence_gap(f, S, *, max_absolute=False):
    """Разрыв между прогнозом узла и суммой его нижних рядов.

    По умолчанию — средний относительный разрыв в процентах. При max_absolute=True —
    максимальный абсолютный разрыв в единицах ряда на всех отсечках и шагах.
    """
    w = f.pivot(index=["method", "origin", "step"], columns="node", values="yhat")
    agg = [n for n in S.index if S.loc[n].sum() > 1]
    gap = (w[agg] - w[S.columns].to_numpy() @ S.loc[agg].T.to_numpy()).abs()
    order = f.method.drop_duplicates()
    if max_absolute:
        return gap.groupby(level="method", sort=False).max().reindex(order)
    denom = w[agg].abs().replace(0, np.nan)
    return (gap / denom * 100).groupby(level="method", sort=False).mean().reindex(order)


def level_metrics(f, S, horizons):
    """Метрики ДЗ 2 (MAE, RMSE, WAPE, MASE) по группам узлов (см. node_group), методам и горизонтам 1..h.

    WAPE группы = Σ|e| / Σy по всем её узлам; MASE — среднее масштабированных ошибок по узлам.
    """
    g = node_group(S)
    out = [fc.metrics(d.rename(columns={"method": "model"}), horizons).assign(level=name)
           for name, d in f.assign(level=f.node.map(g)).groupby("level")]
    return (pd.concat(out, ignore_index=True).rename(columns={"model": "method"})
            .sort_values("level", key=lambda s: s.map(GROUPS.index), kind="stable", ignore_index=True))


def change_vs_base(mt, metric="WAPE"):
    """Изменение метрики относительно базового прогноза, % (минус — согласование улучшило)."""
    w = mt.pivot_table(index=["level", "h"], columns="method", values=metric, sort=False)[METHODS]
    return ((w.drop(columns="Базовый").T / w["Базовый"] - 1) * 100).T.round(1)


def bias(f, key):
    """Смещение Σ(y − ŷ) / Σy по группам узлов key (узел → группа): минус — прогноз завышен."""
    d = f.dropna(subset=["y"]).assign(g=lambda d: d.node.map(key), e=lambda d: d.y - d.yhat)
    s = d.groupby(["g", "method"], sort=False)[["e", "y"]].sum()
    return (s.e / s.y).unstack()[METHODS]


def wins(f, S, h, ref="Базовый"):
    """На скольких началах метод точнее `ref` по WAPE (шаги 1..h) — по группам узлов."""
    d = (f[f.step <= h].dropna(subset=["y"])
         .assign(g=lambda d: d.node.map(node_group(S)), ae=lambda d: (d.y - d.yhat).abs()))
    s = d.groupby(["g", "method", "origin"])[["ae", "y"]].sum()
    w = (s.ae / s.y).unstack("method")
    diff = w.drop(columns=ref).sub(w[ref], axis=0)
    return diff.lt(-1e-12).groupby(level="g").sum()[[m for m in METHODS if m != ref]]


# ---------- графики ----------

MCOLORS = {"Базовый": "C1", "BU": "C0", "TD": "C4", "OLS": "C2", "WLS": "C8", "MinT": "C3"}
BASE_STYLE = {"Базовый": dict(ls="--", zorder=5)}  # базовый пунктиром поверх: BU/TD часто с ним совпадают


def plot_hierarchy(Y, S, ylabel="шт. в рабочий день"):
    """Каждый агрегированный узел: его потомки слоями и сам узел пунктиром — видно, что сумма сходится."""
    kids = children(S)
    fig, axes = plt.subplots(2, 2, figsize=(16, 8), sharex=True)
    for ax, (node, ch) in zip(axes.flat, kids.items()):
        ax.stackplot(Y.index, Y[ch].T.to_numpy(), labels=ch, alpha=0.8)
        ax.plot(Y.index, Y[node], color="black", ls="--", lw=1.5, label=f"{node} (узел)")
        ax.set(title=f"{node} = сумма потомков", ylabel=ylabel)
        ax.legend(loc="upper left", fontsize=8, ncol=2)
    for ax in axes[-1]:
        ax.set_xlabel("неделя")
    fig.tight_layout()
    return fig


def plot_reconciled(Y, f, origin, nodes, methods=("Базовый", "BU", "MinT"), history=20,
                    ylabel="шт. в рабочий день"):
    """Факт и прогнозы до/после согласования от одного начала для выбранных узлов."""
    fig, axes = plt.subplots(int(np.ceil(len(nodes) / 2)), 2, figsize=(16, 3.8 * np.ceil(len(nodes) / 2)))
    o = Y.index.get_loc(origin)
    for ax, node in zip(axes.flat, nodes):
        hist = Y[node].iloc[max(0, o - history):]
        ax.plot(hist.index, hist.values, color="black", lw=1, marker=".", label="факт")
        ax.axvline(origin, color="grey", ls="--", lw=1, label="начало прогноза")
        for m in methods:
            d = f[(f.origin == origin) & (f.node == node) & (f.method == m)]
            ax.plot(d.date, d.yhat, lw=2, color=MCOLORS[m], label=m, **BASE_STYLE.get(m, {}))
        ax.set(title=node, xlabel="неделя", ylabel=ylabel)
        ax.legend(loc="upper left", ncol=3, fontsize=8)
    fig.tight_layout()
    return fig


def plot_level_metrics(mt, metric="WAPE", methods=METHODS, title=""):
    """Метрика по горизонтам: по графику на группу узлов, линия на метод."""
    groups = [g for g in GROUPS if g in set(mt.level)]
    fig, axes = plt.subplots(1, len(groups), figsize=(4.6 * len(groups), 4))
    for ax, lv in zip(axes, groups):
        d = mt[mt.level == lv]
        for m in methods:
            x = d[d.method == m]
            ax.plot(x.h.astype(str), x[metric], marker="o", color=MCOLORS[m], label=m, **BASE_STYLE.get(m, {}))
        ax.set(title=f"{title}{lv}: {metric}", xlabel="горизонт, недель", ylabel=metric)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    # самопроверка: всего = A + B; несогласованные прогнозы 10 ≠ 4 + 5
    S = np.array([[1.0, 1], [1, 0], [0, 1]])
    y = np.array([[10.0, 4, 5]])
    assert np.allclose(reconcile(y, S, "BU"), [[9, 4, 5]])
    for m in ("OLS", "WLS"):
        r = reconcile(y, S, m)
        assert np.isclose(r[0, 0], r[0, 1] + r[0, 2]), m
    assert np.allclose(reconcile(y, S, "OLS"), [[29 / 3, 13 / 3, 16 / 3]])  # разрыв 1 делится поровну на 3 узла
    assert np.allclose(reconcile(y, S, "TD", hist=np.array([[10.0, 6, 4]])), [[10, 6, 4]])  # доли 0.6 / 0.4
    print("ok")
