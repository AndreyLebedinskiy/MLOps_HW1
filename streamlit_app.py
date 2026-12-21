import numpy as np
import pandas as pd
import streamlit as st


def load_predictions(label, key):
    uploaded = st.file_uploader(f"{label} выборка", type="csv", key=f"{key}_file")
    if uploaded is None:
        return None

    try:
        table = pd.read_csv(uploaded)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
        st.error(f"{label} выборка: не удалось прочитать CSV.")
        return None

    if table.empty:
        st.error(f"{label} выборка: в файле нет строк.")
        return None

    expected_columns = ("price_gbp", "prediction", "predicted_price")
    default_column = next((name for name in expected_columns if name in table.columns), None)
    default = 0 if len(table.columns) == 1 else None
    if default_column is not None:
        default = table.columns.get_loc(default_column)
    column = st.selectbox("Столбец с прогнозом", table.columns, index=default, key=f"{key}_column")
    if column is None:
        return None

    values = pd.to_numeric(table[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    prices = values[np.isfinite(values)]
    if not len(prices):
        st.error(f"{label} выборка: в столбце нет числовых прогнозов.")
        return None

    skipped = len(values) - len(prices)
    if skipped:
        st.warning(f"{label} выборка: пропущено строк без числового прогноза — {skipped}.")
    return prices


st.set_page_config(page_title="Прогнозы цен Airbnb", layout="wide")
st.title("Прогнозы цен Airbnb")
st.caption("Сравниваем цены в фунтах по двум CSV с прогнозами.")

left, right = st.columns(2)
with left:
    baseline = load_predictions("Базовая", "baseline")
with right:
    current = load_predictions("Новая", "current")

if baseline is None or current is None:
    st.info("Загружаем обе выборки и выбираем столбцы с прогнозами.")
    st.stop()

samples = {"Базовая": baseline, "Новая": current}
summary = pd.DataFrame([
    {
        "Выборка": name,
        "Объектов": len(prices),
        "Средняя, GBP": prices.mean(),
        "Медиана, GBP": np.median(prices),
        "P10, GBP": np.percentile(prices, 10),
        "P90, GBP": np.percentile(prices, 90),
    }
    for name, prices in samples.items()
])
st.subheader("Сводка по выборкам")
st.dataframe(summary.round(2), hide_index=True)

edges = np.histogram_bin_edges(np.concatenate([baseline, current]), bins=20)
bin_centers = edges[:-1] + np.diff(edges) / 2
histogram = pd.DataFrame({"Середина интервала, GBP": bin_centers})
for name, prices in samples.items():
    counts, _ = np.histogram(prices, bins=edges)
    histogram[name] = counts / len(prices) * 100

st.subheader("Распределение прогнозов")
st.caption("Доля объектов в каждом ценовом интервале. Границы интервалов общие для двух выборок.")
st.bar_chart(
    histogram, x="Середина интервала, GBP", y=list(samples), y_label="Доля объектов, %",
    sort=False, stack=False,
)

percentiles = np.arange(0, 101, 5)
quantiles = pd.DataFrame({"Перцентиль": percentiles})
for name, prices in samples.items():
    quantiles[name] = np.percentile(prices, percentiles)

st.subheader("Цены по перцентилям")
st.caption("Например, P50 — медианная цена, P90 — цена, ниже или на уровне которой лежат примерно 90% прогнозов.")
st.line_chart(quantiles, x="Перцентиль", y=list(samples), y_label="Цена, GBP")
