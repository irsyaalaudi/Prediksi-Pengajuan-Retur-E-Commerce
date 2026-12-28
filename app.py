import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Pengajuan Retur E-Commerce",
    page_icon="📦",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    model = joblib.load("best_model_rf.joblib")
    meta = joblib.load("model_meta.joblib")
    return model, meta

model, meta = load_artifacts()

st.title("Prediksi Pengajuan Retur Pesanan E-Commerce")
st.markdown(
    "Aplikasi ini menggunakan model **Random Forest (Tuned)** dalam `Pipeline` scikit-learn "
    "untuk memprediksi apakah suatu pesanan berpotensi diajukan retur (`return_requested`)."
)

st.divider()

with st.form("prediction_form"):
    st.subheader("Input Data Pesanan")
    col1, col2, col3 = st.columns(3)

    input_data = {}

    # Input fitur numerik
    num_features = meta["num_features"]
    for idx, col in enumerate(num_features):
        target_col = [col1, col2, col3][idx % 3]
        label = col.replace("_", " ").title()
        default_val = meta["num_defaults"][col]
        min_val = meta["num_mins"][col]
        max_val = meta["num_maxs"][col]

        with target_col:
            input_data[col] = st.number_input(
                label=label,
                min_value=float(min_val),
                max_value=float(max_val),
                value=float(default_val),
                step=0.1 if "kg" in col or "km" in col or "hours" in col or "spend" in col or "pct" in col else 1.0
            )

    # Input fitur kategorikal
    cat_features = meta["cat_features"]
    for idx, col in enumerate(cat_features):
        target_col = [col1, col2, col3][(idx + len(num_features)) % 3]
        label = col.replace("_", " ").title()
        options = meta["cat_options"][col]

        with target_col:
            input_data[col] = st.selectbox(label=label, options=options)

    submitted = st.form_submit_button("Prediksi Retur", use_container_width=True)

if submitted:
    df_input = pd.DataFrame([input_data])

    # Terapkan clipping IQR warehouse_processing_hours sesuai data latih
    if "warehouse_processing_hours" in df_input.columns:
        df_input["warehouse_processing_hours"] = df_input["warehouse_processing_hours"].clip(
            upper=meta["upper_wph"]
        )

    pred = int(model.predict(df_input)[0])
    proba = model.predict_proba(df_input)[0]
    prob_no_return = float(proba[0])
    prob_return = float(proba[1])

    st.divider()
    st.subheader("Hasil Prediksi")

    res_col1, res_col2 = st.columns([1, 1])
    with res_col1:
        if pred == 1:
            st.error("**Berpotensi DIAJUKAN RETUR (Kelas 1)**")
            st.write("Pesanan ini memiliki indikasi kuat untuk diretur oleh pelanggan. Disarankan untuk memeriksa kualitas barang/pengiriman atau menghubungi pelanggan lebih awal.")
        else:
            st.success("**Berpotensi TIDAK RETUR (Kelas 0)**")
            st.write("Pesanan ini diprediksi berjalan lancar tanpa pengajuan retur.")

    with res_col2:
        import altair as alt

        st.metric("Probabilitas Retur", f"{prob_return * 100:.2f}%")
        st.progress(prob_return)

        chart_df = pd.DataFrame({
            "Kelas": ["Retur (1)", "Tidak Retur (0)"],
            "Probabilitas": [prob_return, prob_no_return]
        })

        chart = (
            alt.Chart(chart_df)
            .mark_bar(color="#83c9ff")
            .encode(
                x=alt.X("Kelas:N", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Probabilitas:Q", title=None, scale=alt.Scale(domain=[0, 1]))
            )
            .properties(height=280)
        )

        st.altair_chart(chart, use_container_width=True)