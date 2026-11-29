"""
MASTER STREAMLIT APP - KELOMPOK 1
Menggabungkan fitur dari:
main.py, chart.py, controlflow.py, dataview.py,
form.py, layout.py, dan media.py.

Jalankan:
    streamlit run master.py

Letakkan winequality-red.csv dan winequality-white.csv
di folder yang sama dengan file master.py.
"""

from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np

# Library visualisasi tambahan
try:
    import altair as alt
except ImportError:
    alt = None

try:
    import plotly.express as px
except ImportError:
    px = None

try:
    from PIL import Image
except ImportError:
    Image = None


# =========================================================
# KONFIGURASI APLIKASI (cukup satu kali dalam aplikasi)
# =========================================================
st.set_page_config(
    page_title="Master Streamlit - Kelompok 1",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent


# =========================================================
# LOAD DAN PERSIAPAN DATASET
# =========================================================
@st.cache_data
def load_default_data():
    red_path = BASE_DIR / "winequality-red.csv"
    white_path = BASE_DIR / "winequality-white.csv"

    if not red_path.exists() or not white_path.exists():
        missing = []
        if not red_path.exists():
            missing.append("winequality-red.csv")
        if not white_path.exists():
            missing.append("winequality-white.csv")
        raise FileNotFoundError(
            "Dataset tidak ditemukan: " + ", ".join(missing)
            + ". Letakkan kedua file CSV di folder yang sama dengan master.py."
        )

    red = pd.read_csv(red_path, sep=None, engine="python")
    white = pd.read_csv(white_path, sep=None, engine="python")
    red["jenis"] = "Red Wine"
    white["jenis"] = "White Wine"
    return pd.concat([red, white], ignore_index=True)


def normalize_dataset(frame):
    """Menyeragamkan kolom jenis untuk dataset default maupun unggahan."""
    data = frame.copy()
    if "jenis" not in data.columns:
        if "jenis_wine" in data.columns:
            data["jenis"] = data["jenis_wine"].replace(
                {"Red": "Red Wine", "White": "White Wine"}
            )
        else:
            data["jenis"] = "Dataset Kustom"
    if "jenis_wine" not in data.columns:
        data["jenis_wine"] = data["jenis"].replace(
            {"Red Wine": "Red", "White Wine": "White"}
        )
    return data


try:
    default_df = normalize_dataset(load_default_data())
    dataset_error = None
except Exception as exc:
    default_df = pd.DataFrame()
    dataset_error = str(exc)


def has_columns(data, columns):
    return all(column in data.columns for column in columns)


def safe_mean(data, column):
    return float(data[column].mean()) if column in data.columns and not data.empty else 0.0


def convert_df_to_csv(data):
    return data.to_csv(index=False).encode("utf-8")


# =========================================================
# SIDEBAR NAVIGASI DAN IDENTITAS
# =========================================================
st.sidebar.title("🍷 Master Streamlit")
st.sidebar.caption("Aplikasi gabungan materi Streamlit - Kelompok 1")
page = st.sidebar.radio(
    "Navigasi Materi",
    [
        "🏠 Beranda",
        "📈 Visualisasi Grafik",
        "📋 Data & Metadata",
        "🎛️ Form & Widget",
        "🔀 Control Flow",
        "🎬 Media",
    ],
)

st.sidebar.divider()
st.sidebar.markdown("**Anggota Kelompok 1**")
st.sidebar.write("1. Faliza Khairunnisa - 241011400413")
st.sidebar.write("2. Muhammad Reza Alfian - 241011401720")
st.sidebar.write("3. Rizki Novendra - 241011402562")


# =========================================================
# BERANDA - DARI main.py
# =========================================================
if page == "🏠 Beranda":
    st.title("🍷 Prediksi dan Analisis Kualitas Wine")
    st.subheader("Aplikasi Pembelajaran Streamlit - Kelompok 1")
    st.write(
        "Aplikasi ini menggabungkan seluruh implementasi materi Streamlit "
        "dalam satu file master dengan navigasi sidebar."
    )

    if dataset_error:
        st.error(dataset_error)
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Sampel", f"{len(default_df):,}")
        c2.metric("Jumlah Kolom", len(default_df.columns))
        c3.metric("Jenis Dataset", "Red & White")

        st.markdown("### Materi yang tersedia")
        st.markdown(
            """
            - **Visualisasi Grafik:** Line, Area, Bar, Altair, Vega-Lite,
              Plotly, dan peta simulasi.
            - **Data & Metadata:** Metrik statistik, dataframe interaktif,
              tabel statis, dan JSON.
            - **Form & Widget:** Upload CSV, filter, input, editor data,
              download CSV, tombol aksi, dan kamera.
            - **Control Flow:** `st.stop()`, `st.form()`,
              `st.form_submit_button()`, dan `st.rerun()`.
            - **Media:** Menampilkan gambar, audio, dan video.
            """
        )
        st.subheader("Pratinjau Dataset")
        st.dataframe(default_df.head(10), use_container_width=True)

    st.info("Pilih salah satu materi melalui menu navigasi di sebelah kiri.")


# =========================================================
# VISUALISASI GRAFIK - DARI chart.py
# =========================================================
elif page == "📈 Visualisasi Grafik":
    st.title("📊 Dashboard Visualisasi Wine Quality")
    st.write("Implementasi berbagai jenis grafik menggunakan dataset Wine Quality.")

    if dataset_error:
        st.error(dataset_error)
        st.stop()

    df = default_df.copy()
    if not has_columns(df, ["quality", "alcohol", "pH"]):
        st.error("Dataset harus memiliki kolom quality, alcohol, dan pH.")
        st.stop()

    # Data persiapan grafik
    line_data = df.groupby("quality")[["alcohol", "pH"]].mean()
    area_cols = [c for c in ["fixed acidity", "volatile acidity"] if c in df.columns]
    area_data = df.groupby("quality")[area_cols].mean() if area_cols else pd.DataFrame()
    bar_data = pd.crosstab(df["quality"], df["jenis"])

    chart_tabs = st.tabs([
        "📚 Tampilkan Semua", "📈 Line", "🌊 Area", "📊 Bar",
        "✨ Altair", "🌐 Vega-Lite", "📉 Plotly", "🗺️ Map"
    ])

    with chart_tabs[0]:
        st.subheader("Seluruh Visualisasi")
        st.markdown("### 1. Line Chart")
        st.line_chart(line_data)
        if not area_data.empty:
            st.markdown("### 2. Area Chart")
            st.area_chart(area_data)
        st.markdown("### 3. Bar Chart")
        st.bar_chart(bar_data)

        sample = df.sample(n=min(500, len(df)), random_state=42)
        if alt is not None:
            st.markdown("### 4. Altair Chart")
            alt_chart = (
                alt.Chart(sample)
                .mark_circle(size=60)
                .encode(
                    x="alcohol:Q",
                    y="volatile acidity:Q" if "volatile acidity" in sample.columns else "pH:Q",
                    color="jenis:N",
                    tooltip=[c for c in ["alcohol", "volatile acidity", "quality", "jenis"] if c in sample.columns],
                )
                .interactive()
            )
            st.altair_chart(alt_chart, use_container_width=True)
        else:
            st.warning("Altair belum terpasang. Jalankan: pip install altair")

        st.markdown("### 5. Vega-Lite Chart")
        vega_y = "alcohol" if "alcohol" in sample.columns else "quality"
        vega_spec = {
            "mark": "point",
            "encoding": {
                "x": {"field": "pH", "type": "quantitative"},
                "y": {"field": vega_y, "type": "quantitative"},
                "color": {"field": "jenis", "type": "nominal"},
            },
        }
        st.vega_lite_chart(sample, vega_spec, use_container_width=True)

        if px is not None and has_columns(df, ["residual sugar", "alcohol", "quality", "density"]):
            st.markdown("### 6. Plotly Chart")
            fig = px.scatter(
                sample, x="residual sugar", y="alcohol", color="quality",
                size="density", hover_name="jenis",
                title="Sebaran Residual Sugar vs Alkohol berdasarkan Kualitas",
            )
            st.plotly_chart(fig, use_container_width=True)
        elif px is None:
            st.warning("Plotly belum terpasang. Jalankan: pip install plotly")

        st.markdown("### 7. Peta")
        np.random.seed(42)
        map_data = pd.DataFrame(
            np.random.randn(100, 2) / [50, 50] + [-6.39, 106.81],
            columns=["lat", "lon"],
        )
        st.info(
            "Dataset Wine Quality tidak memiliki koordinat GPS. "
            "Titik pada peta ini adalah koordinat simulasi di sekitar Depok/Jakarta."
        )
        st.map(map_data)

    with chart_tabs[1]:
        st.subheader("Line Chart (`st.line_chart`)")
        st.write("Tren rata-rata kadar alkohol dan pH berdasarkan skor kualitas wine.")
        st.line_chart(line_data)

    with chart_tabs[2]:
        st.subheader("Area Chart (`st.area_chart`)")
        if not area_data.empty:
            st.write("Komponen fixed acidity dan volatile acidity berdasarkan kualitas.")
            st.area_chart(area_data)
        else:
            st.warning("Kolom acidity tidak tersedia pada dataset.")

    with chart_tabs[3]:
        st.subheader("Bar Chart (`st.bar_chart`)")
        st.write("Perbandingan jumlah Red Wine dan White Wine pada setiap skor kualitas.")
        st.bar_chart(bar_data)

    with chart_tabs[4]:
        st.subheader("Altair (`st.altair_chart`)")
        if alt is None:
            st.warning("Altair belum terpasang. Jalankan: pip install altair")
        elif "volatile acidity" not in df.columns:
            st.warning("Kolom volatile acidity tidak tersedia.")
        else:
            sample = df.sample(n=min(500, len(df)), random_state=42)
            chart = alt.Chart(sample).mark_circle(size=60).encode(
                x="alcohol:Q", y="volatile acidity:Q", color="jenis:N",
                tooltip=["alcohol:Q", "volatile acidity:Q", "quality:Q", "jenis:N"],
            ).interactive()
            st.altair_chart(chart, use_container_width=True)

    with chart_tabs[5]:
        st.subheader("Vega-Lite (`st.vega_lite_chart`)")
        sample = df.sample(n=min(300, len(df)), random_state=42)
        spec = {
            "mark": "point",
            "encoding": {
                "x": {"field": "pH", "type": "quantitative"},
                "y": {"field": "alcohol", "type": "quantitative"},
                "color": {"field": "jenis", "type": "nominal"},
            },
        }
        st.vega_lite_chart(sample, spec, use_container_width=True)

    with chart_tabs[6]:
        st.subheader("Plotly (`st.plotly_chart`)")
        if px is None:
            st.warning("Plotly belum terpasang. Jalankan: pip install plotly")
        elif has_columns(df, ["residual sugar", "alcohol", "quality", "density"]):
            sample = df.sample(n=min(500, len(df)), random_state=42)
            fig = px.scatter(
                sample, x="residual sugar", y="alcohol", color="quality",
                size="density", hover_name="jenis",
                title="Sebaran Residual Sugar vs Alkohol berdasarkan Kualitas",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Kolom yang diperlukan untuk grafik Plotly tidak lengkap.")

    with chart_tabs[7]:
        st.subheader("Peta Geografis (`st.map`)")
        np.random.seed(42)
        map_data = pd.DataFrame(
            np.random.randn(100, 2) / [50, 50] + [-6.39, 106.81],
            columns=["lat", "lon"],
        )
        st.info("Koordinat berikut merupakan data simulasi di sekitar Depok/Jakarta, bukan lokasi sampel wine.")
        st.map(map_data)


# =========================================================
# DATA VIEW DAN LAYOUT - DARI dataview.py & layout.py
# =========================================================
elif page == "📋 Data & Metadata":
    st.title("🍷 Analisis Data & Metadata Wine Quality")
    st.write("Menggabungkan `st.metric`, `st.dataframe`, `st.table`, dan `st.json`.")

    if dataset_error:
        st.error(dataset_error)
        st.stop()

    df = default_df.copy()
    pilihan = st.sidebar.selectbox(
        "Filter Jenis Wine",
        ["Semua", "Red Wine", "White Wine"],
        key="data_type_filter",
    )
    if pilihan == "Red Wine":
        filtered = df[df["jenis"] == "Red Wine"]
    elif pilihan == "White Wine":
        filtered = df[df["jenis"] == "White Wine"]
    else:
        filtered = df

    st.subheader("📊 Ringkasan Statistik Utama")
    cols = st.columns(4)
    cols[0].metric("Total Baris Data", f"{len(filtered):,} baris")
    if "alcohol" in filtered.columns:
        cols[1].metric("Rata-rata Alkohol", f"{safe_mean(filtered, 'alcohol'):.2f} %")
    if "pH" in filtered.columns:
        cols[2].metric("Rata-rata pH", f"{safe_mean(filtered, 'pH'):.2f}")
    if "quality" in filtered.columns:
        cols[3].metric("Rata-rata Kualitas", f"{safe_mean(filtered, 'quality'):.2f} / 9")

    st.divider()
    st.subheader("📋 Dataframe Interaktif (`st.dataframe`)")
    st.caption("Klik kepala kolom untuk mengurutkan data.")
    st.dataframe(filtered, use_container_width=True)

    with st.expander("Lihat Tabel Statis (`st.table`)"):
        st.write("Contoh lima baris pertama dalam tabel statis.")
        st.table(filtered.head(5))

    st.divider()
    st.subheader("📄 Metadata Dataset (`st.json`)")
    metadata = {
        "Informasi_Dataset": {
            "Filter_Aktif": pilihan,
            "Total_Baris_Terfilter": int(filtered.shape[0]),
            "Total_Kolom": int(filtered.shape[1]),
            "Daftar_Fitur": list(filtered.columns),
        },
        "Statistik_Ringkas": {},
        "Konfigurasi_Model_ML": {
            "Algoritma": "Random Forest Classifier",
            "Test_Size": 0.2,
            "Random_State": 42,
            "Status_Model": "Siap Dilatih",
        },
    }
    for col in ["alcohol", "pH"]:
        if col in filtered.columns:
            metadata["Statistik_Ringkas"][f"Rata_{col}"] = float(filtered[col].mean())
    if "quality" in filtered.columns and not filtered.empty:
        metadata["Statistik_Ringkas"]["Kualitas_Maksimum"] = int(filtered["quality"].max())
        metadata["Statistik_Ringkas"]["Kualitas_Minimum"] = int(filtered["quality"].min())
    st.json(metadata)


# =========================================================
# FORM DAN WIDGET - DARI form.py
# =========================================================
elif page == "🎛️ Form & Widget":
    st.title("🎛️ Implementasi Input Form & Widget Streamlit")
    st.write("Upload dataset, filter parameter, input evaluator, edit data, unduh CSV, dan kamera.")

    if dataset_error:
        st.error(dataset_error)
        st.stop()

    uploaded = st.sidebar.file_uploader(
        "Upload Dataset Kustom (CSV)",
        type=["csv"],
        accept_multiple_files=False,
        key="custom_dataset_upload",
    )

    if uploaded is not None:
        try:
            working_df = normalize_dataset(pd.read_csv(uploaded, sep=None, engine="python"))
            st.sidebar.success("Dataset kustom berhasil diunggah.")
        except Exception as exc:
            st.sidebar.error(f"CSV tidak dapat dibaca: {exc}")
            working_df = default_df.copy()
    else:
        working_df = default_df.copy()

    st.sidebar.subheader("Filter Jenis Wine")
    available_types = list(working_df["jenis"].dropna().unique())
    selected_types = st.sidebar.multiselect(
        "Pilih jenis",
        options=available_types,
        default=available_types,
    )
    if "jenis" in working_df.columns:
        working_df = working_df[working_df["jenis"].isin(selected_types)]

    col_main, col_note = st.columns([2, 1])
    with col_main:
        st.subheader("📊 Filter Parameter Kimia Wine")
        if "alcohol" in working_df.columns and not working_df.empty:
            min_alcohol = float(working_df["alcohol"].min())
            max_alcohol = float(working_df["alcohol"].max())
            if min_alcohol < max_alcohol:
                default_low = max(min_alcohol, min(9.0, max_alcohol))
                default_high = max(default_low, min(13.0, max_alcohol))
                alcohol_range = st.slider(
                    "Kadar Alkohol (%)",
                    min_value=min_alcohol,
                    max_value=max_alcohol,
                    value=(default_low, default_high),
                )
                working_df = working_df[
                    working_df["alcohol"].between(alcohol_range[0], alcohol_range[1])
                ]
            else:
                st.caption("Rentang alkohol tidak dapat dibuat karena nilainya seragam.")
        else:
            st.info("Kolom alcohol tidak tersedia atau dataset kosong.")

        ph_category = st.select_slider(
            "Rentang Tingkat Keasaman (pH)",
            options=["Sangat Asam (<3.0)", "Asam Sedang (3.0-3.3)", "Tinggi (>3.3)"],
            value="Asam Sedang (3.0-3.3)",
        )
        st.caption(f"Kategori pH yang dipilih: {ph_category}")

    with col_note:
        st.subheader("📝 Catatan Evaluator")
        evaluator = st.text_input("Nama Sommelier / Analyst:", value="Reza")
        test_date = st.date_input("Tanggal Sesi Pengujian:", value=datetime.now().date())
        show_summary = st.checkbox("Tampilkan Ringkasan Evaluasi", value=True)

    if show_summary:
        st.info(
            f"Sesi Evaluasi oleh: {evaluator} | Tanggal: {test_date} | "
            f"Total Data Terfilter: {len(working_df)} sampel"
        )

    st.divider()
    st.subheader("✏️ Editor Data Interaktif (`st.data_editor`)")
    st.caption("Edit data pada tabel berikut. Contoh dibatasi maksimal 10 baris seperti implementasi awal.")
    edited_df = st.data_editor(
        working_df.head(10).copy(),
        num_rows="dynamic",
        use_container_width=True,
        key="wine_data_editor",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "📥 Download Hasil Edit (CSV)",
            data=convert_df_to_csv(edited_df),
            file_name="wine_quality_edited.csv",
            mime="text/csv",
        )
    with c2:
        if st.button("🔄 Reset / Klik Tombol Aksi"):
            st.success("Tombol berhasil diklik! Ubah filter atau muat ulang halaman untuk mengatur ulang tampilan.")

    st.divider()
    st.subheader("📷 Visual Input: Kamera (`st.camera_input`)")
    st.caption("Gunakan kamera perangkat untuk mengambil foto sampel.")
    photo = st.camera_input("Ambil Foto Sampel Botol / Gelas Wine")
    if photo is not None:
        st.image(photo, caption="Hasil Foto Sampel", use_container_width=True)


# =========================================================
# CONTROL FLOW - DARI controlflow.py
# =========================================================
elif page == "🔀 Control Flow":
    st.title("🔀 Implementasi Control Flow di Streamlit")
    st.write("Contoh penggunaan `st.stop()`, `st.form()`, `st.form_submit_button()`, dan `st.rerun()`.")

    st.sidebar.subheader("🛑 Kontrol Eksekusi")
    emergency_stop = st.sidebar.checkbox(
        "Aktifkan Tombol Darurat (Stop Aplikasi)",
        value=False,
        key="emergency_stop",
    )
    if emergency_stop:
        st.warning("Aplikasi dihentikan sementara melalui perintah `st.stop()`.")
        st.stop()
    st.success("Aplikasi berjalan normal (melewati pemeriksaan `st.stop()`).")

    st.divider()
    st.subheader("📝 Formulir Evaluasi & Prediksi Sampel Wine")
    with st.form("wine_evaluation_form"):
        f1, f2 = st.columns(2)
        with f1:
            analyst = st.text_input("Nama Penguji / Analis", value="Reza")
            wine_type = st.selectbox("Jenis Wine", ["Red Wine", "White Wine"])
            alcohol = st.number_input(
                "Kadar Alkohol (%)", min_value=8.0, max_value=15.0,
                value=10.5, step=0.1,
            )
        with f2:
            ph = st.number_input("Tingkat pH", min_value=2.5, max_value=4.5, value=3.2, step=0.01)
            volatile_acidity = st.number_input(
                "Volatile Acidity", min_value=0.1, max_value=1.5,
                value=0.5, step=0.01,
            )
            notes = st.text_area("Catatan Organoleptik (Opsional)")
        submitted = st.form_submit_button("🚀 Kirim & Analisis Sampel")

    if submitted:
        st.markdown("### 📊 Hasil Analisis Sampel")
        st.info(
            f"**Analis:** {analyst}\n\n"
            f"**Jenis:** {wine_type}\n\n"
            f"**Parameter:** Alkohol = {alcohol}%, pH = {ph}, "
            f"Volatile Acidity = {volatile_acidity}\n\n"
            f"**Catatan:** {notes if notes else 'Tidak ada catatan khusus.'}"
        )
        if alcohol > 11.0:
            st.success("🌟 Prediksi Kualitas: **Tinggi / Excellent** (berdasarkan aturan sederhana kadar alkohol).")
        else:
            st.warning("⚖️ Prediksi Kualitas: **Standar / Moderate** (berdasarkan aturan sederhana kadar alkohol).")

    st.divider()
    st.subheader("🔄 Kontrol Eksekusi Ulang (`st.rerun`)")
    st.write("Tombol berikut memicu eksekusi ulang aplikasi secara manual.")
    if st.button("🔄 Segarkan / Rerun Aplikasi"):
        st.rerun()


# =========================================================
# MEDIA - DARI media.py
# =========================================================
elif page == "🎬 Media":
    st.title("🎬 Implementasi Menampilkan Media di Streamlit")
    st.write("Contoh menampilkan gambar (`st.image`), audio (`st.audio`), dan video (`st.video`).")

    st.subheader("1. Menampilkan Gambar (`st.image`)")
    image_path = BASE_DIR / "bimbingan.jpg"
    if Image is not None and image_path.exists():
        image = Image.open(image_path)
        st.image(image, caption="Dokumentasi Pengujian / Sampel Wine", use_container_width=True)
    else:
        st.info(
            "File bimbingan.jpg belum tersedia di folder aplikasi. "
            "Tambahkan file tersebut untuk menampilkan dokumentasi gambar."
        )

    st.divider()
    st.subheader("2. Pemutar Audio & Video")
    media1, media2 = st.columns(2)

    with media1:
        st.markdown("#### 🎵 Pemutar Audio (`st.audio`)")
        st.caption("Mendukung file .mp3 atau .wav.")
        audio_path = BASE_DIR / "audio" / "baby.mp3"
        if audio_path.exists():
            st.audio(str(audio_path))
        else:
            st.info("File audio/baby.mp3 belum tersedia. Letakkan file audio di folder audio.")

    with media2:
        st.markdown("#### 🎥 Pemutar Video (`st.video`)")
        st.caption("Mendukung file .mp4.")
        video_path = BASE_DIR / "audio" / "baby.mp4"
        if video_path.exists():
            st.video(str(video_path))
        else:
            st.info("File audio/baby.mp4 belum tersedia. Letakkan file video di folder audio.")


# =========================================================
# FOOTER GLOBAL
# =========================================================
st.divider()
st.caption(
    "Master Dashboard Wine Quality | Kelompok 1 | "
    "Streamlit, Pandas, NumPy, Altair, Plotly"
)
