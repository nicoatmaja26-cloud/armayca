"""
Dashboard Exploratory Data Analysis (EDA) dan Visualisasi Data Interaktif
UAS Sains Data - Program Studi S1 Matematika, FMIPA Universitas Sumatera Utara

Aplikasi bersifat generik: dataset CSV/Excel apa pun yang memiliki variabel numerik
dan kategorik dapat dibaca tanpa mengubah kode. Pilihan variabel pada setiap menu
dibentuk otomatis dari dataset yang sedang aktif.

Cara menjalankan:
    pip install -r requirements.txt
    streamlit run app.py
"""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ----------------------------------------------------------------------------
# IDENTITAS MAHASISWA  (ubah dua baris berikut sebelum dikumpulkan)
# ----------------------------------------------------------------------------
NAMA_MAHASISWA = "Armayca Firda Sari Tambunan"
NIM_MAHASISWA = "260803087"

APP_TITLE = "Dashboard EDA dan Visualisasi Data Interaktif"
APP_DESC = (
    "Aplikasi ini bertujuan mengubah data mentah menjadi informasi melalui statistika "
    "deskriptif, penyaringan data, visualisasi interaktif, analisis korelasi Pearson, dan "
    "interpretasi otomatis. Unggah dataset CSV atau Excel milik Anda, atau gunakan dataset "
    "contoh (data simulasi transaksi kedai kopi) yang dimuat secara bawaan."
)

BASE_DIR = Path(__file__).resolve().parent
MAX_FILTER_CATEGORIES = 30      # variabel dengan kategori lebih banyak tidak dijadikan filter
NO_GROUP = "(Tanpa pengelompokan)"

DEFAULT_DICTIONARY = {
    "ID_Transaksi": "Kode unik transaksi (identitas, tidak dianalisis).",
    "Tanggal": "Tanggal transaksi (1 Agustus - 31 Oktober 2026).",
    "Jenis_Kelamin": "Jenis kelamin pelanggan (Laki-laki / Perempuan).",
    "Kategori_Produk": "Kelompok produk utama (Kopi, Non-Kopi, Makanan, Snack).",
    "Metode_Pembayaran": "Cara pembayaran (QRIS, Tunai, Debit, Kredit).",
    "Jumlah_Item": "Banyaknya item dalam satu transaksi.",
    "Harga_Satuan": "Harga rata-rata per item (rupiah).",
    "Total_Bayar": "Total pembayaran transaksi (rupiah).",
    "Durasi_Layanan_Menit": "Lama pelayanan pelanggan (menit).",
    "Rating_Kepuasan": "Penilaian kepuasan pelanggan (skala 1-5).",
    "Jam_Transaksi": "Jam transaksi (format 24 jam).",
    "Status_Pelanggan": "Pelanggan Baru atau Pelanggan Tetap.",
}

px.defaults.color_discrete_sequence = px.colors.qualitative.Safe

st.set_page_config(page_title=APP_TITLE, page_icon="📊", layout="wide")


# ----------------------------------------------------------------------------
# Fungsi bantu tampilan (kompatibel dengan berbagai versi Streamlit)
# ----------------------------------------------------------------------------
def show_chart(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def show_table(df, **kwargs):
    try:
        st.dataframe(df, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kwargs)


# ----------------------------------------------------------------------------
# Pembacaan dan pengenalan tipe data
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def read_file_bytes(name: str, content: bytes, sheet=None) -> pd.DataFrame:
    """Membaca CSV/XLSX dari bytes. Pemisah CSV dideteksi otomatis."""
    lower = name.lower()
    if lower.endswith(".csv"):
        last_err = None
        for enc in ("utf-8-sig", "latin-1"):
            try:
                return pd.read_csv(io.BytesIO(content), sep=None, engine="python", encoding=enc)
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        raise last_err
    return pd.read_excel(io.BytesIO(content), sheet_name=sheet if sheet is not None else 0)


@st.cache_data(show_spinner=False)
def excel_sheet_names(content: bytes):
    return pd.ExcelFile(io.BytesIO(content)).sheet_names


@st.cache_data(show_spinner=False)
def load_default() -> pd.DataFrame:
    csv_path, xlsx_path = BASE_DIR / "dataset.csv", BASE_DIR / "dataset.xlsx"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    if xlsx_path.exists():
        return pd.read_excel(xlsx_path)
    raise FileNotFoundError("dataset.csv / dataset.xlsx tidak ditemukan.")


def is_num(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Merapikan nama kolom dan mengonversi kolom teks yang sebenarnya angka/tanggal."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all").reset_index(drop=True)
    for c in df.columns:
        s = df[c]
        if is_num(s) or pd.api.types.is_bool_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        non_null = s.dropna()
        if non_null.empty:
            continue
        # teks berisi angka -> numerik (mis. "12,5" atau "1500")
        conv = pd.to_numeric(non_null.astype(str).str.strip().str.replace(",", ".", regex=False),
                             errors="coerce")
        if conv.notna().mean() >= 0.95:
            df[c] = pd.to_numeric(s.astype(str).str.strip().str.replace(",", ".", regex=False),
                                  errors="coerce")
            continue
        # teks berisi tanggal -> datetime
        sample = non_null.astype(str).head(200)
        if sample.str.contains(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}", regex=True).mean() >= 0.9:
            parsed = pd.to_datetime(s, errors="coerce")
            if parsed.notna().sum() >= 0.9 * len(non_null):
                df[c] = parsed
    return df


def looks_like_id(name: str, s: pd.Series) -> bool:
    n = s.notna().sum()
    if n == 0:
        return False
    name_l = name.lower()
    name_hint = (name_l in {"id", "no", "nomor", "kode", "index", "unnamed: 0"}
                 or name_l.startswith("id_") or name_l.endswith("_id") or name_l.startswith("id ")
                 or name_l.endswith(" id") or "nomor_" in name_l or "kode_" in name_l)
    unique_ratio = s.nunique(dropna=True) / n
    if is_num(s):
        if not pd.api.types.is_integer_dtype(s) and not (s.dropna() % 1 == 0).all():
            return False
        return (name_hint and unique_ratio > 0.9) or (unique_ratio == 1 and s.dropna().is_monotonic_increasing)
    return unique_ratio > 0.95 and (name_hint or s.nunique() > MAX_FILTER_CATEGORIES)


def classify_columns(df: pd.DataFrame):
    id_cols, num_cols, cat_cols, date_cols, other_cols = [], [], [], [], []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            date_cols.append(c)
        elif looks_like_id(c, s):
            id_cols.append(c)
        elif is_num(s):
            num_cols.append(c)
        elif s.nunique(dropna=True) <= MAX_FILTER_CATEGORIES:
            cat_cols.append(c)
        else:
            other_cols.append(c)
    return id_cols, num_cols, cat_cols, date_cols, other_cols


# ----------------------------------------------------------------------------
# Perhitungan statistik
# ----------------------------------------------------------------------------
def descriptive_table(df: pd.DataFrame, cols) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = df[c].dropna()
        if s.empty:
            continue
        modes = s.mode()
        mode_txt = ", ".join(f"{m:g}" for m in modes.tolist()[:3])
        if len(modes) > 3:
            mode_txt += ", ..."
        rows.append({
            "Variabel": c,
            "N": int(s.count()),
            "Mean": s.mean(),
            "Median": s.median(),
            "Modus": mode_txt,
            "Varians": s.var(ddof=1),
            "Std. Deviasi": s.std(ddof=1),
            "Minimum": s.min(),
            "Maksimum": s.max(),
        })
    out = pd.DataFrame(rows)
    num_fmt = [c for c in out.columns if c not in ("Variabel", "Modus", "N")]
    if not out.empty:
        out[num_fmt] = out[num_fmt].astype(float).round(4)
    return out


def fmt_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Untuk tampilan/ekspor: kolom tanggal tanpa jam jika seluruh waktunya 00:00:00."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            v = out[c].dropna()
            if (v == v.dt.normalize()).all():
                out[c] = out[c].dt.strftime("%Y-%m-%d")
    return out


def excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Data_Filter")
    return buf.getvalue()


def corr_label(r: float) -> str:
    a = abs(r)
    kekuatan = ("sangat lemah" if a < 0.2 else "lemah" if a < 0.4 else "sedang" if a < 0.6
                else "kuat" if a < 0.8 else "sangat kuat")
    arah = "positif" if r > 0 else "negatif"
    return f"{kekuatan} ({arah})"


def build_interpretation(df, num_cols, cat_cols, corr):
    """Interpretasi otomatis yang mengikuti dataset dan filter aktif."""
    out = {"stat": [], "cat": [], "corr": []}
    for c in num_cols[:12]:
        s = df[c].dropna()
        if len(s) < 3 or s.std() == 0:
            continue
        mean, med, sd = s.mean(), s.median(), s.std()
        cv = sd / abs(mean) * 100 if mean != 0 else np.nan
        skew = s.skew()
        if skew > 0.5:
            bentuk = f"cenderung menjulur ke kanan (skewness = {skew:.2f})"
        elif skew < -0.5:
            bentuk = f"cenderung menjulur ke kiri (skewness = {skew:.2f})"
        else:
            bentuk = f"relatif simetris (skewness = {skew:.2f})"
        if mean > med:
            posisi = "mean lebih besar dari median"
        elif mean < med:
            posisi = "mean lebih kecil dari median"
        else:
            posisi = "mean sama dengan median"
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        out["stat"].append(
            f"**{c}**: mean {mean:,.2f}, median {med:,.2f}, simpangan baku {sd:,.2f}"
            + (f" (koefisien variasi {cv:.1f}%)" if not np.isnan(cv) else "")
            + f". Sebaran {bentuk}; terdapat {n_out} pencilan menurut aturan 1,5 x IQR."
        )
    for c in cat_cols[:6]:
        vc = df[c].value_counts(dropna=True)
        if vc.empty:
            continue
        pct = vc.iloc[0] / vc.sum() * 100
        out["cat"].append(
            f"**{c}**: kategori terbanyak adalah *{vc.index[0]}* ({vc.iloc[0]:,} data, {pct:.1f}%) "
            f"dari {len(vc)} kategori."
        )
    if corr is not None and corr.shape[0] >= 2:
        pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
        pairs = pairs.reindex(pairs.abs().sort_values(ascending=False).index)
        for (a, b), r in pairs.head(3).items():
            out["corr"].append(f"**{a}** dan **{b}**: r = {r:.2f}, hubungan linear {corr_label(r)}.")
    return out


# ----------------------------------------------------------------------------
# Identitas aplikasi
# ----------------------------------------------------------------------------
st.title(f"📊 {APP_TITLE}")
st.markdown(f"**Nama:** {NAMA_MAHASISWA} &nbsp;|&nbsp; **NIM:** {NIM_MAHASISWA} &nbsp;|&nbsp; "
            "**Mata Kuliah:** Sains Data (UAS Ganjil 2026/2027) &nbsp;|&nbsp; "
            "**Prodi:** S1 Matematika, FMIPA USU")
st.write(APP_DESC)
st.divider()

# ----------------------------------------------------------------------------
# Sidebar: upload dataset
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("📁 Upload Dataset")
    uploaded = st.file_uploader("Pilih file Excel (.xlsx) atau CSV (.csv)", type=["csv", "xlsx"],
                                help="Dataset minimal 100 baris, 3 variabel numerik, dan 2 variabel kategorik.")

using_default = uploaded is None
try:
    if using_default:
        raw_input = load_default()
        source_name = "dataset.csv (dataset contoh: data simulasi)"
    else:
        content = uploaded.getvalue()
        sheet = None
        if uploaded.name.lower().endswith(".xlsx"):
            sheets = excel_sheet_names(content)
            if len(sheets) > 1:
                with st.sidebar:
                    sheet = st.selectbox("Pilih sheet", sheets)
        raw_input = read_file_bytes(uploaded.name, content, sheet)
        source_name = uploaded.name
except FileNotFoundError:
    st.warning("Dataset contoh tidak ditemukan. Silakan unggah file CSV atau Excel.")
    st.stop()
except Exception as exc:  # noqa: BLE001
    st.error("❌ File tidak dapat dibaca. Pastikan file berformat .csv atau .xlsx yang valid "
             f"dan tidak rusak.\n\nDetail teknis: {exc}")
    st.stop()

if raw_input is None or raw_input.dropna(how="all").empty:
    st.error("❌ Dataset kosong. Unggah dataset yang memiliki baris pengamatan.")
    st.stop()

raw = prepare(raw_input)
if raw.columns.duplicated().any():
    dup = raw.columns[raw.columns.duplicated()].tolist()
    st.error(f"❌ Terdapat nama kolom yang duplikat: {dup}. Perbaiki nama kolom pada dataset.")
    st.stop()

id_cols, num_cols, cat_cols, date_cols, other_cols = classify_columns(raw)

# Validasi ketentuan minimal dataset (peringatan, bukan penghentian)
warns = []
if len(raw) < 100:
    warns.append(f"jumlah baris hanya {len(raw)} (disarankan minimal 100)")
if raw.shape[1] < 5:
    warns.append(f"jumlah variabel hanya {raw.shape[1]} (disarankan minimal 5)")
if len(num_cols) < 3:
    warns.append(f"variabel numerik hanya {len(num_cols)} (disarankan minimal 3)")
if len(cat_cols) < 2:
    warns.append(f"variabel kategorik hanya {len(cat_cols)} (disarankan minimal 2)")
if warns:
    st.warning("⚠️ Dataset belum memenuhi ketentuan minimal: " + "; ".join(warns) +
               ". Aplikasi tetap berjalan sebisa mungkin.")

# ----------------------------------------------------------------------------
# Sidebar: filter interaktif
# ----------------------------------------------------------------------------
filtered = raw.copy()
active_filters = []
with st.sidebar:
    st.header("🔎 Filter Data")
    st.caption("Semua tabel, statistik, grafik, korelasi, dan hasil unduhan mengikuti filter ini.")
    if not cat_cols and not date_cols:
        st.info("Tidak ada variabel kategorik/tanggal yang dapat dijadikan filter.")
    for c in cat_cols:
        labels = raw[c].astype("object").where(raw[c].notna(), "(Kosong)").astype(str)
        options = sorted(labels.unique().tolist())
        chosen = st.multiselect(c, options, default=options, key=f"flt_{c}")
        if set(chosen) != set(options):
            active_filters.append(f"{c}: {', '.join(chosen) if chosen else '(tidak ada)'}")
        mask = (filtered[c].astype("object").where(filtered[c].notna(), "(Kosong)").astype(str)
                .isin(chosen))
        filtered = filtered[mask]
    for c in date_cols:
        valid = raw[c].dropna()
        if valid.empty:
            continue
        dmin, dmax = valid.min().date(), valid.max().date()
        if dmin == dmax:
            continue
        rng = st.date_input(f"Rentang {c}", value=(dmin, dmax), min_value=dmin, max_value=dmax,
                            key=f"dt_{c}")
        if isinstance(rng, (tuple, list)) and len(rng) == 2:
            lo, hi = pd.Timestamp(rng[0]), pd.Timestamp(rng[1]) + pd.Timedelta(days=1)
            filtered = filtered[(filtered[c] >= lo) & (filtered[c] < hi)]
            if (rng[0], rng[1]) != (dmin, dmax):
                active_filters.append(f"{c}: {rng[0]} s.d. {rng[1]}")
    st.divider()
    st.metric("Baris setelah filter", f"{len(filtered):,} dari {len(raw):,}")

if filtered.empty:
    st.warning("⚠️ Tidak ada data yang sesuai dengan filter yang dipilih. "
               "Ubah pilihan filter pada sidebar untuk melanjutkan analisis.")
    st.stop()

f_num = [c for c in num_cols if filtered[c].notna().any()]

# ----------------------------------------------------------------------------
# Tab utama
# ----------------------------------------------------------------------------
tab_data, tab_stat, tab_viz, tab_corr, tab_out = st.tabs(
    ["📋 Data", "🧮 Statistika Deskriptif", "📈 Visualisasi", "🔗 Korelasi", "💡 Interpretasi & Export"])

# ---- Tab 1: preview, informasi dataset, missing value -----------------------
with tab_data:
    st.subheader("Data Preview")
    st.caption(f"Sumber data: {source_name}. Tabel menampilkan {len(filtered):,} dari "
               f"{len(raw):,} baris setelah filter.")
    show_table(fmt_dates(filtered), height=300)

    st.subheader("Dataset Information")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Baris", f"{raw.shape[0]:,}")
    c2.metric("Jumlah Kolom", f"{raw.shape[1]:,}")
    c3.metric("Variabel Numerik", len(num_cols))
    c4.metric("Variabel Kategorik", len(cat_cols))

    def role(c):
        return ("Identitas (tidak dianalisis)" if c in id_cols else "Numerik" if c in num_cols
                else "Kategorik" if c in cat_cols else "Tanggal" if c in date_cols else "Teks bebas")

    info = pd.DataFrame({
        "No": range(1, raw.shape[1] + 1),
        "Nama Variabel": raw.columns,
        "Tipe Data": [str(raw[c].dtype) for c in raw.columns],
        "Peran dalam Analisis": [role(c) for c in raw.columns],
        "Jumlah Nilai Unik": [int(raw[c].nunique(dropna=True)) for c in raw.columns],
    })
    show_table(info, hide_index=True, height=min(35 * (len(info) + 1) + 3, 600))

    if using_default:
        with st.expander("Sumber data dan definisi variabel (dataset contoh)"):
            st.markdown(
                "**Sumber:** *data simulasi* yang dibangkitkan untuk keperluan pembelajaran (bukan data "
                "transaksi nyata). Terdiri atas 300 transaksi kedai kopi pada periode "
                "1 Agustus - 31 Oktober 2026.")
            show_table(pd.DataFrame({"Variabel": DEFAULT_DICTIONARY.keys(),
                                     "Definisi": DEFAULT_DICTIONARY.values()}), hide_index=True)

    st.subheader("Missing Value Analysis")
    miss = pd.DataFrame({
        "Variabel": raw.columns,
        "Jumlah Missing": raw.isna().sum().values,
        "Persentase Missing (%)": (raw.isna().mean().values * 100).round(2),
    })
    show_table(miss, hide_index=True, height=min(35 * (len(miss) + 1) + 3, 600))
    if miss["Jumlah Missing"].sum() == 0:
        st.success("✅ Tidak ditemukan data kosong (missing value) pada dataset.")
    else:
        st.warning(f"Total {int(miss['Jumlah Missing'].sum()):,} sel kosong ditemukan. "
                   "Perhitungan statistik mengabaikan nilai kosong (pairwise/listwise).")
        fig = px.bar(miss, x="Variabel", y="Persentase Missing (%)",
                     title="Persentase Missing Value per Variabel",
                     labels={"Variabel": "Variabel", "Persentase Missing (%)": "Persentase Missing (%)"})
        show_chart(fig)

# ---- Tab 2: statistika deskriptif ------------------------------------------
with tab_stat:
    st.subheader("Descriptive Statistics (Variabel Numerik)")
    if active_filters:
        st.caption("Filter aktif: " + " | ".join(active_filters))
    if f_num:
        stats = descriptive_table(filtered, f_num)
        show_table(stats, hide_index=True)
        st.caption("Varians dan standar deviasi dihitung sebagai statistik sampel (pembagi n - 1). "
                   "Jika terdapat lebih dari satu modus, hingga tiga nilai pertama ditampilkan.")
    else:
        st.info("Dataset tidak memiliki variabel numerik yang dapat dianalisis.")
    if cat_cols:
        st.subheader("Distribusi Frekuensi Variabel Kategorik")
        cols = st.columns(min(len(cat_cols), 3))
        for i, c in enumerate(cat_cols):
            vc = filtered[c].value_counts(dropna=False).rename_axis(c).reset_index(name="Frekuensi")
            vc["Persentase (%)"] = (vc["Frekuensi"] / vc["Frekuensi"].sum() * 100).round(2)
            with cols[i % len(cols)]:
                show_table(vc, hide_index=True)

# ---- Tab 3: visualisasi ----------------------------------------------------
with tab_viz:
    st.subheader("Data Visualization")
    if not f_num and not cat_cols:
        st.info("Tidak ada variabel yang dapat divisualisasikan.")
    else:
        t1, t2, t3, t4 = st.tabs(["Histogram", "Bar Chart", "Boxplot", "Scatter Plot"])
        with t1:
            if f_num:
                a, b, c_ = st.columns([2, 1, 2])
                col = a.selectbox("Variabel numerik", f_num, key="h_col")
                bins = b.slider("Jumlah bins", 5, 60, 20, key="h_bins")
                hue = c_.selectbox("Pisahkan warna berdasarkan (opsional)", [NO_GROUP] + cat_cols, key="h_hue")
                d = filtered.dropna(subset=[col])
                fig = px.histogram(d, x=col, nbins=bins, color=None if hue == NO_GROUP else hue,
                                   barmode="overlay", opacity=0.75, marginal="box",
                                   title=f"Histogram {col}",
                                   labels={col: col, "count": "Frekuensi"})
                fig.update_layout(yaxis_title="Frekuensi", legend_title_text=None if hue == NO_GROUP else hue)
                show_chart(fig)
            else:
                st.info("Histogram membutuhkan minimal satu variabel numerik.")
        with t2:
            if cat_cols:
                a, b, c_ = st.columns(3)
                cat = a.selectbox("Variabel kategorik (sumbu X)", cat_cols, key="b_cat")
                agg_opts = ["Jumlah data"] + (["Rata-rata", "Median", "Total"] if f_num else [])
                agg = b.selectbox("Ukuran yang ditampilkan", agg_opts, key="b_agg")
                val = None
                if agg != "Jumlah data":
                    val = c_.selectbox("Variabel numerik", f_num, key="b_val")
                grp = st.selectbox("Kelompokkan (opsional)", [NO_GROUP] + [c for c in cat_cols if c != cat],
                                   key="b_grp")
                keys = [cat] + ([] if grp == NO_GROUP else [grp])
                d = filtered.copy()
                for k in keys:
                    d[k] = d[k].astype("object").where(d[k].notna(), "(Kosong)").astype(str)
                if agg == "Jumlah data":
                    g = d.groupby(keys).size().reset_index(name="Nilai")
                    ylab = "Jumlah data"
                else:
                    fn = {"Rata-rata": "mean", "Median": "median", "Total": "sum"}[agg]
                    g = d.groupby(keys)[val].agg(fn).reset_index(name="Nilai")
                    ylab = f"{agg} {val}"
                fig = px.bar(g, x=cat, y="Nilai", color=None if grp == NO_GROUP else grp,
                             barmode="group", text_auto=".3s", title=f"{ylab} berdasarkan {cat}",
                             labels={"Nilai": ylab, cat: cat})
                fig.update_layout(yaxis_title=ylab, legend_title_text=None if grp == NO_GROUP else grp)
                show_chart(fig)
            else:
                st.info("Bar chart membutuhkan minimal satu variabel kategorik.")
        with t3:
            if f_num:
                a, b, c_ = st.columns(3)
                y = a.selectbox("Variabel numerik", f_num, key="x_y")
                grp = b.selectbox("Kelompok sumbu X (opsional)", [NO_GROUP] + cat_cols, key="x_g")
                hue = c_.selectbox("Warna (opsional)", [NO_GROUP] + cat_cols, key="x_h")
                d = filtered.dropna(subset=[y])
                fig = px.box(d, x=None if grp == NO_GROUP else grp, y=y,
                             color=None if hue == NO_GROUP else hue, points="outliers",
                             title=f"Boxplot {y}" + ("" if grp == NO_GROUP else f" menurut {grp}"),
                             labels={y: y})
                fig.update_layout(yaxis_title=y, xaxis_title=None if grp == NO_GROUP else grp,
                                  legend_title_text=None if hue == NO_GROUP else hue)
                show_chart(fig)
            else:
                st.info("Boxplot membutuhkan minimal satu variabel numerik.")
        with t4:
            if len(f_num) >= 2:
                a, b, c_ = st.columns(3)
                xv = a.selectbox("Variabel sumbu X", f_num, index=0, key="s_x")
                yv = b.selectbox("Variabel sumbu Y", f_num, index=1, key="s_y")
                hue = c_.selectbox("Warna berdasarkan (opsional)", [NO_GROUP] + cat_cols, key="s_h")
                if xv == yv:
                    st.warning("Variabel X dan Y sama. Pilih dua variabel yang berbeda.")
                else:
                    d = filtered.dropna(subset=[xv, yv])
                    if len(d) < 2:
                        st.warning("Data tidak cukup untuk membuat scatter plot.")
                    else:
                        fig = px.scatter(d, x=xv, y=yv, color=None if hue == NO_GROUP else hue,
                                         opacity=0.7, title=f"Scatter Plot {yv} terhadap {xv}",
                                         labels={xv: xv, yv: yv})
                        fig.update_layout(legend_title_text=None if hue == NO_GROUP else hue)
                        show_chart(fig)
                        r = d[xv].corr(d[yv])
                        if pd.notna(r):
                            st.caption(f"Koefisien korelasi Pearson X-Y: r = {r:.3f} ({corr_label(r)}).")
            else:
                st.info("Scatter plot membutuhkan minimal dua variabel numerik.")

# ---- Tab 4: korelasi -------------------------------------------------------
corr = None
with tab_corr:
    st.subheader("Correlation Analysis (Pearson)")
    if len(f_num) < 2:
        st.info("Analisis korelasi membutuhkan minimal dua variabel numerik.")
    else:
        sel = st.multiselect("Variabel numerik yang dianalisis", f_num, default=f_num, key="corr_sel")
        if len(sel) < 2:
            st.warning("Pilih minimal dua variabel numerik untuk menghitung korelasi.")
        elif len(filtered) < 3:
            st.warning("Data setelah filter terlalu sedikit (kurang dari 3 baris) untuk menghitung korelasi.")
        else:
            corr = filtered[sel].corr(method="pearson")
            const = [c for c in sel if filtered[c].nunique(dropna=True) < 2]
            if const:
                st.warning(f"Variabel berikut konstan sehingga korelasinya tidak terdefinisi: {', '.join(const)}.")
            fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
                            zmin=-1, zmax=1, title="Heatmap Matriks Korelasi Pearson",
                            labels=dict(color="r"))
            fig.update_layout(xaxis_title="Variabel", yaxis_title="Variabel")
            show_chart(fig)
            pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack().dropna()
            if not pairs.empty:
                tbl = pairs.reset_index()
                tbl.columns = ["Variabel 1", "Variabel 2", "r"]
                tbl["r"] = tbl["r"].round(3)
                tbl["Interpretasi"] = tbl["r"].apply(corr_label)
                tbl = tbl.reindex(tbl["r"].abs().sort_values(ascending=False).index)
                st.markdown("**Pasangan variabel (diurutkan menurut |r|)**")
                show_table(tbl, hide_index=True)
            st.info("ℹ️ Korelasi hanya mengukur kekuatan hubungan linear, **bukan bukti sebab-akibat**.")

# ---- Tab 5: interpretasi dan export ----------------------------------------
with tab_out:
    st.subheader("Interpretasi Singkat")
    st.caption("Disusun otomatis dari data yang sedang aktif (mengikuti filter pada sidebar).")
    interp = build_interpretation(filtered, f_num, cat_cols, corr)
    if active_filters:
        st.markdown("**Filter aktif:** " + " | ".join(active_filters))
    st.markdown("**1. Statistika deskriptif**")
    for t in interp["stat"] or ["Tidak ada variabel numerik yang dapat diinterpretasikan."]:
        st.markdown(f"- {t}")
    st.markdown("**2. Variabel kategorik**")
    for t in interp["cat"] or ["Tidak ada variabel kategorik."]:
        st.markdown(f"- {t}")
    st.markdown("**3. Korelasi (tiga pasangan terkuat)**")
    for t in interp["corr"] or ["Korelasi belum dapat dihitung (lihat tab Korelasi)."]:
        st.markdown(f"- {t}")
    st.warning("Catatan: korelasi tidak menunjukkan hubungan sebab-akibat. Faktor lain yang tidak "
               "teramati dapat memengaruhi kedua variabel.")

    st.subheader("Data Export")
    st.write(f"Dataset hasil penyaringan: **{len(filtered):,} baris** dan **{filtered.shape[1]} kolom**.")
    d1, d2 = st.columns(2)
    export_df = fmt_dates(filtered)
    d1.download_button("⬇️ Unduh hasil filter (CSV)", data=export_df.to_csv(index=False).encode("utf-8-sig"),
                       file_name="dataset_hasil_filter.csv", mime="text/csv")
    d2.download_button("⬇️ Unduh hasil filter (Excel)", data=excel_bytes(export_df),
                       file_name="dataset_hasil_filter.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

st.divider()
st.caption(f"Project UAS Sains Data | {NAMA_MAHASISWA} | NIM {NIM_MAHASISWA} | "
           "Program Studi S1 Matematika, FMIPA Universitas Sumatera Utara")
