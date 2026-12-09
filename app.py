import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Risiko Cedera Atlet",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def html(teks: str) -> str:
    """Hapus indentasi dan baris kosong agar Markdown tidak
    menganggap HTML sebagai code block."""
    return "\n".join(b.strip() for b in teks.splitlines() if b.strip())


# --------------------------------------------------------------
# Memuat model
# Model Decision Tree ini dilatih tanpa scaler
# --------------------------------------------------------------
@st.cache_resource
def muat_model():
    paket = joblib.load("model_cedera_streamlit.pkl")
    return paket["model"], paket["feature_columns"]


model, feature_columns = muat_model()

NAMA_FITUR = {
    "Age": "Usia",
    "Height_cm": "Tinggi badan",
    "Weight_kg": "Berat badan",
    "Training_Intensity": "Intensitas latihan",
    "Training_Hours_Per_Week": "Jam latihan",
    "Recovery_Days_Per_Week": "Hari pemulihan",
    "Match_Count_Per_Week": "Jumlah pertandingan",
    "Rest_Between_Events_Days": "Hari istirahat",
    "Fatigue_Score": "Kelelahan",
    "Performance_Score": "Performa",
    "Team_Contribution_Score": "Kontribusi tim",
    "Load_Balance_Score": "Keseimbangan beban",
    "ACL_Risk_Score": "Risiko ACL",
    "Gender_Male": "Jenis kelamin",
    "Position_Forward": "Posisi",
    "Position_Guard": "Posisi",
}

faktor_utama = "-"
if (
    hasattr(model, "feature_importances_")
    and model.feature_importances_.max() > 0
):
    nama = feature_columns[int(model.feature_importances_.argmax())]
    faktor_utama = NAMA_FITUR.get(nama, nama)


# --------------------------------------------------------------
# Tampilan aplikasi (CSS)
# --------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #EAF3FF;
    --card: #FFFFFF;
    --ink: #0D2150;
    --muted: #5A6C97;
    --line: #D9E6FB;
    --blue: #1F6BFF;
    --blue-dark: #1347C9;
    --cyan: #00B8FF;
    --sun: #FFC933;
    --orange: #FF7A1A;
    --green: #12B981;
    --red: #F43F5E;
}

html, body, .stApp, .stApp p, .stApp label, button, input, select {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}

.stApp {
    background:
        radial-gradient(ellipse at 100% 0%, rgba(0, 184, 255, 0.20), transparent 42%),
        radial-gradient(ellipse at 0% 100%, rgba(255, 201, 51, 0.20), transparent 40%),
        var(--bg);
    color: var(--ink);
}

header[data-testid="stHeader"], [data-testid="stToolbar"] {
    display: none;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 1500px;
    padding: 0.9rem 2rem 0.5rem;
}

[data-testid="stVerticalBlock"] {
    gap: 0.6rem;
}

[data-testid="stForm"] {
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
}

/* Header */
.hero {
    position: relative;
    overflow: hidden;
    border-radius: 24px;
    padding: 1.15rem 1.7rem;
    background: linear-gradient(110deg, #123FBF 0%, #1F6BFF 50%, #00B8FF 100%);
    box-shadow: 0 14px 34px rgba(31, 107, 255, 0.32);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    flex-wrap: wrap;
}

.hero svg {
    position: absolute;
    right: 8%;
    top: -40%;
    height: 190%;
    opacity: 0.5;
    pointer-events: none;
}

.brand {
    position: relative;
    display: flex;
    align-items: center;
    gap: 1rem;
}

.hero .brand .logo {
    width: 54px !important;
    height: 54px !important;
    background: none !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    border-radius: 0 !important;
    display: grid;
    place-items: center;
    font-size: 2.6rem;
    filter: drop-shadow(0 4px 8px rgba(8, 30, 110, 0.45));
}

.hero h1 {
    margin: 0 !important;
    padding: 0 !important;
    font-size: 1.7rem !important;
    font-weight: 800 !important;
    color: #fff !important;
    letter-spacing: -0.4px;
    line-height: 1.15;
}

.hero p {
    margin: 0.15rem 0 0;
    color: rgba(255,255,255,0.85);
    font-size: 0.9rem;
}

.tags {
    position: relative;
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
}

.tag {
    background: rgba(255,255,255,0.18);
    color: #fff;
    border: 1px solid rgba(255,255,255,0.35);
    border-radius: 999px;
    padding: 0.32rem 0.9rem;
    font-size: 0.8rem;
    font-weight: 600;
    backdrop-filter: blur(4px);
}

.tag.sun {
    background: var(--sun);
    color: #5A3A00;
    border-color: var(--sun);
}

/* Kartu */
[data-testid="stVerticalBlockBorderWrapper"], .card {
    position: relative;
    overflow: hidden;
    background: var(--card);
    border: 1px solid var(--line) !important;
    border-radius: 20px !important;
    box-shadow: 0 10px 28px rgba(31, 90, 200, 0.10);
}

[data-testid="stVerticalBlockBorderWrapper"]::before, .card::before {
    content: "";
    position: absolute;
    left: 0;
    right: 0;
    top: 0;
    height: 4px;
    background: linear-gradient(90deg, var(--blue), var(--cyan));
}

.card.warm::before {
    background: linear-gradient(90deg, var(--orange), var(--sun));
}

.card {
    padding: 1.1rem 1.3rem;
}

.ct {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    font-size: 1.02rem;
    font-weight: 800;
    color: var(--ink);
    margin-bottom: 0.2rem;
}

.ic {
    width: 32px;
    height: 32px;
    border-radius: 10px;
    display: inline-grid;
    place-items: center;
    font-size: 1rem;
    background: linear-gradient(135deg, #DCE9FF, #C8F0FF);
}

.ic.o {
    background: linear-gradient(135deg, #FFE7CC, #FFF1B8);
}

.ic.g {
    background: linear-gradient(135deg, #D2F5E8, #DDF7FF);
}

/* Input */
[data-testid="stWidgetLabel"] p {
    font-size: 0.8rem;
    font-weight: 600;
    color: #36497C !important;
    margin-bottom: 0;
}

[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background: #F3F8FF !important;
    color: var(--ink) !important;
    border: 1px solid #CBDCF7 !important;
    border-radius: 10px !important;
    font-weight: 600;
}

[data-testid="stNumberInput"] > div > div {
    background: transparent !important;
}

[data-testid="stNumberInput"] button {
    background: #F3F8FF !important;
    color: var(--blue) !important;
    border-color: #CBDCF7 !important;
}

[data-testid="stNumberInput"] input:focus {
    border-color: var(--blue) !important;
    box-shadow: 0 0 0 3px rgba(31, 107, 255, 0.2) !important;
}

[data-testid="stSelectbox"] svg {
    fill: var(--blue);
}

[data-testid="stSlider"] {
    padding-bottom: 0;
}

[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background: var(--blue) !important;
    border: 3px solid #fff !important;
    box-shadow: 0 2px 10px rgba(31, 107, 255, 0.55);
}

[data-testid="stSlider"] [data-testid="stThumbValue"] {
    color: var(--blue) !important;
    font-weight: 800;
}

[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"] {
    color: var(--muted) !important;
}

/* Tombol prediksi */
[data-testid="stFormSubmitButton"] button {
    width: 100%;
    min-height: 3.4rem;
    border: none !important;
    border-radius: 16px;
    background: linear-gradient(100deg, var(--blue-dark), var(--blue) 45%, var(--cyan));
    color: #fff !important;
    box-shadow: 0 12px 28px rgba(31, 107, 255, 0.45);
    transition: transform 0.15s ease, box-shadow 0.15s ease, filter 0.15s ease;
}

[data-testid="stFormSubmitButton"] button p {
    color: #fff !important;
    font-size: 1.12rem;
    font-weight: 800;
    letter-spacing: 0.2px;
}

[data-testid="stFormSubmitButton"] button:hover {
    transform: translateY(-2px);
    box-shadow: 0 16px 34px rgba(31, 107, 255, 0.55);
    filter: brightness(1.06);
}

[data-testid="stFormSubmitButton"] button:active {
    transform: translateY(0);
}

[data-testid="stFormSubmitButton"] button:focus-visible {
    outline: 3px solid var(--sun);
    outline-offset: 2px;
}

/* Hasil */
.res {
    padding: 1rem 1.3rem 0.9rem;
}

.gauge svg {
    display: block;
    margin: 0 auto;
    max-width: 270px;
}

.arc {
    animation: grow 0.9s ease-out;
}

@keyframes grow {
    from {
        stroke-dasharray: 0 100;
    }
}

.badge {
    display: flex;
    width: fit-content;
    align-items: center;
    gap: 0.5rem;
    margin: 0.2rem auto 0;
    padding: 0.4rem 1.2rem;
    border-radius: 999px;
    font-size: 1.05rem;
    font-weight: 800;
}

.badge i {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    display: inline-block;
}

.vs {
    text-align: center;
    color: var(--muted);
    font-size: 0.86rem;
    margin: 0.5rem 0.4rem 0.8rem;
}

.stats {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.55rem;
}

.stat {
    background: #F3F8FF;
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 0.5rem 0.8rem;
}

.stat span {
    display: block;
    color: var(--muted);
    font-size: 0.74rem;
    font-weight: 600;
}

.stat b {
    font-size: 1.1rem;
    color: var(--ink);
    font-weight: 800;
}

.disc {
    color: var(--muted);
    font-size: 0.72rem;
    text-align: center;
    margin: 0.7rem 0 0;
}

/* Catatan */
.tip {
    display: flex;
    gap: 0.6rem;
    align-items: flex-start;
    font-size: 0.86rem;
    color: var(--ink);
    margin-top: 0.45rem;
    background: #FFF8E1;
    border: 1px solid #FFE49A;
    border-radius: 12px;
    padding: 0.45rem 0.7rem;
}

.tip.ok {
    background: #E6F8F1;
    border-color: #BDEBD7;
}

.tip.info {
    background: #EAF3FF;
    border-color: #CBDDFA;
}

.tip b {
    flex: none;
    width: 22px;
    height: 22px;
    border-radius: 50%;
    background: var(--blue);
    color: #fff;
    font-size: 0.75rem;
    display: grid;
    place-items: center;
}

.note {
    color: var(--muted);
    font-size: 0.74rem;
    margin: 0.6rem 0 0;
}

@media (max-width: 900px) {
    .block-container {
        padding: 0.8rem 0.8rem 2rem;
    }

    .hero svg {
        opacity: 0.25;
    }
}

@media (prefers-reduced-motion: reduce) {
    .arc {
        animation: none;
    }
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------
# Header
# --------------------------------------------------------------
st.markdown(html(f"""
<div class="hero">
<svg viewBox="0 0 400 300" xmlns="http://www.w3.org/2000/svg" fill="none"
stroke="rgba(255,255,255,0.55)" stroke-width="3" aria-hidden="true">
<rect x="10" y="10" width="380" height="280" rx="6"/>
<line x1="200" y1="10" x2="200" y2="290"/>
<circle cx="200" cy="150" r="52"/>
<rect x="10" y="85" width="85" height="130"/>
<rect x="305" y="85" width="85" height="130"/>
<path d="M10 55 H55 A100 100 0 0 1 55 245 H10"/>
<path d="M390 55 H345 A100 100 0 0 0 345 245 H390"/>
</svg>

<div class="brand">
    <div class="logo">🏀</div>
    <div>
        <h1>Prediksi Risiko Cedera Atlet</h1>
        <p>Isi data atlet, lalu klik tombol prediksi untuk melihat hasilnya.</p>
    </div>
</div>

<div class="tags">
    <span class="tag">Model: {type(model).__name__}</span>
    <span class="tag sun">{len(feature_columns)} variabel input</span>
</div>
</div>
"""), unsafe_allow_html=True)


# --------------------------------------------------------------
# Form input dan tombol prediksi
# --------------------------------------------------------------
with st.form("form_atlet"):
    colA, colB, colC = st.columns([1.1, 1, 1.05], gap="medium")

    with colA:
        with st.container(border=True):
            st.markdown(
                '<div class="ct"><span class="ic">👤</span>Profil atlet</div>',
                unsafe_allow_html=True,
            )

            r1, r2 = st.columns(2)

            with r1:
                age = st.number_input(
                    "Usia",
                    min_value=1,
                    max_value=100,
                    value=20,
                )
                weight = st.number_input(
                    "Berat badan (kg)",
                    min_value=1.0,
                    value=65.0,
                )

            with r2:
                height = st.number_input(
                    "Tinggi badan (cm)",
                    min_value=1.0,
                    value=170.0,
                )
                gender = st.selectbox(
                    "Jenis kelamin",
                    ["Female", "Male"],
                )

            position = st.selectbox(
                "Posisi",
                ["Center", "Forward", "Guard"],
            )

        with st.container(border=True):
            st.markdown(
                '<div class="ct"><span class="ic o">🏋️</span>Beban latihan</div>',
                unsafe_allow_html=True,
            )

            r3, r4 = st.columns(2)

            with r3:
                training_hours = st.number_input(
                    "Jam latihan / minggu",
                    min_value=0.0,
                    value=5.0,
                )
                match_count = st.number_input(
                    "Pertandingan / minggu",
                    min_value=0.0,
                    value=1.0,
                )

            with r4:
                recovery_days = st.number_input(
                    "Hari pemulihan / minggu",
                    min_value=0.0,
                    value=2.0,
                )
                rest_days = st.number_input(
                    "Istirahat antar pertandingan (hari)",
                    min_value=0.0,
                    value=2.0,
                )

            intensity = st.slider(
                "Intensitas latihan (0–10)",
                0.0,
                10.0,
                5.0,
                0.1,
            )

    with colB:
        with st.container(border=True):
            st.markdown(
                '<div class="ct"><span class="ic g">📊</span>Kondisi atlet</div>',
                unsafe_allow_html=True,
            )

            fatigue = st.slider(
                "Skor kelelahan (0–10)",
                0.0,
                10.0,
                5.0,
                0.1,
            )
            performance = st.slider(
                "Skor performa (0–100)",
                0.0,
                100.0,
                75.0,
                1.0,
            )
            contribution = st.slider(
                "Skor kontribusi tim (0–100)",
                0.0,
                100.0,
                73.0,
                1.0,
            )
            load_balance = st.slider(
                "Skor keseimbangan beban (0–100)",
                0.0,
                100.0,
                93.0,
                1.0,
            )
            acl_risk = st.slider(
                "Skor risiko ACL (0–100)",
                0.0,
                100.0,
                46.0,
                1.0,
            )

    with colC:
        label_tombol = "⚡ Prediksi Risiko Cedera"
        try:
            # Streamlit versi baru
            submit = st.form_submit_button(label_tombol, width="stretch")
        except TypeError:
            # Streamlit versi lama
            submit = st.form_submit_button(
                label_tombol, use_container_width=True
            )

    # ----------------------------------------------------------
    # Nilai awal sebelum tombol prediksi diklik
    # ----------------------------------------------------------
    sudah = bool(submit)

    warna = "#7C8DB5"
    warna_soft = "#E8EFFB"
    tint = "#F6F9FF"

    judul = "Menunggu prediksi"
    sub = "Isi data atlet, lalu klik tombol prediksi."

    teks_utama = "–"
    teks_kecil = "Hasil klasifikasi"

    warna_g = "#7C8DB5"
    isi = 0

    bmi_t = "–"
    pem_t = "–"
    lel_t = "–"

    catatan = []

    # ----------------------------------------------------------
    # Proses prediksi
    # ----------------------------------------------------------
    if sudah:
        data = {
            "Age": age,
            "Height_cm": height,
            "Weight_kg": weight,
            "Training_Intensity": intensity,
            "Training_Hours_Per_Week": training_hours,
            "Recovery_Days_Per_Week": recovery_days,
            "Match_Count_Per_Week": match_count,
            "Rest_Between_Events_Days": rest_days,
            "Fatigue_Score": fatigue,
            "Performance_Score": performance,
            "Team_Contribution_Score": contribution,
            "Load_Balance_Score": load_balance,
            "ACL_Risk_Score": acl_risk,
            "Gender_Male": 1 if gender == "Male" else 0,
            "Position_Forward": 1 if position == "Forward" else 0,
            "Position_Guard": 1 if position == "Guard" else 0,
        }

        input_df = pd.DataFrame([data]).reindex(columns=feature_columns)
        hasil = model.predict(input_df)[0]

        # Label "berisiko" dibuat fleksibel (angka maupun teks).
        # Cek model.classes_ untuk memastikan label yang dipakai modelmu.
        berisiko = str(hasil).strip().lower() in {
            "1", "1.0", "true", "yes", "high", "injured",
        }

        if berisiko:
            warna = "#F43F5E"
            warna_soft = "#FFE4E9"
            tint = "#FFF1F4"
            judul = "Berisiko cedera"
            sub = "Tinjau kembali beban latihan dan waktu pemulihan atlet."
        else:
            warna = "#12B981"
            warna_soft = "#DDF6EC"
            tint = "#EDFAF4"
            judul = "Tidak berisiko cedera"
            sub = (
                "Berdasarkan data yang dimasukkan, "
                "atlet tidak diprediksi berisiko."
            )

        # Gauge menunjukkan hasil klasifikasi, bukan probabilitas
        isi = 100 if berisiko else 0
        warna_g = warna
        teks_utama = "BERISIKO" if berisiko else "TIDAK"
        teks_kecil = "Hasil klasifikasi"

        bmi_t = f"{weight / ((height / 100) ** 2):.1f}"
        pem_t = f"{recovery_days:g} hari / minggu"
        lel_t = f"{fatigue:.1f} / 10"

        if recovery_days < 2:
            catatan.append("Hari pemulihan kurang dari 2 hari per minggu.")

        if fatigue >= 7:
            catatan.append("Skor kelelahan tinggi (7 atau lebih).")

        if acl_risk >= 70:
            catatan.append("Skor risiko ACL tinggi (70 atau lebih).")

        if load_balance <= 80:
            catatan.append("Skor keseimbangan beban rendah (80 atau kurang).")

        if match_count >= 3:
            catatan.append("Jumlah pertandingan per minggu cukup padat.")

        if training_hours >= 15 and recovery_days < 3:
            catatan.append(
                "Jam latihan tinggi dengan pemulihan yang belum sebanding."
            )

    # ----------------------------------------------------------
    # Gauge hasil prediksi
    # ----------------------------------------------------------
    arc_aktif = ""

    if sudah:
        arc_aktif = (
            f'<path class="arc" d="M20 100 A80 80 0 0 1 180 100" '
            f'fill="none" stroke="{warna_g}" stroke-width="15" '
            f'stroke-linecap="round" pathLength="100" '
            f'stroke-dasharray="{max(isi, 0.5)} 100"/>'
        )

    gauge = f"""
<div class="gauge">
<svg viewBox="0 0 200 125" width="100%" aria-hidden="true">
    <path d="M20 100 A80 80 0 0 1 180 100"
        fill="none"
        stroke="#DCE8FB"
        stroke-width="15"
        stroke-linecap="round"
        pathLength="100"/>
    {arc_aktif}
    <text x="100" y="96" text-anchor="middle"
        font-size="24" font-weight="800"
        fill="{warna_g}"
        font-family="Plus Jakarta Sans, sans-serif">{teks_utama}</text>
    <text x="100" y="117" text-anchor="middle"
        font-size="9.5" font-weight="600"
        fill="#5A6C97"
        font-family="Plus Jakarta Sans, sans-serif">{teks_kecil}</text>
</svg>
</div>
"""

    # ----------------------------------------------------------
    # Kartu hasil
    # ----------------------------------------------------------
    with colC:
        st.markdown(
            html(f"""
<div class="card res" style="background:linear-gradient(180deg,{tint} 0%,#FFFFFF 62%);">
    <div class="ct">
        <span class="ic" style="background:{warna_soft}">🎯</span>
        Hasil prediksi
    </div>

    {gauge}

    <div class="badge" style="color:{warna};background:{warna_soft}">
        <i style="background:{warna}"></i>
        {judul}
    </div>

    <p class="vs">{sub}</p>

    <div class="stats">
        <div class="stat">
            <span>BMI</span>
            <b>{bmi_t}</b>
        </div>
        <div class="stat">
            <span>Pemulihan</span>
            <b>{pem_t}</b>
        </div>
        <div class="stat">
            <span>Kelelahan</span>
            <b>{lel_t}</b>
        </div>
        <div class="stat">
            <span>Faktor utama model</span>
            <b>{faktor_utama}</b>
        </div>
    </div>

    <p class="disc">
        Prediksi model berdasarkan data yang dimasukkan, bukan diagnosis medis.
    </p>
</div>
"""),
            unsafe_allow_html=True,
        )

    # ----------------------------------------------------------
    # Petunjuk atau catatan
    # ----------------------------------------------------------
    with colB:
        if not sudah:
            st.markdown(html("""
<div class="card warm">
    <div class="ct">
        <span class="ic o">💡</span>
        Cara menggunakan
    </div>

    <div class="tip info">
        <b>1</b>
        <span>Isi profil, beban latihan, dan kondisi atlet.</span>
    </div>

    <div class="tip info">
        <b>2</b>
        <span>Klik tombol Prediksi Risiko Cedera.</span>
    </div>

    <div class="tip info">
        <b>3</b>
        <span>Lihat hasil dan catatan yang muncul.</span>
    </div>
</div>
"""), unsafe_allow_html=True)

        else:
            if catatan:
                isi_catatan = "".join(
                    f'<div class="tip">⚠️<span>{catatan_item}</span></div>'
                    for catatan_item in catatan[:4]
                )
            else:
                isi_catatan = (
                    '<div class="tip ok">✅'
                    '<span>Tidak ada hal khusus yang perlu diperhatikan.</span>'
                    '</div>'
                )

            st.markdown(
                html(f"""
<div class="card warm">
    <div class="ct">
        <span class="ic o">📝</span>
        Hal yang perlu diperhatikan
    </div>

    {isi_catatan}

    <p class="note">
        Catatan ini berasal dari aturan sederhana, bukan dari model.
    </p>
</div>
"""),
                unsafe_allow_html=True,
            )
