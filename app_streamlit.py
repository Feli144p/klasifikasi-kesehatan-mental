import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
	page_title = "Belajar Klasifikasi Kesehatan Mental🏴‍☠️🌀",
	page_icon = "🏴‍☠️🌀"
)

model = joblib.load("model_klasifikasi_kesehatan_mental.joblib")

st.title(" 🏴‍☠️🌀 Belajar Klasifikasi Kesehatan Mental")
st.markdown("Aplikasi machine learning classification untuk memprediksi Kesehatan Mental")

# 🔧 Perbaikan: slider tidak bisa untuk teks → ganti ke selectbox (tetap sesuai maksud aslinya)
Jurusan = st.selectbox("Jurusan", ["Teknik Mesin", "Akuntansi", "Multimedia", "Perkantoran", "Teknik Otomotif", "Tata Boga"], index=2)
Usia = st.slider("Usia", 15, 18, 16)
Jenis_Kelamin = st.selectbox("Jenis Kelamin", ["Laki-laki", "Perempuan"], index=1)
Jumlah_Jam_HP_Harian = st.slider("Jumlah Jam HP Harian", 2, 10, 5)
Pendapatan_Keluarga = st.selectbox("Pendapatan Keluarga", ["Tinggi", "Menengah", "Rendah"], index=1)
Lokasi_Sekolah = st.selectbox("Lokasi Sekolah", ["Urban", "Suburban", "Rural"], index=1)

if st.button("Prediksi", type="primary"):
	data_baru = pd.DataFrame([[Jurusan, Usia, Jenis_Kelamin, Pendapatan_Keluarga, Lokasi_Sekolah, Jumlah_Jam_HP_Harian]], 
							 columns=["Jurusan","Usia","Jenis Kelamin","Pendapatan Keluarga","Lokasi Sekolah","Jumlah Jam HP Harian"])
	prediksi = model.predict(data_baru)[0]
	presentase = max(model.predict_proba(data_baru)[0])
	st.success(f"Model memprediksi **{prediksi}** dengan tingkat keyakinan **{presentase*100:.2f}%**")
	st.balloons()

st.divider()
st.caption("Dibuat dengan 💀 oleh **Feliw Sigam**")
