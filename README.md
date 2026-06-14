# Global Energy Insight Dashboard

Dashboard Streamlit untuk project **Visualisasi dan Interpretasi Data**:
**Analisis Pengaruh Harga Minyak Dunia terhadap Harga BBM di Berbagai Negara Tahun 2020–2026**.

## Isi Folder

- `app.py` — kode utama dashboard Streamlit
- `requirements.txt` — daftar library yang dibutuhkan
- `data/` — dataset utama dan dataset eksternal:
  - `global_fuel_prices_2020_2026 (2).csv`
  - `WB_LPI(1).csv`
- `assets/` — optional gambar visualisasi dari Colab/PPT

## Cara Menjalankan

1. Buka terminal di folder ini.
2. Install library:

```bash
pip install -r requirements.txt
```

3. Jalankan dashboard:

```bash
streamlit run app.py
```

4. Dashboard akan terbuka di browser.

## Fitur Interaktif

- Filter region
- Filter rentang tahun
- Pilihan jenis bahan bakar: Petrol, Diesel, LPG
- Filter tingkat subsidi
- Slider jumlah cluster K-Means
- Tab visualisasi: Tren, Korelasi, Region & Kebijakan, LPI, Clustering
- Hover tooltip pada grafik Plotly
- Drill-down konseptual dari tren global ke region, kebijakan, LPI, dan cluster negara