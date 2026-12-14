# Simulasi Icing Airfoil NACA 0012

Simulasi ini mengkaji pengaruh ketebalan icing terhadap distribusi tekanan dan karakteristik aerodinamika airfoil NACA 0012, serta kemampuan deteksi menggunakan virtual pressure sensors.

## Berkas

- `simulasi-icing-airfoil-python.py` - skrip simulasi Python.
- `simulasi-icing-airfoil-jupiternotebook.ipynb` - notebook Jupyter dengan grafik yang ditampilkan inline di output.

## Dependensi

Paket yang diperlukan:

```text
numpy
pandas
matplotlib
```

`openpyxl` opsional dan hanya diperlukan untuk membuat file Excel.

## Menjalankan skrip Python

Buka terminal pada folder `coding`, lalu jalankan:

```powershell
python simulasi-icing-airfoil-python.py
```

Untuk pengujian lebih cepat dengan jumlah sampel yang dikurangi:

```powershell
python simulasi-icing-airfoil-python.py --quick
```

## Menjalankan notebook

1. Buka `simulasi-icing-airfoil-jupiternotebook.ipynb` di Jupyter atau VS Code.
2. Pilih kernel Python yang memiliki dependensi di atas.
3. Pilih **Run All**.

Grafik ditampilkan inline pada output notebook setelah simulasi selesai.

## Ringkasan keluaran

Folder `results/` dibuat relatif terhadap working directory saat program dijalankan dan berisi:
Jika program dijalankan dari folder `coding`, lokasi hasilnya adalah `coding/results/`.

- `geometry.csv` — koordinat geometri airfoil clean dan iced.
- `pressure_distribution.csv` — distribusi Cp clean dan iced, selisih Cp, serta tekanan pada kondisi referensi.
- `boundary_layer.csv` — momentum thickness dan indikator lapisan batas Thwaites.
- `virtual_sensors.csv` — lokasi sensor serta Cp acuan dan pembacaan sensor virtual dengan noise.
- `detection_summary.csv` — ringkasan probabilitas dan hasil deteksi untuk variasi AoA, kecepatan, dan ketebalan icing.
- `detection_noise_sweep.csv` — hasil deteksi untuk variasi tingkat noise.
- `minimum_detectable_ice.csv` — estimasi ketebalan icing minimum untuk target probabilitas deteksi.
- `case_diagnostics.csv` — koefisien aerodinamika, residual solver, dan perubahan sinyal sensor tiap kasus.
- `validation_solver.csv` — hasil validasi solver, termasuk status PASS/FAIL.
- `convergence_study.csv` — perubahan hasil terhadap jumlah panel.
- `simulation_manifest.json` — parameter dan batasan model yang digunakan.
- `figures/` — grafik geometri, distribusi Cp, probabilitas deteksi, sensitivitas icing, konvergensi, virtual sensors, dan indikator Thwaites.

Jika `openpyxl` tersedia, program juga membuat workbook `hasil_simulasi.xlsx`.

## Batasan model

Panel method yang digunakan merepresentasikan aliran potensial 2D inviscid. Bentuk icing bawaan adalah idealisasi Gaussian, sedangkan sensor dan noise bersifat sintetis. Hasil bukan pengganti validasi CFD viscous atau eksperimen terowongan angin.
