# CabaiWatch — Website Monitoring Tanah Cabai

Website statis untuk memvisualisasikan laporan proyek ICT **Rancang Bangun Prototipe Sistem Monitoring Kelembapan dan Suhu Tanah Berbasis Internet of Things (IoT) pada Tanaman Cabai**.

## Isi website

- Ringkasan hasil dokumentasi pembacaan sensor.
- Arsitektur Capacitive Soil Moisture Sensor → ESP32 → Wi-Fi → Blynk IoT.
- Pemetaan pin: soil moisture pada GPIO 34 (ADC) dan DS18B20 pada GPIO 4 (OneWire).
- Statistik 433 pembacaan DS18B20: minimum 29,06 °C, maksimum 29,44 °C, rata-rata 29,21 °C.
- Evaluasi dan keterbatasan sesuai laporan.

## Menjalankan secara lokal

Buka `index.html` menggunakan browser. Website tidak membutuhkan framework atau instalasi dependensi.

## Catatan data dan integrasi

Website ini adalah **visualisasi demonstrasi**, bukan dashboard real-time. Nilai 82% dan 29,69 °C berasal dari contoh tangkapan layar dashboard yang tidak memiliki stempel waktu serentak. Data suhu 433 pembacaan berasal dari rekaman Serial Monitor. Keduanya tidak digabungkan sebagai satu pengamatan.

Website belum terhubung langsung ke perangkat Blynk. Jangan menaruh Wi-Fi password, Blynk Auth Token, atau kredensial lain di HTML/JavaScript publik. Integrasi live sebaiknya memakai perantara/backend dengan pengelolaan rahasia yang aman.

Laporan juga menyatakan program yang diuji masih berfungsi untuk monitoring; integrasi kedua sensor secara bersamaan, kalibrasi, pembandingan suhu dengan termometer acuan, dan pengendalian pompa masih memerlukan pengujian/pengembangan lanjutan.


## Publikasi dengan GitHub Pages

Workflow `.github/workflows/deploy-monitoring-web.yml` disiapkan untuk memublikasikan folder ini ke GitHub Pages setiap ada perubahan pada folder `monitoring-web/`. Pada pengaturan repository, pastikan **Settings → Pages → Build and deployment → Source** menggunakan **GitHub Actions**. Setelah workflow berhasil, alamat website akan tercantum pada environment `github-pages` di tab **Actions**.
