# reframe

Ubah video mendatar (16:9) menjadi tegak (9:16) dengan potongan yang mengikuti wajah. Kalau ada dua orang berjauhan, hasilnya dibagi atas dan bawah.

## Contoh hasil

Kiri masukan 16:9, kanan keluaran 9:16. Baris atas satu wajah, baris bawah dua wajah berjauhan.

![Sebelum dan sesudah](docs/contoh.jpg)

Foto uji: potret NASA (domain publik, dari scikit-image). Untuk contoh dua orang, foto yang sama dipasang dua kali.

## Pakai

Perlu Python 3.12 dan ffmpeg.

```sh
pip install -r requirements.txt
python reframe.py masuk.mp4 keluar.mp4
```

Lisensi: MIT
