# Panduan Uji dengan 2 HP (skenario demo UAV)

Dokumen ini menjelaskan cara menguji sistem dengan **dua HP sungguhan** yang
mengirim foto lewat Wi-Fi ke laptop (GCS), sampai mendapatkan **mosaik/panorama**
dan data pengukuran untuk laporan.

Urutannya sengaja bertahap: jangan langsung demo penuh. Kalau satu tahap gagal,
masalahnya pasti ada di tahap itu.

---

## 0. Gambaran alur

```
HP 1 (UAV 1) --foto JPEG--\                         +--------------------------+
                           > Wi-Fi > laptop folder  | uav_stitch --mode watch  |
HP 2 (UAV 2) --foto JPEG--/   (LocalSend)           |  - tunggu file selesai   |
                                                    |  - decode + downscale    |
                                                    |  - antrean per HP        |
                                                    |  - SIFT -> GEMM -> RANSAC|
                                                    |  - mosaik + dashboard    |
                                                    +--------------------------+
                                                       results/*.csv, *.jpg
```

---

## 1. Persiapan (sekali saja)

### 1.1 Laptop (GCS)

1. Build di WSL (lihat README):
   ```bash
   cd /mnt/c/Users/<kamu>/Documents/Stitching/camera-stiching/UAV-Live-Stitching
   cmake -S . -B build-wsl -DCMAKE_BUILD_TYPE=Release && cmake --build build-wsl -j
   ctest --test-dir build-wsl --output-on-failure        # semua harus PASS
   bash scripts/check_dispatch.sh build-wsl              # harus DISPATCH CHECK PASSED
   ```
2. Install **LocalSend** untuk Windows (localsend.org, atau di PowerShell:
   `winget install LocalSend.LocalSend`).
   - Di pengaturan LocalSend laptop: ubah **folder tujuan** ke
     `...\UAV-Live-Stitching\data\incoming`, dan aktifkan **Quick Save**
     (terima otomatis tanpa konfirmasi).
   - Pastikan file yang diterima muncul **langsung** di `data\incoming\`
     (bukan di subfolder). Program hanya memantau isi folder itu sendiri.
   - Saat pertama dibuka, Windows Firewall akan bertanya: izinkan untuk
     jaringan **Private**.
3. Jam: aktifkan sinkronisasi waktu otomatis di Windows. Jam WSL bisa
   tertinggal setelah laptop sleep. Kalau `date` di WSL beda dengan jam Windows,
   jalankan `wsl --shutdown` di PowerShell lalu buka WSL lagi.

### 1.2 Kedua HP

1. Install **LocalSend** (Play Store / App Store).
2. Kamera:
   - Format **JPEG**. iPhone: *Settings → Camera → Formats → Most Compatible*
     (HEIC tidak bisa dibaca OpenCV; program akan menolaknya dengan pesan
     `cannot decode ... (HEIC ...)`).
   - Lensa **1×** (bukan ultra-wide), orientasi **landscape**, zoom sama.
   - Kalau bisa, kunci fokus/eksposur (tahan jari di layar → AE/AF lock),
     supaya kecerahan antar foto tidak terlalu beda (seam blending lebih halus).
3. *Date & time* otomatis **ON** (waktu foto di EXIF dipakai untuk mengurutkan
   foto dari dua HP dan menghitung latensi capture → mosaik).

### 1.3 Jaringan

- Laptop dan kedua HP harus di **Wi-Fi yang sama**.
- Wi-Fi kampus/kafe/hotel hampir selalu memblokir komunikasi antar-perangkat
  (*client isolation*). Paling aman: nyalakan **hotspot di HP 1**, lalu
  sambungkan **laptop dan HP 2** ke hotspot itu. HP 1 tetap bisa mengirim foto
  ke laptop lewat jaringan hotspotnya sendiri.
- Di Windows, set jaringan hotspot itu ke **Private**: *Settings → Network &
  internet → Wi-Fi → (nama hotspot) → Network profile type → Private*.
- LocalSend memakai port **53317** (TCP + UDP). Kalau perangkat tidak saling
  terlihat, cek *Windows Security → Firewall & network protection → Allow an
  app through firewall → LocalSend* (centang Private).

---

## 2. Tahap uji

### Tahap A — tanpa HP (simulator), 5 menit

Memastikan program, folder, dan tampilan beres sebelum melibatkan HP.

```bash
# siapkan set contoh (sintetis) dengan 2 "HP"
./build-wsl/mosaic_test /tmp/views
mkdir -p /tmp/set/phone1 /tmp/set/phone2
cp /tmp/views/view_0.png /tmp/set/phone1/001.png; cp /tmp/views/view_2.png /tmp/set/phone1/002.png
cp /tmp/views/view_1.png /tmp/set/phone2/001.png; cp /tmp/views/view_3.png /tmp/set/phone2/002.png

# terminal 1: GCS
./build-wsl/uav_stitch --mode watch --version V3
# terminal 2: "dua HP" mengirim foto tiap 2 detik ke data/incoming/phone1 dan phone2
bash scripts/simulate_phones.sh /tmp/set 2
```

Harus terlihat: jendela **UAV GCS**, status `phone1 OK` dan `phone2 OK`, mosaik
bertambah tiap foto, `processed 4 (ok 4, skipped 0)`.

> Jendela memakai WSLg (Windows 11). Kalau tidak muncul, tambahkan `--no-display`:
> mosaik dan dashboard disimpan di folder sesi (`results/sessions/...`) setiap ada update.

### Tahap B — satu HP, satu foto

```bash
./build-wsl/uav_stitch --mode watch --in data/incoming --version V3 --sift-features 2000
```

Kirim **satu** foto dari HP 1 lewat LocalSend. Di terminal harus muncul
`[source] camera "<merk model>" -> phone1` lalu baris `reference`. Di dashboard:
`phone1 OK`, thumbnail foto, `rx 1`.

Kalau tidak muncul apa-apa → lihat Troubleshooting (folder/firewall).

### Tahap C — dua HP, adegan diam

Masih dengan perintah yang sama. Kirim satu foto dari HP 2 yang **overlap ±50%**
dengan foto HP 1. Harus muncul `camera ... -> phone2`, lalu `added`, dan mosaik
berisi dua foto tanpa garis ganda.

> Mode `--in` (satu folder) membedakan HP dari **model kamera di EXIF**. Kalau
> kedua HP **modelnya sama**, keduanya akan masuk sebagai phone1. Solusi: pakai
> dua folder (`--in1 ... --in2 ...`) dan kirim ke folder masing-masing (mis.
> salin manual, atau aplikasi file manager/SMB per HP).

### Tahap D — demo penuh

```bash
./build-wsl/uav_stitch --mode watch --in data/incoming --version V3 --sift-features 2000
```

Semua hasil sesi otomatis masuk ke **satu folder**:

```
results/sessions/<tanggal_jam>_watch_V3/
├── mosaic.jpg       mosaik akhir (juga diperbarui tiap foto)
├── dashboard.jpg    tampilan GCS terakhir (untuk laporan)
├── photos.csv       satu baris per foto (waktu per tahap, fitur, inlier, status)
├── summary.txt      ringkasan: jumlah foto per HP, median latensi, Tmax MET/NOT MET
├── phone1/          salinan foto asli dari HP 1
└── phone2/          salinan foto asli dari HP 2
```

(`results/sessions/` di-.gitignore karena berisi foto pribadi.)

Kedua HP memotret **bersamaan**, masing-masing **satu foto tiap ±2 detik**
(sesuai model real-time: n = 2 HP, f = 0.5 foto/s → λ = 1 foto/s → Tmax = 1.0 s
per foto), lalu langsung mengirim lewat LocalSend.

Tombol di jendela GCS: `0`–`3` ganti versi GEMM (V0–V3) **saat berjalan**,
`b` ganti matcher (GEMM ↔ BFMatcher), `r` reset mosaik, `s` simpan, `q` keluar.

Saat selesai (q / Ctrl+C) program mencetak ringkasan: jumlah foto per HP,
corrupt/duplikat/drop, median **acquire / queue / process / e2e /
capture→mosaik**, dan apakah Tmax terpenuhi.

---

## 3. Cara memotret supaya stitching berhasil

Homografi hanya benar untuk **bidang datar** atau **kamera yang hanya berputar**.
UAV yang memotret tanah dari ketinggian mendekati kasus bidang datar, jadi
tirukan itu:

| Lakukan | Hindari |
|---|---|
| Objek **datar dan bertekstur**: lantai/paving dari lantai 2, meja penuh barang dari atas, dinding poster, papan pengumuman, rak buku dari depan | Dinding polos, langit, kaca, layar monitor, air |
| Bergeser **sejajar** bidang itu dengan jarak tetap (seperti UAV terbang) | Berjalan menyamping di depan objek 3D yang dekat (parallax → bayangan ganda) |
| Overlap **30–50%** antar foto berurutan **dan** antar foto HP 1 ↔ HP 2 | Foto tanpa overlap (akan `skipped`: `too_few_matches` / `too_few_inliers`) |
| Foto **pertama** HP 2 overlap dengan foto **pertama** HP 1 (foto pertama = referensi) | Orang/kendaraan bergerak di area overlap |
| Cahaya stabil, eksposur dikunci | Satu HP di bawah lampu, satu di bawah bayangan |

Pola yang disarankan: HP 1 menyapu **strip kiri**, HP 2 menyapu **strip kanan**,
kedua strip saling overlap; keduanya bergerak maju bersama, satu foto per 2 detik.

---

## 4. Simpan sesi sebagai set playback (untuk perbandingan V0 vs V3 yang adil)

Demo live tidak bisa diulang persis sama. Tapi folder sesi sudah berisi
`phone1/` dan `phone2/`, jadi folder itu **langsung bisa di-replay** dengan
**input identik** untuk tiap versi:

```bash
S=results/sessions/<tanggal_jam>_watch_V3      # folder sesi live tadi
for v in V0 V3; do
  ./build-wsl/uav_stitch --mode playback --set $S --interval 2 --version $v \
    --sift-features 2000 --no-display
done
# -> results/sessions/<tanggal_jam>_playback_V0/ dan ..._playback_V3/
```

Kalau set ini mau disimpan permanen untuk tim, salin `phone1/` dan `phone2/`
ke `data/sets/<nama>/`.

Untuk set dengan urutan file sendiri (tanpa pembagian HP), pakai
`--mode photos --dir <folder>`.

> **Jangan simpan foto pribadi** di repo. `data/incoming/` sudah di-.gitignore;
> set di `data/sets/` akan ter-commit, jadi pilih foto yang aman dan kecil.

---

## 5. Yang dicatat untuk laporan

Dari `summary.txt` dan `photos.csv` di folder sesi playback V0 dan V3:

| Metrik | Kolom CSV | Arti |
|---|---|---|
| Waktu proses per foto | `process_ms` | SIFT + matching + RANSAC + compose (dibandingkan dengan **Tmax**) |
| Akuisisi | `acquire_ms` | dari file pertama terlihat sampai selesai ditulis + di-decode |
| Antre | `queue_ms` | menunggu pipeline (naik kalau proses lebih lambat dari kedatangan) |
| End-to-end | `e2e_ms` | file terlihat → mosaik diperbarui |
| Capture → mosaik | `capture_to_mosaic_ms` | waktu foto diambil (EXIF) → mosaik (butuh jam HP & laptop sinkron) |
| Backlog | `backlog_after` | foto yang masih antre |
| GEMM | `gemm_ms`, `match_ms` | kernel yang dioptimasi / seluruh matcher |
| Kualitas | `features`, `matches`, `inliers`, `reproj_err_px` | harus mirip antara V0 dan V3 |
| Status | `status` | `added` / `reference` / alasan dilewati |

Ditambah:
- screenshot dashboard (`dashboard.jpg` di folder sesi, atau tombol PrtSc),
- mosaik V0 dan V3 (harus identik secara visual),
- jumlah drop/duplikat/corrupt per HP,
- pilihan `--sift-features` dan `--max-width` beserta alasannya
  (`bash scripts/sift_sweep.sh foto1.jpg foto2.jpg "V0 V3" "500 1000 2000 4000 0" "800 1200 1600"`).

---

## 6. Troubleshooting

| Gejala | Penyebab / solusi |
|---|---|
| Foto dikirim tapi tidak terdeteksi | Folder tujuan LocalSend salah, atau file masuk ke subfolder. Cek isi `data/incoming/`. Program yang sudah berjalan **mengabaikan file lama**; pakai `--include-existing` untuk memproses file yang sudah ada. |
| HP tidak melihat laptop di LocalSend | Tidak satu jaringan / client isolation / firewall. Pakai hotspot HP; izinkan LocalSend di Windows Firewall (Private). |
| `cannot decode ... HEIC` | iPhone masih HEIC → *Most Compatible*. |
| Semua foto masuk phone1 | Model kedua HP sama, atau EXIF terhapus. Pakai `--phone1-model`/`--phone2-model` (potongan nama model) atau mode dua folder. |
| `skipped: too_few_matches` / `too_few_inliers` | Overlap kurang, objek polos, atau blur. Ambil ulang dengan overlap lebih besar. |
| Mosaik ada bayangan ganda | Parallax (objek 3D dekat). Foto bidang datar, atau putar HP di tempat. |
| Sambungan terlihat beda terang | Auto-exposure beda; kunci AE. (Blending saat ini rata-rata sederhana.) |
| `process_ms` jauh di atas 1000 ms dengan V0 | Wajar: itu yang mau ditunjukkan. Untuk demo live pakai V3, atau turunkan `--sift-features`. |
| Memori habis / sangat lambat | Fitur tak terbatas pada foto bertekstur bisa > 10.000 per foto (matriks jarak > 400 MB). Pakai `--sift-features 2000`–`4000`. |
| `capture->mosaic` negatif atau sangat besar | Jam HP/laptop/WSL tidak sinkron (lihat 1.1 no. 3). Metrik lain tidak terpengaruh. |
| Jendela tidak muncul | WSLg tidak aktif → `--no-display`, lihat `dashboard.jpg` di folder sesi. |
| LocalSend error port / tidak bisa menerima | Port 53317 kadang dipakai Hyper-V/WSL. Ganti port di pengaturan LocalSend (semua perangkat menyesuaikan otomatis). |
