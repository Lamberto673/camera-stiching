# UAV Live Stitching — Stitching Foto Real-Time dengan Optimasi CPU

Dua kamera (HP / webcam laptop) mensimulasikan dua UAV yang memotret area berbeda.
Laptop bertindak sebagai **Ground Control Station (GCS)**: menerima foto lewat Wi-Fi,
lalu menggabungkannya menjadi **satu mosaik/panorama** yang terus diperbarui.

Kontribusi riset ada di **matcher deskriptor berbasis GEMM** yang dioptimasi bertahap
di **CPU** (tanpa GPU): **V0** loop i-j-k → **V1** loop i-k-j → **V2** + AVX2 SIMD →
**V3** + OpenMP.

> **Pakai branch `DonnyChange`.** Branch `main` masih versi lama (berbasis video,
> ablation V0–V3 salah, panorama terbalik). Semua langkah di bawah untuk `DonnyChange`.
>
> Ringkasan singkat perintah: [`CARA_RUN.md`](CARA_RUN.md).
> Panduan detail uji dengan HP: [`UAV-Live-Stitching/docs/panduan_uji_hp.md`](UAV-Live-Stitching/docs/panduan_uji_hp.md).

---

## Daftar isi

1. [Apa yang berubah dari versi lama](#1-apa-yang-berubah-dari-versi-lama)
2. [Persiapan (sekali saja)](#2-persiapan-sekali-saja)
3. [Build dan test](#3-build-dan-test)
4. [Cara menjalankan dari Windows (penting)](#4-cara-menjalankan-dari-windows-penting)
5. [Uji bertahap — persis urutan yang sudah kami lakukan](#5-uji-bertahap--persis-urutan-yang-sudah-kami-lakukan)
6. [Cara memotret supaya stitching berhasil](#6-cara-memotret-supaya-stitching-berhasil)
7. [Hasil: folder sesi dan perbandingan V0 vs V3](#7-hasil-folder-sesi-dan-perbandingan-v0-vs-v3)
8. [Benchmark kernel dan grafik](#8-benchmark-kernel-dan-grafik)
9. [Hasil sementara](#9-hasil-sementara)
10. [Opsi CLI lengkap](#10-opsi-cli-lengkap)
11. [Troubleshooting](#11-troubleshooting)
12. [Catatan teknis](#12-catatan-teknis)
13. [Struktur proyek](#13-struktur-proyek)

---

## 1. Apa yang berubah dari versi lama

| Bagian | Dulu (`main`) | Sekarang (`DonnyChange`) |
|---|---|---|
| Input | video (IP Webcam / file `.avi`) | **foto** dari HP via LocalSend, webcam laptop, atau folder |
| Ablation V0–V3 | V0 sudah cache-friendly, V1 justru lebih lambat, V2 mengubah 2 hal sekaligus | Bᵀ di-transpose sekali; **tiap versi hanya mengubah satu teknik** |
| Panorama | homografi dipakai **terbalik** (gambar B di sisi salah, overlap berbayang) | diperbaiki; test sekarang membandingkan piksel dengan ground truth |
| Kolom efisiensi | salah rumus (sampai 1021%) | `T(V3,1t) / T(V3,Pt) / P` |
| Build | hanya OpenCV 5 / MSYS2 | OpenCV 4 **dan** 5; WSL Ubuntu dan MSYS2 |
| Real-time | target video 66.7 ms | model **per foto**: Tmax = 1/(n·f) = **1.0 s** (2 HP, 1 foto/2 s) |
| Live demo | — | mode `watch` (folder dipantau), `playback`, dashboard GCS, hasil per sesi |
| Validasi | — | 6 test otomatis + cek dispatch AVX2 di level binary |

Angka di `docs/final_report.md` (i7-10700, video) **tidak berlaku lagi** dan akan
ditulis ulang di Checkpoint 3.

---

## 2. Persiapan (sekali saja)

### 2.1 Laptop: WSL Ubuntu + library

Proyek di-build dan dijalankan di **WSL Ubuntu** (Linux di dalam Windows).

1. Kalau belum punya WSL, buka **PowerShell sebagai Administrator**:
   ```powershell
   wsl --install -d Ubuntu
   ```
   Restart, lalu buka **Ubuntu** dari Start Menu dan buat username/password.
2. Di terminal Ubuntu, install compiler + OpenCV:
   ```bash
   sudo apt update
   sudo apt install -y build-essential cmake libopencv-dev python3-pandas python3-pil
   ```
3. Clone repo **ke drive C** (supaya bisa diakses dari Windows dan LocalSend):
   ```bash
   cd /mnt/c/Users/<nama-windows-kamu>/Documents
   git clone -b DonnyChange https://github.com/Lamberto673/camera-stiching.git
   cd camera-stiching/UAV-Live-Stitching
   ```

> Syarat CPU: x86-64 dengan **AVX2 + FMA** (Intel gen-4/Haswell ke atas, AMD Ryzen).
> Kalau tidak ada, program tetap jalan (otomatis pakai V1) tapi angka V2/V3 tidak valid.

### 2.2 Laptop: LocalSend (untuk menerima foto dari HP)

1. Install: <https://localsend.org> atau di PowerShell `winget install LocalSend.LocalSend`.
2. Folder `data/incoming` tidak ikut ter-clone (di-.gitignore). Buat dulu di WSL:
   `mkdir -p data/incoming` (dari folder `UAV-Live-Stitching`).
3. Buka LocalSend → ikon gear (Settings):
   - **Save to folder** → `C:\Users\<nama>\Documents\camera-stiching\UAV-Live-Stitching\data\incoming`
   - **Quick Save** → ON (foto diterima otomatis tanpa konfirmasi).
4. Kalau Windows Firewall bertanya, izinkan untuk jaringan **Private**
   (LocalSend memakai port 53317 TCP + UDP).

### 2.3 HP (Android / iPhone)

1. Install **LocalSend** dari Play Store / App Store. Buka sekali dan izinkan
   permission **Nearby devices**.
2. Kamera harus menyimpan **JPEG**:
   - Samsung: Kamera → Settings → Advanced picture options → **High efficiency pictures OFF**.
   - Xiaomi/Redmi/POCO: matikan **HEIF** kalau ada.
   - iPhone: Settings → Camera → Formats → **Most Compatible**.
   - Pixel: sudah JPEG.
3. Pakai lensa **1×** (bukan 0.5× ultra-wide), orientasi **landscape**,
   *date & time* otomatis **ON**.

### 2.4 Jaringan

Laptop dan HP harus di **Wi-Fi yang sama**, dan Wi-Fi itu harus mengizinkan
perangkat saling terhubung. **Wi-Fi kampus/kafe/hotel biasanya memblokir ini.**

Cara yang pasti jalan:
1. Nyalakan **hotspot** di HP 1 (Android: Settings → Connections / Network → Hotspot).
2. Sambungkan **laptop** (dan HP 2, kalau ada) ke hotspot itu.
3. Di Windows: Settings → Network & internet → Wi-Fi → (nama hotspot) →
   Network profile type → **Private**.

---

## 3. Build dan test

Di terminal **Ubuntu (WSL)**, dari folder `UAV-Live-Stitching`:

```bash
cmake -S . -B build-wsl -DCMAKE_BUILD_TYPE=Release
cmake --build build-wsl -j
ctest --test-dir build-wsl --output-on-failure     # harus: 100% tests passed, 0 failed out of 6
bash scripts/check_dispatch.sh build-wsl           # harus: DISPATCH CHECK PASSED
```

| Test | Yang dicek |
|---|---|
| `gemm_test` | V0–V3 ekuivalen dengan referensi double (toleransi 1e-3), termasuk ukuran ganjil dan 1/2/semua core |
| `gemm_test_no_avx2` | sama, tapi pura-pura CPU tanpa AVX2 (`UAV_DISABLE_AVX2=1`): V2/V3 harus fallback dan tetap benar |
| `matcher_test` | matcher GEMM vs OpenCV BFMatcher: recall dan precision ≥ 98% (hasil: 100%) |
| `stitch_test` | panorama 2 gambar dibandingkan **piksel per piksel** dengan scene asli |
| `mosaic_test` | 4 gambar dengan rotasi + perspektif → mosaik; homografi < 2 px dari ground truth |
| `photo_source_test` | antrean, EXIF, watcher (file setengah terkirim, rusak, duplikat), urutan waktu, playback |

`check_dispatch.sh` membongkar binary dan memastikan **hanya** kernel V2/V3 yang
berisi instruksi AVX (jadi aman di CPU tanpa AVX2), V2/V3 benar-benar pakai FMA
256-bit, dan V0/V1 benar-benar skalar.

> Folder `build/` (tanpa `-wsl`) berisi binary Windows **lama** dari versi `main`.
> Jangan dipakai.

---

## 4. Cara menjalankan dari Windows (penting)

Program di-build untuk **Linux (WSL)**. Kalau dijalankan dari **Git Bash / MINGW64**
langsung, muncul error:

```
bash: ./build-wsl/uav_stitch: cannot execute binary file: Exec format error
```

Dua cara yang benar:

**A. Lewat wrapper (dari Git Bash atau WSL)** — paling gampang:
```bash
bash scripts/uav.sh --mode watch --in data/incoming --version V3 --sift-features 2000
```
`scripts/uav.sh` otomatis meneruskan perintah ke WSL. Tool lain:
`bash scripts/uav.sh --tool benchmark_gemm`.
(Kalau nama distro WSL-mu bukan `Ubuntu`, set dulu `export UAV_WSL_DISTRO=Ubuntu-24.04`.)

**B. Masuk WSL dulu:**
```bash
wsl -d Ubuntu
cd /mnt/c/Users/<nama>/Documents/camera-stiching/UAV-Live-Stitching
./build-wsl/uav_stitch --mode watch --in data/incoming --version V3 --sift-features 2000
```

Di semua contoh berikut, `uav_stitch ...` artinya salah satu dari dua cara itu.

> **Berhenti dengan tombol `q` di jendela "UAV GCS"**, bukan Ctrl+C. Dari Git Bash,
> Ctrl+C bisa mematikan program sebelum `summary.txt` ditulis. (Mosaik dan dashboard
> tetap tersimpan setiap ada foto baru.)

> Garis merah di VS Code (`cannot open source file "opencv2/core.hpp"`) hanya
> IntelliSense Windows yang tidak melihat OpenCV di WSL. Build tetap benar.

---

## 5. Uji bertahap — persis urutan yang sudah kami lakukan

Jangan langsung demo penuh. Kalau satu tahap gagal, masalahnya ada di tahap itu.

### Tahap A — tanpa HP (simulator), ±5 menit

Memastikan program, jendela, dan folder beres.

```bash
# di WSL: buat set contoh sintetis "2 HP"
./build-wsl/mosaic_test /tmp/views
mkdir -p /tmp/set/phone1 /tmp/set/phone2
cp /tmp/views/view_0.png /tmp/set/phone1/001.png; cp /tmp/views/view_2.png /tmp/set/phone1/002.png
cp /tmp/views/view_1.png /tmp/set/phone2/001.png; cp /tmp/views/view_3.png /tmp/set/phone2/002.png

# terminal 1: GCS (memantau data/incoming/phone1 dan data/incoming/phone2)
./build-wsl/uav_stitch --mode watch --version V3
# terminal 2: dua "HP" mengirim foto tiap 2 detik
bash scripts/simulate_phones.sh /tmp/set 2
```

Yang harus terlihat: jendela **UAV GCS**, `phone1 OK`, `phone2 OK`, mosaik bertambah,
`processed 4 (ok 4, skipped 0)`.

### Tahap B — 1 HP saja

```bash
uav_stitch --mode watch --in data/incoming --version V3 --sift-features 2000 --stale 60
```

1. Di HP: LocalSend → **Send** → **Media** → pilih foto → pilih nama laptop.
   (Pilih foto dari dalam LocalSend, jangan share dari WhatsApp/Google Photos —
   EXIF-nya bisa hilang.)
2. Di terminal harus muncul `[source] camera "samsung SM-xxxx" -> phone1` lalu `reference`.
3. Di dashboard: **phone1 OK**, thumbnail foto, `processed 1`.

> Di LocalSend laptop mungkin muncul layar **laptop → HP** dengan tulisan *Error*.
> Itu arah sebaliknya (laptop mengirim ke HP) dan **tidak dibutuhkan**. Tutup saja.
> Arah yang dipakai hanya **HP → laptop**.

Kirim foto kedua yang **overlap ±50%** dengan foto pertama (lihat bagian 6) →
harus `added`, `inliers` ratusan, mosaik melebar.

### Tahap C — HP + webcam laptop (2 kamera, 1 HP)

Kalau hanya punya 1 HP, **webcam laptop bisa jadi kamera kedua**. Foto webcam tidak
perlu dikirim ke mana-mana: aplikasi **Camera** Windows menyimpannya ke
`Pictures\Camera Roll`, dan program memantau folder itu.

```bash
uav_stitch --mode watch --in1 data/incoming \
  --in2 "/mnt/c/Users/<nama>/Pictures/Camera Roll" \
  --version V3 --sift-features 2000 --stale 60
```

- Foto HP (LocalSend → `data/incoming`) = **phone1**.
- Foto dari aplikasi **Camera** Windows (mode foto, klik shutter) = **phone2**.
- Foto yang **sudah ada** di folder sebelum program jalan **diabaikan**. Ambil foto
  baru setelah program berjalan (atau pakai `--include-existing`).
- Kalau phone2 tetap `waiting`: klik thumbnail di aplikasi Camera untuk melihat foto
  tersimpan di mana. Kalau di OneDrive, pakai `/mnt/c/Users/<nama>/OneDrive/Pictures/Camera Roll`.

**Pengalaman kami:** foto selfie dari HP + foto webcam (wajah + gorden) menghasilkan
`matches 31, inliers 6 -> too_few_inliers` dan **tidak** di-stitch. Itu perilaku yang
benar: wajah itu 3D dan bergerak, gorden polos. Supaya berhasil, **putar laptop
supaya webcam menghadap dinding bertekstur** (lukisan, rak, poster), keluar dari
frame, ambil foto webcam, lalu foto dinding yang sama dengan HP (kamera belakang)
dari belakang laptop, digeser setengah frame.

### Tahap D — 2 HP (skenario UAV penuh)

```bash
uav_stitch --mode watch --in data/incoming --version V3 --sift-features 2000
```

- Kedua HP mengirim lewat LocalSend ke folder yang sama.
- HP dibedakan dari **model kamera di EXIF**: model pertama yang masuk = phone1,
  kedua = phone2.
- **Dua HP dengan model sama** → semua masuk phone1. Solusi:
  `--phone1-model <potongan model HP1> --phone2-model <potongan model HP2>`
  (tidak bisa kalau benar-benar identik), atau pakai dua folder (`--in1`/`--in2`).
- Foto **pertama** HP 2 harus overlap dengan foto **pertama** HP 1 (foto pertama =
  referensi mosaik).
- Demo: kedua HP memotret **bersamaan**, **1 foto tiap ±2 detik** (sesuai Tmax 1.0 s).

### Tombol di jendela GCS

| Tombol | Fungsi |
|---|---|
| `0` `1` `2` `3` | ganti versi GEMM V0–V3 **saat berjalan** (judul dashboard berubah) |
| `b` | ganti matcher GEMM ↔ OpenCV BFMatcher |
| `r` | reset mosaik |
| `s` | simpan mosaik |
| `q` | keluar + tulis ringkasan |

### Arti status di dashboard

| Tampilan | Arti |
|---|---|
| `waiting` | belum ada foto dari kamera itu |
| `OK` | foto terakhir masuk < `--stale` detik lalu |
| `STALE` (merah) | tidak ada foto baru > `--stale` detik (default 10). Saat uji manual pakai `--stale 60` |
| `reference` | foto pertama, jadi acuan mosaik |
| `added` | berhasil di-stitch |
| `too_few_matches` / `too_few_inliers` | overlap kurang / adegan tidak cocok → foto dilewati (bukan error program) |
| `drop` / `dup` / `bad` | dibuang karena antrean penuh / duplikat / tidak bisa dibuka (mis. HEIC) |

---

## 6. Cara memotret supaya stitching berhasil

Stitching (homografi) hanya benar untuk **bidang datar** atau **kamera yang hanya
berputar di tempat**. UAV yang memotret tanah dari atas mendekati bidang datar.

| Lakukan | Hindari |
|---|---|
| Objek **datar dan bertekstur**: dinding berlukisan/poster, rak buku, lantai/paving dari atas, meja penuh barang dari atas | Dinding polos, gorden, langit-langit, langit, kaca, layar |
| **Putar badan/HP ±30° di tempat** tanpa melangkah (paling gampang berhasil), atau bergeser sejajar dinding | Melangkah menyamping di depan objek 3D yang dekat (bayangan ganda) |
| Overlap **30–50%** antar foto | Foto tanpa overlap |
| Kamera **belakang**, 1×, eksposur dikunci (tahan jari di layar) | Selfie / wajah / orang bergerak di area overlap |

**Uji paling gampang:** berdiri di satu titik menghadap dinding bertekstur → foto →
putar ±30° ke kanan tanpa melangkah → foto → kirim keduanya.

---

## 7. Hasil: folder sesi dan perbandingan V0 vs V3

Setiap kali `watch` atau `playback` dijalankan, semua hasil masuk ke **satu folder**:

```
UAV-Live-Stitching/results/sessions/<tanggal_jam>_<mode>_<versi>/
├── mosaic.jpg       mosaik (diperbarui tiap foto)
├── dashboard.jpg    tampilan GCS terakhir (untuk laporan)
├── photos.csv       satu baris per foto: waktu tiap tahap, fitur, match, inlier, status
├── summary.txt      jumlah foto per kamera, median latensi, Tmax MET / NOT MET
├── phone1/          salinan foto asli kamera 1
└── phone2/          salinan foto asli kamera 2
```

`results/sessions/` **tidak ikut ke git** (berisi foto pribadi).

**Perbandingan adil V0 vs V3** (input identik): replay folder sesi tadi.

```bash
S=results/sessions/<tanggal_jam>_watch_V3
for v in V0 V3; do
  uav_stitch --mode playback --set $S --interval 2 --version $v --sift-features 2000 --no-display
done
# hasil: results/sessions/<...>_playback_V0/ dan <...>_playback_V3/
```

Kolom penting di `photos.csv`:

| Kolom | Arti |
|---|---|
| `process_ms` | SIFT + matching + RANSAC + compose (dibandingkan dengan **Tmax**) |
| `acquire_ms` | file mulai terlihat → selesai ditulis + di-decode |
| `queue_ms` | menunggu giliran diproses |
| `e2e_ms` | file terlihat → mosaik diperbarui |
| `capture_to_mosaic_ms` | waktu foto diambil (EXIF) → mosaik (butuh jam HP & laptop sinkron) |
| `gemm_ms`, `match_ms` | kernel yang dioptimasi / seluruh matcher |
| `features`, `matches`, `inliers`, `reproj_err_px` | kualitas (harus mirip antara V0 dan V3) |

Mode lain:
```bash
uav_stitch --mode photos --dir <folder_foto> --version V3          # satu folder, urut nama file
uav_stitch --mode static --img1 a.jpg --img2 b.jpg --repeat 10 --version V3   # 2 foto, median 10 run
```

---

## 8. Benchmark kernel dan grafik

**Kondisi:** charger terpasang, power mode *Best performance*, aplikasi lain ditutup
(**termasuk Docker Desktop**), thread ≤ jumlah core fisik.

```bash
./build-wsl/benchmark_gemm                         # ukuran 64..2000, thread 1,2,4,..,core fisik
python3 scripts/make_charts.py                     # grafik dari results/benchmark.csv
bash scripts/sift_sweep.sh foto1.jpg foto2.jpg "V0 V3" "500 1000 2000 4000 0" "800 1200 1600"
bash scripts/run_demo.sh                           # build + test + benchmark + demo + grafik
```

| Output | Isi |
|---|---|
| `results/benchmark.csv` | median 20 run per versi/ukuran/thread, GFLOP/s, `speedup_vs_v0`, `thread_speedup`, `efficiency_pct`, `max_abs_diff_vs_v0` |
| `results/benchmark_env.txt` | CPU, core, AVX2, compiler, flag kernel, tanggal |
| `results/chart_speedup.png`, `chart_steps.png`, `chart_threads_*.png` | speedup kumulatif, kontribusi tiap langkah, thread scaling |
| `results/sift_sweep.csv` | efek batas fitur SIFT dan lebar foto terhadap waktu dan kualitas |

---

## 9. Hasil sementara

> Diukur 2026-11-28 di i7-10750H (6 core), WSL Ubuntu 24.04, GCC 13.3, OpenCV 4.6,
> **dengan Docker masih berjalan** (variasi antar-run sampai ±30%). Harus diulang
> dengan kondisi bagian 8 dan foto HP asli sebelum dikutip di laporan.

| Metrik | Nilai |
|---|---|
| Kernel M=N=500 | V0 30.4 ms → V1 17.3 ms (1.8×) → V2 3.2 ms (5.5×) → V3@6t 1.20 ms (2.6×) = **25×** |
| Kernel M=N=2000 | V0 479 ms → V1 268 ms (1.8×) → V2 59 ms (4.5×) → V3@6t 17.0 ms (3.5×) = **28×**, 60 GFLOP/s |
| Pipeline, ~4000 fitur | GEMM V0 ≈ 1.9 s → V3 ≈ 70 ms; SIFT ≈ 130–180 ms |
| Sesi foto (sintetis, ~8000 fitur) | V0 ≈ 8 s per foto (**NOT MET**) vs V3 ≈ 0.6 s (**MET**, Tmax 1 s) |
| Foto HP asli (Samsung, di-downscale ke 1600×1200), 2000 fitur | SIFT ≈ 400 ms, proses ≈ 410 ms (baru 1 sampel) |
| Kualitas | matcher = BFMatcher 100%; panorama V0 dan V3 identik byte per byte |

Temuan yang perlu dibahas di laporan:
- **V0→V1 hanya ±1.8×**: V0 terutama tertahan oleh rantai penjumlahan serial, bukan hanya cache miss.
- **OpenCV BFMatcher masih lebih cepat** dari matcher V3 kita, karena bagian setelah GEMM (D² + cari tetangga terdekat) masih serial.
- **Batas fitur SIFT tidak mempercepat SIFT** (OpenCV tetap mendeteksi semua titik); yang mempercepat SIFT adalah **mengecilkan foto** (`--max-width`). Batas fitur mempercepat **matching**.
- Bottleneck **tergantung versi**: dengan V0 bottleneck-nya GEMM; dengan V3 bottleneck-nya SIFT (hukum Amdahl).

---

## 10. Opsi CLI lengkap

| Opsi | Keterangan |
|---|---|
| `--mode watch\|playback\|photos\|static\|live` | foto live / replay sesi / folder foto / 2 foto / video lama (default `live`) |
| `--in <folder>` | watch: satu folder bersama, kamera dibedakan via EXIF |
| `--in1 <folder> --in2 <folder>` | watch: satu folder per kamera (default `data/incoming/phone1`, `phone2`) |
| `--phone1-model S`, `--phone2-model S` | potongan nama model HP untuk mode `--in` |
| `--include-existing` | ikut proses file yang sudah ada saat program mulai |
| `--stale <s>` | detik tanpa foto sebelum status STALE (default 10) |
| `--queue <N>` | kapasitas antrean per kamera, foto tertua dibuang bila penuh (default 8) |
| `--order capture\|arrival` | urutan antar-kamera: waktu foto (EXIF) atau waktu tiba (default capture) |
| `--set <nama\|folder>`, `--interval <s>`, `--offset2 <s>` | playback |
| `--session-dir <folder>`, `--no-save-photos` | lokasi hasil sesi / jangan salin foto |
| `--max-photos N`, `--duration S` | berhenti setelah N foto / S detik |
| `--version V0\|V1\|V2\|V3` | versi GEMM (default V0) |
| `--matcher gemm\|baseline` | matcher custom / OpenCV BFMatcher (default gemm) |
| `--threads N` | thread OpenMP untuk V3 (default = core fisik) |
| `--sift-features N` | batas fitur SIFT (default 0 = tanpa batas; disarankan 2000–4000) |
| `--max-width PX` | downscale foto sebelum SIFT (default 1600) |
| `--attempts N` | jumlah foto acuan yang dicoba per foto baru (default 3) |
| `--dir`, `--img1 --img2`, `--repeat N`, `--append-summary f` | mode photos / static |
| `--out`, `--csv` | lokasi mosaik / CSV (default di folder sesi) |
| `--cam1 --cam2`, `--frames N`, `--max-skew-ms` | mode `live` (video lama) |
| `--no-display` | tanpa jendela; lihat `dashboard.jpg` di folder sesi |
| `--help` | bantuan |

---

## 11. Troubleshooting

Semua di bawah ini **benar-benar terjadi** saat kami menguji.

| Gejala | Penyebab → solusi |
|---|---|
| `cannot execute binary file: Exec format error` | Menjalankan binary Linux dari Git Bash. Pakai `bash scripts/uav.sh ...` atau masuk `wsl` dulu (bagian 4). |
| phone2 tetap `waiting` padahal sudah foto | Program dijalankan dengan perintah lama yang tidak memantau folder itu. Tekan `q`, jalankan ulang dengan `--in2 ".../Camera Roll"`, lalu **ambil foto baru** (foto lama diabaikan). |
| Foto HP terkirim tapi tidak terdeteksi | Folder tujuan LocalSend salah / masuk subfolder. Cek `data/incoming/`. File yang sudah ada sebelum program jalan butuh `--include-existing`. |
| LocalSend menampilkan *Error* laptop → HP | Arah kebalikan, tidak dipakai. Kirim dari HP ke laptop. |
| HP tidak melihat laptop di LocalSend | Wi-Fi memblokir antar-perangkat (kampus/hotel) atau firewall. Pakai hotspot HP, profil **Private**, izinkan LocalSend. Kalau masih tidak muncul, kirim ke **IP laptop** (`ipconfig` di PowerShell). |
| `too_few_inliers` / `too_few_matches` | Overlap kurang, objek polos, wajah/orang, atau beda posisi jauh. Lihat bagian 6. |
| Status `STALE` merah | Tidak ada foto baru > 10 detik. Normal saat uji manual; pakai `--stale 60`. |
| Judul dashboard tiba-tiba `V0` | Tombol `0` tertekan (ganti versi live). Tekan `3` untuk kembali ke V3. |
| Semua foto masuk phone1 | Foto tanpa EXIF (screenshot / dari WhatsApp) atau dua HP model sama. Kirim foto asli dari LocalSend; pakai `--phone1-model`/`--phone2-model` atau dua folder. |
| `cannot decode ... (HEIC ...)` | Kamera masih HEIF/HEIC → ubah ke JPEG (bagian 2.3). |
| Mosaik berbayang ganda | Parallax: objek 3D dekat. Foto bidang datar atau putar di tempat. |
| Sangat lambat / memori habis | Fitur tanpa batas bisa > 10.000 per foto. Pakai `--sift-features 2000`. V0 memang lambat (itu yang mau ditunjukkan). |
| Jendela tidak muncul | WSLg tidak aktif → `--no-display`, buka `dashboard.jpg` di folder sesi. |
| `capture_to_mosaic_ms` negatif / aneh | Jam HP / laptop / WSL tidak sinkron. Jalankan `wsl --shutdown` di PowerShell lalu buka WSL lagi. Metrik lain tidak terpengaruh. |
| LocalSend error port | Port 53317 bentrok dengan Hyper-V/WSL → ganti port di Settings LocalSend. |
| Garis merah `opencv2/...` di VS Code | Hanya IntelliSense Windows; build di WSL tetap benar. |

---

## 12. Catatan teknis

### Model real-time (per foto)

n kamera, masing-masing f foto/detik → laju kedatangan λ = n·f, deadline
**Tmax = 1/(n·f)**. Dengan 2 kamera dan 1 foto tiap 2 detik: **Tmax = 1.0 s**.
Kalau waktu proses T > Tmax, backlog bertambah (λ − 1/T) foto per detik.
(Model per-pasang Tmax = 1/f tidak dipakai — jangan dicampur.)

### Ablation V0–V3 (satu teknik per langkah)

B (N×128) di-transpose **sekali** menjadi Bᵀ (128×N), di luar kernel dan diukur terpisah.

| Versi | Loop | Akses inner loop | Perubahan |
|---|---|---|---|
| V0 | i-j-k | `Bt[k*N+j]`, stride N | baseline |
| V1 | i-k-j | `Bt[k*N+j]` dan `S[i*N+j]`, stride 1 | urutan loop saja |
| V2 | i-k-j | sama, 8 float per instruksi (AVX2 FMA) | + SIMD saja |
| V3 | i-k-j | sama, baris i dibagi ke thread (`schedule(static)`) | + OpenMP saja |

V0/V1 dikompilasi dengan `-fno-tree-vectorize`; hanya `gemm_v2.cpp`/`gemm_v3.cpp`
yang mendapat `-mavx2 -mfma`, sisanya baseline x86-64, dan AVX2 dicek saat runtime.
Jangan build dengan `-march=native`.

### Alur foto di mode watch

Satu thread per kamera memantau folder → menunggu file **selesai ditulis** (ukuran
stabil + penanda akhir JPEG/PNG) → decode (orientasi EXIF) + downscale → antrean
per kamera. Thread pemroses mengambil foto paling awal (waktu EXIF) dari kedua
antrean → SIFT → matching GEMM → RANSAC → warp + blend ke mosaik. Foto baru
dicocokkan dulu ke foto terakhir dari kamera yang sama, lalu ke foto terbaru lain.

Detail arsitektur: [`UAV-Live-Stitching/docs/architecture.md`](UAV-Live-Stitching/docs/architecture.md).

### Build di MSYS2 (alternatif, belum diuji ulang)

```bash
pacman -S --needed mingw-w64-ucrt-x86_64-{toolchain,cmake,ninja,opencv,qt6-base}
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$MSYSTEM_PREFIX
cmake --build build
```
Jalankan dari terminal **MSYS2 UCRT64**. Kalau exit code `0xC0000135` (DLL not found),
cek antivirus yang meng-karantina DLL MSYS2/Qt.

### Mode video lama (`--mode live`)

Masih ada untuk kompatibilitas (webcam index, `file:video.avi`, atau URL IP Webcam),
sekarang dengan pairing waktu antar-kamera (`--max-skew-ms`) dan file diputar sesuai
FPS aslinya. Tidak dipakai untuk laporan.

---

## 13. Struktur proyek

```
camera-stiching/
├── README.md                    panduan ini
├── CARA_RUN.md                  ringkasan perintah
└── UAV-Live-Stitching/
    ├── CMakeLists.txt
    ├── config/config.h          threshold, model real-time, default
    ├── include/ + src/
    │   ├── camera/              photo_source (watcher + playback), photo_queue, exif,
    │   │                        video_stream, frame_buffer (video lama)
    │   ├── vision/              sift_extractor, feature_matcher, homography,
    │   │                        panorama (Mosaic), stitch_pipeline (StitchPipeline, MosaicBuilder)
    │   ├── optimization/        gemm.h, gemm_v0..v3.cpp, gemm_common.cpp (dispatch, transpose, D²)
    │   ├── evaluation/          benchmark, sysinfo, dashboard (tampilan GCS)
    │   └── main.cpp             semua mode
    ├── tests/                   gemm_test, matcher_test, test_stitch, test_mosaic,
    │                            test_photo_source, benchmark_gemm
    ├── scripts/                 uav.sh (jalankan dari Windows), run_demo.sh, check_dispatch.sh,
    │                            simulate_phones.sh, sift_sweep.sh, make_charts.py
    ├── data/                    left/right.jpg (sintetis), incoming/ (foto masuk, tidak di-git),
    │                            sets/ (set foto untuk playback)
    ├── results/                 benchmark.csv, grafik, sessions/ (tidak di-git)
    └── docs/                    panduan_uji_hp.md, architecture.md, final_report.md (lama)
```
