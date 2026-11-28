# UAV Live Stitching — Real-Time Image Stitching dengan Optimasi CPU

Pipeline image-stitching real-time untuk **dua kamera (simulasi UAV)** dengan
custom matcher deskriptor berbasis **GEMM**, dioptimasi lewat **loop reordering
(i-k-j)**, **AVX2 SIMD**, dan **OpenMP** — murni berjalan di **CPU** (tanpa GPU/CUDA).

Dua smartphone mensimulasikan dua UAV; laptop bertindak sebagai Ground Control
Station (GCS) yang menggabungkan kedua stream menjadi panorama horizontal yang
terus diperbarui.

---

## Daftar isi

1. [Hasil ringkas](#hasil-ringkas)
2. [Persyaratan](#persyaratan)
3. [Instalasi toolchain dari nol](#instalasi-toolchain-dari-nol)
4. [Build](#build)
5. [Test](#test)
6. [Menjalankan program](#menjalankan-program)
   - [Opsi A — file video (tanpa HP)](#opsi-a--file-video-tanpa-hp)
   - [Opsi B — webcam USB](#opsi-b--webcam-usb)
   - [Opsi C — 2 smartphone via Wi-Fi (skenario UAV)](#opsi-c--2-smartphone-via-wi-fi-skenario-uav)
   - [Static stitch (offline)](#static-stitch-offline)
7. [Benchmark & grafik](#benchmark--grafik)
8. [Opsi CLI](#opsi-cli)
9. [Struktur proyek](#struktur-proyek)
10. [Troubleshooting](#troubleshooting)

---

## Hasil ringkas

| Metrik | Nilai |
|---|---|
| Versi optimasi | V0 (i-j-k) · V1 (i-k-j) · V2 (AVX2+FMA) · V3 (AVX2+FMA+OpenMP) |
| Speedup kernel (M=N=500, K=128) | **V3 = 41.8×** vs V0 (119 GFLOP/s) |
| Speedup pipeline (live, ~4000 deskriptor) | **V3 = 10.1×** vs V0 (284 ms vs 2872 ms) |
| Kualitas matching | **100% identik** dengan OpenCV BFMatcher |
| Reprojection error | **0.041 px**, sama antara V0 dan V3 |

Dokumentasi lengkap: [`docs/final_report.md`](docs/final_report.md).

---

## Persyaratan

- **CPU x86-64 dengan AVX2 + FMA** (mis. Intel Haswell ke atas, i7-10700, dst).
  Program mengecek AVX2/FMA saat runtime dan otomatis fallback ke skalar bila tidak ada.
- **Windows 10/11** (atau Linux dengan GCC; perintah di sini untuk Windows/MSYS2).
- **MSYS2** (menyediakan GCC, CMake, Ninja, OpenCV, OpenMP, Qt6 dalam satu ekosistem).
- **2 smartphone Android** dengan app **"IP Webcam"** (hanya untuk Opsi C).

---

## Instalasi toolchain dari nol

### 1. Install MSYS2

1. Unduh installer dari <https://www.msys2.org> atau
   <https://github.com/msys2/msys2-installer/releases/latest/download/msys2-x86_64-latest.exe>.
2. Jalankan installer → install ke `C:\msys64`.
   - Jika **tidak punya hak admin**, install ke direktori user, mis. `C:\Users\<kamu>\msys64`
     (semua perintah di bawah tinggal sesuaikan path-nya).
3. Setelah selesai, buka **"MSYS2 UCRT64"** dari Start Menu (terminal `ucrt64.exe`).

### 2. Install toolchain + OpenCV + Qt6

Jalankan di terminal MSYS2 UCRT64 (atau lewat bash):

```bash
pacman -Syu --noconfirm
pacman -S --noconfirm --needed \
  mingw-w64-ucrt-x86_64-toolchain \
  mingw-w64-ucrt-x86_64-cmake \
  mingw-w64-ucrt-x86_64-ninja \
  mingw-w64-ucrt-x86_64-opencv \
  mingw-w64-ucrt-x86_64-qt6-base
```

> **Catatan:** repo ini memakai **OpenCV 5.0**, yang nama modul CMake-nya berubah
> (`features2d` → `features`, `calib3d` → `calib`/`geometry`) dan `highgui`-nya
> dibangun di atas Qt6 (karena itu `qt6-base` ikut diinstall). `CMakeLists.txt`
> sudah disesuaikan untuk ini.

### 3. Verifikasi

```bash
g++ --version      # GCC (16.x)
cmake --version    # CMake (4.x)
```

---

## Build

Dari root proyek, di terminal **MSYS2 UCRT64**:

```bash
cd /c/Users/USER/Documents/UAV-Live-Stitching
export PATH=/ucrt64/bin:$PATH
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/ucrt64
cmake --build build
```

Hasil: `build/uav_stitch.exe`, `build/benchmark_gemm.exe`, plus test `.exe`.

> Kalau pakai install MSYS2 di lokasi lain, ganti `/ucrt64` sesuai path MSYS2-mu
> (mis. `/c/Users/kamu/msys64/ucrt64`).

---

## Test

```bash
ctest --test-dir build --output-on-failure
```

| Test | Yang dicek |
|---|---|
| `gemm_test` | V0–V3 ekuivalen secara numerik vs referensi double-precision |
| `matcher_test` | matcher GEMM kustom = 100% overlap dengan BFMatcher |
| `stitch_test` | static stitching end-to-end (SIFT→match→RANSAC→warp+blend) |

---

## Menjalankan program

Selalu jalankan dari terminal **MSYS2 UCRT64** (bukan Command Prompt biasa),
supaya DLL OpenCV/Qt/GCC ketemu. `export PATH=/ucrt64/bin:$PATH` sudah dilakukan.

Semua contoh di bawah dijalankan dari root proyek.

### Opsi A — file video (tanpa HP)

Cara tercepat untuk memastikan semuanya jalan. Dua file video uji sudah tersedia
(`data/left.avi`, `data/right.avi`; bila belum ada, lihat catatan di bawah).

```bash
./build/uav_stitch --mode live \
  --cam1 "file:data/left.avi" --cam2 "file:data/right.avi" --version V3
```

Tekan **`q`** di jendela panorama untuk keluar.

> **Catatan:** bila `data/*.avi` belum ada, buat dari gambar contoh dengan ffmpeg:
> ```bash
> ffmpeg -y -loop 1 -i data/left.jpg  -t 3 -r 10 -c:v mjpeg data/left.avi
> ffmpeg -y -loop 1 -i data/right.jpg -t 3 -r 10 -c:v mjpeg data/right.avi
> ```

### Opsi B — webcam USB

```bash
./build/uav_stitch --mode live --cam1 "0" --cam2 "1" --version V3
```

`"0"` dan `"1"` = indeks perangkat kamera. Bila hanya ada satu webcam, kedua
argumen boleh menunjuk ke perangkat yang sama (`"0"` dan `"0"`) sekadar untuk uji.

### Opsi C — 2 smartphone via Wi-Fi (skenario UAV)

Ini adalah skenario demo sesungguhnya: dua HP mensimulasikan dua UAV, laptop
menerima kedua stream dan menyatukannya menjadi panorama.

**Langkah:**

1. Install app **"IP Webcam"** (oleh Pavel Khlebovich) di **kedua HP Android**.
2. Di masing-masing HP: buka app → **Start server**.
   - Akan muncul alamat, mis. `http://192.168.1.10:8080` (HP-1) dan
     `http://192.168.1.11:8080` (HP-2).
3. Pastikan **laptop dan kedua HP berada di Wi-Fi yang sama**.
4. **Uji dulu di browser laptop**: buka `http://192.168.1.10:8080/video`.
   - Bila video MJPEG tampil → stream siap. (Bila tidak, cek izin firewall/network.)
5. Jalankan program:

```bash
./build/uav_stitch --mode live \
  --cam1 "http://192.168.1.10:8080/video" \
  --cam2 "http://192.168.1.11:8080/video" \
  --version V3
```

**Tips demo yang baik:**
- Arahkan kedua HP ke area yang **saling tumpang-tindih** (overlap cukup, ±50%).
- Posisikan HP **diam** (statis) dulu untuk demo pertama — homografi lebih stabil.
- Tampilan menunjukkan: FPS, latensi, jumlah fitur/match/inlier, reprojection
  error, dan status tiap kamera.

### Static stitch (offline)

Untuk validasi cepat dari dua gambar (bukan video):

```bash
./build/uav_stitch --mode static \
  --img1 data/left.jpg --img2 data/right.jpg \
  --out results/pano.jpg --version V3
```

---

## Benchmark & grafik

### Benchmark kernel GEMM

```bash
./build/benchmark_gemm
```

Menghasilkan `results/benchmark.csv` (V0–V3, ukuran 64/128/256/500, thread 1/2/4/8,
20 repetisi, median, GFLOP/s, speedup, efisiensi).

### Grafik performa

```bash
python scripts/make_charts.py
```

Membutuhkan Python dengan `pandas` + `Pillow`. Menghasilkan:
- `results/chart_speedup.png` — speedup tiap versi vs ukuran deskriptor.
- `results/chart_threads.png` — thread-scaling V3.

### Demo satu-perintah

```bash
bash scripts/run_demo.sh
```

Menjalankan: build → test → benchmark → static stitch (V3) → live demo (file source)
→ grafik.

---

## Opsi CLI

| Opsi | Keterangan |
|---|---|
| `--mode static\|live` | Mode offline / live (default `live`) |
| `--version V0\|V1\|V2\|V3` | Versi optimasi GEMM (default `V0`) |
| `--matcher gemm\|baseline` | Matcher GEMM kustom / OpenCV BFMatcher (default `gemm`) |
| `--threads <N>` | Jumlah thread OpenMP untuk V3 |
| `--cam1 <spec>` / `--cam2 <spec>` | Sumber video: indeks webcam, `file:<path>`, atau `http(s)://URL` |
| `--img1` / `--img2` | Gambar input (mode static) |
| `--out <path>` | Output panorama (mode static) |
| `--frames <N>` | Proses N pasang frame lalu berhenti (0 = tanpa batas) |
| `--no-display` | Tanpa jendela (headless, untuk CI/test) |
| `--help` | Bantuan |

---

## Struktur proyek

```
UAV-Live-Stitching/
├─ CMakeLists.txt            build script
├─ README.md                 panduan ini
├─ config/config.h           konstanta konfigurasi (threshold, benchmark, dst)
├─ include/
│   ├─ camera/               frame_buffer.h, video_stream.h
│   ├─ vision/               sift_extractor, feature_matcher, homography, panorama
│   ├─ optimization/gemm.h   antarmuka GEMM V0-V3
│   └─ evaluation/benchmark.h
├─ src/
│   ├─ main.cpp              aplikasi (static + live)
│   ├─ camera/  vision/  optimization/  evaluation/
├─ tests/                    gemm_test, matcher_test, stitch_test, benchmark_gemm
├─ scripts/                  run_demo.sh, make_charts.py
├─ data/                     gambar & video contoh
├─ results/                  panorama, benchmark.csv, grafik
└─ docs/                     architecture.md, final_report.md
```

---

## Troubleshooting

| Gejala | Solusi |
|---|---|
| Exit code `0xC0000135` (DLL not found) | Antivirus (mis. **Avira**) meng-quarantine DLL MSYS2/Qt. **Restore** dari karantina dan tambah **exclusion** untuk `C:\msys64` (atau lokasi MSYS2-mu) dan folder proyek. |
| `imshow`/`waitKey` tidak muncul | Butuh sesi desktop. Jalankan **tanpa** `--no-display`; untuk CI/test pakai `--no-display`. |
| Kamera webcam tidak terbaca | Coba indeks lain (`0`, `1`, …), atau pakai `file:` / URL. |
| Stream HP tidak tampil di browser | Cek Wi-Fi sama, cek URL `/video`, cek firewall, restart server app IP Webcam. |
| `python make_charts.py` gagal | Install `pip install pandas pillow`, atau lewati (grafik opsional). |

---

## Catatan real-time

Model pemrosesan: **satu panorama per pasang frame** (dua stream 15 FPS → target
15 panorama/detik → deadline **66.7 ms**). Pada ~4000 deskriptor, bottleneck adalah
**ekstraksi SIFT (~240 ms, disediakan OpenCV)**, bukan matcher GEMM. Detail analisis
dan rekomendasi implementasi UAV nyata ada di [`docs/final_report.md`](docs/final_report.md).
