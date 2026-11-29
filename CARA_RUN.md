# Cara Run — UAV Live Stitching (branch `DonnyChange`)

Repo: https://github.com/Lamberto673/camera-stiching (folder `UAV-Live-Stitching/`)

```
HP 1 ─LocalSend─┐
                ├─► data/incoming/ ─► uav_stitch --mode watch --in data/incoming
HP 2 ─LocalSend─┘   (1 folder)         ├─ HP dibedakan dari model kamera (EXIF)
                                       ├─ jendela "UAV GCS" + mosaik
                                       └─ results/sessions/...
```

---

## 1. Clone

```bash
git clone -b DonnyChange https://github.com/Lamberto673/camera-stiching.git
cd camera-stiching/UAV-Live-Stitching
```

## 2. Install dependency (WSL Ubuntu, sekali saja)

```bash
sudo apt update
sudo apt install build-essential cmake ninja-build libopencv-dev
```

> Butuh OpenCV >= 4.4, CMake >= 3.20, CPU dengan AVX2 + FMA (kalau tidak ada, otomatis fallback ke skalar).

## 3. Build + test

```bash
cmake -S . -B build-wsl -DCMAKE_BUILD_TYPE=Release
cmake --build build-wsl -j
ctest --test-dir build-wsl --output-on-failure      # semua harus PASS
```

## 4. Run dengan LocalSend (cara utama)

### 4a. Setup LocalSend (sekali saja)

**Laptop:**
1. Install LocalSend (localsend.org, atau di PowerShell: `winget install LocalSend.LocalSend`).
2. Settings → **Save to folder** → arahkan ke folder `data/incoming` di repo ini.
   - Kalau repo ada di drive C dan build di WSL: pilih `C:\...\UAV-Live-Stitching\data\incoming`
     (di WSL folder itu = `/mnt/c/.../UAV-Live-Stitching/data/incoming`).
3. Aktifkan **Quick Save** (terima otomatis tanpa konfirmasi).
4. Windows Firewall: izinkan LocalSend di jaringan **Private** (port 53317 TCP+UDP).

**Kedua HP:**
1. Install LocalSend.
2. Kamera format **JPEG** (iPhone: Settings → Camera → Formats → *Most Compatible*).
3. Lensa 1×, landscape, *date & time* otomatis ON.

**Jaringan:** laptop + 2 HP harus di Wi-Fi yang sama. Wi-Fi kampus/hotel sering memblokir
antar-perangkat, jadi paling aman pakai **hotspot HP 1**, lalu sambungkan laptop dan HP 2 ke situ.

### 4b. Jalankan

```bash
./build-wsl/uav_stitch --mode watch --in data/incoming --version V0
```
(untuk demo cepat: `--version V3 --sift-features 2000`)

Kirim foto dari HP 1 dulu, lalu dari HP 2. Di terminal harus muncul:
```
[source] camera "<model HP 1>" -> phone1
[source] camera "<model HP 2>" -> phone2
```

### Catatan penting mode `--in`

- HP dibedakan dari **model kamera di EXIF**: model pertama yang masuk jadi phone1, model kedua jadi phone2.
- **Foto tanpa EXIF selalu masuk phone1.** Jangan kirim screenshot atau foto hasil WhatsApp
  (EXIF-nya sudah hilang). Kirim foto asli dari galeri/kamera.
- **Dua HP dengan model sama** akan masuk phone1 semua. Solusinya:
  ```bash
  ./build-wsl/uav_stitch --mode watch --in data/incoming --version V0 \
    --phone1-model SM-G996 --phone2-model <potongan model HP 2>
  ```
- LocalSend harus menyimpan file **langsung** di `data/incoming/`, bukan di subfolder.
- Foto pertama yang masuk jadi referensi mosaik, jadi foto HP 2 harus **overlap ±30–50%** dengannya.
- Foto yang **sudah ada** di folder sebelum program jalan akan diabaikan. Kalau mau ikut diproses, tambahkan `--include-existing`.
- Kalau jendela tidak muncul (WSLg mati): tambahkan `--no-display`, lalu lihat `dashboard.jpg` di folder sesi.

### 4c. Alternatif: 2 folder (tanpa LocalSend / taruh manual)

```bash
./build-wsl/uav_stitch --mode watch --version V0
```
Foto di `data/incoming/phone1/` jadi HP 1, foto di `data/incoming/phone2/` jadi HP 2.
Mode ini tidak butuh EXIF.

### Tombol di jendela GCS

| Tombol | Fungsi |
|---|---|
| `0`–`3` | ganti versi GEMM V0–V3 saat berjalan |
| `b` | ganti matcher (GEMM ↔ OpenCV BFMatcher) |
| `r` | reset mosaik |
| `s` | simpan |
| `q` | keluar (ringkasan dicetak di terminal) |

---

## 5. Variasi command

**Demo cepat LocalSend (V3 + batas fitur):**
```bash
./build-wsl/uav_stitch --mode watch --in data/incoming --version V3 --sift-features 2000
```

**Tes tanpa HP (simulator):**
```bash
# siapkan set sintetis
./build-wsl/mosaic_test /tmp/views
mkdir -p /tmp/set/phone1 /tmp/set/phone2
cp /tmp/views/view_0.png /tmp/set/phone1/001.png; cp /tmp/views/view_2.png /tmp/set/phone1/002.png
cp /tmp/views/view_1.png /tmp/set/phone2/001.png; cp /tmp/views/view_3.png /tmp/set/phone2/002.png

# terminal 1
./build-wsl/uav_stitch --mode watch --version V3
# terminal 2: kirim foto tiap 2 detik
bash scripts/simulate_phones.sh /tmp/set 2
```

**Dua foto statis (offline):**
```bash
./build-wsl/uav_stitch --mode static --img1 data/left.jpg --img2 data/right.jpg \
  --out results/pano.jpg --version V3
```

**Replay sesi (bandingkan V0 vs V3 dengan input sama):**
```bash
S=results/sessions/<tanggal_jam>_watch_V0
for v in V0 V3; do
  ./build-wsl/uav_stitch --mode playback --set $S --interval 2 --version $v \
    --sift-features 2000 --no-display
done
```

**Semua sekaligus (build, test, benchmark, chart):**
```bash
bash scripts/run_demo.sh
```

---

## 6. Opsi penting

| Opsi | Arti | Default |
|---|---|---|
| `--version V0\|V1\|V2\|V3` | versi kernel GEMM | V0 |
| `--matcher gemm\|baseline` | matcher custom / OpenCV | gemm |
| `--threads N` | thread OpenMP (hanya V3) | jumlah core fisik |
| `--sift-features N` | batas fitur SIFT (0 = tak terbatas) | 0 |
| `--max-width PX` | downscale foto sebelum SIFT | 1600 |
| `--in1 D --in2 D` | folder per HP | `data/incoming/phone1`, `phone2` |
| `--in D` | satu folder bersama | – |
| `--include-existing` | proses file yang sudah ada | off |
| `--no-display` | tanpa jendela | off |
| `--help` | daftar lengkap | – |

---

## 7. Hasil sesi

```
results/sessions/<tanggal_jam>_watch_<versi>/
├── mosaic.jpg      mosaik akhir
├── dashboard.jpg   tampilan GCS terakhir
├── photos.csv      data per foto (process_ms, gemm_ms, inliers, ...)
├── summary.txt     ringkasan + Tmax MET/NOT MET
├── phone1/         salinan foto HP 1
└── phone2/         salinan foto HP 2
```

---

## 8. Troubleshooting singkat

| Gejala | Solusi |
|---|---|
| Foto tidak terdeteksi | Cek folder tujuan LocalSend = `data/incoming` (bukan subfolder). File lama butuh `--include-existing`. |
| Semua foto masuk phone1 | Foto tanpa EXIF / model HP sama, jadi pakai `--phone1-model` dan `--phone2-model`. |
| HP tidak melihat laptop di LocalSend | Beda jaringan / client isolation / firewall, jadi pakai hotspot HP dan izinkan LocalSend (Private). |
| LocalSend error port | Port 53317 bentrok dengan Hyper-V/WSL, jadi ganti port di pengaturan LocalSend. |
| `skipped: too_few_matches / too_few_inliers` | Overlap kurang / objek polos / blur. |
| Bayangan ganda di mosaik | Parallax, jadi foto bidang datar atau putar HP di tempat. |
| `cannot decode ... HEIC` | iPhone: Settings → Camera → Formats → Most Compatible. |
| Sangat lambat / memori habis | Pakai `--sift-features 2000` sampai `4000`. |
| Jendela tidak muncul | `--no-display`, lihat `dashboard.jpg`. |

Panduan lengkap uji 2 HP: `docs/panduan_uji_hp.md`
