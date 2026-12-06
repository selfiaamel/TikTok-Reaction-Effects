# Reactions Webcam (efek reaksi ala iPhone)

Aplikasi webcam real-time yang memunculkan 8 efek reaksi (hujan, hati, laser disko,
kembang api, balon, konfeti, jempol atas/bawah). Tubuh kamu dipisahkan dari latar
(*person segmentation*), jadi laser dan kembang api tampil **di belakang badan**,
sedangkan hujan, hati, dan konfeti tampil di depan.

Efek dipicu dengan **gestur tangan** atau tombol `1`–`8`.
Dibuat dengan Python, MediaPipe, OpenCV, dan NumPy.

## Yang dibutuhkan

- Windows 10/11 (belum diuji di macOS atau Linux)
- [Python 3.12](https://www.python.org/downloads/). Versi 3.14 belum didukung MediaPipe
- [Git](https://git-scm.com/downloads)
- Webcam: webcam bawaan laptop, webcam USB, atau HP lewat aplikasi seperti
  [Iriun](https://iriun.com) (opsional)
- Koneksi internet saat instalasi dan saat pertama kali dijalankan

## Mulai cepat

Jalankan di PowerShell, satu per satu.

**1. Ambil kodenya**

```powershell
git clone https://github.com/darvaaph/trend-reaksi-tiktok.git
```

```powershell
cd trend-reaksi-tiktok
```

**2. Buat virtual environment dan pasang library** (cukup sekali)

```powershell
py -3.12 -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**3. Jalankan**

```powershell
.\.venv\Scripts\python.exe main.py
```

Saat pertama kali dijalankan, model MediaPipe diunduh otomatis ke folder `models/`.

**4. Coba efeknya**

1. Klik jendela **Reactions** dulu. Tombol keyboard hanya terbaca kalau jendela itu aktif.
2. Tekan `1`–`8`, atau tahan salah satu [gestur](#gestur) di depan kamera.
3. Tekan `d` untuk melihat kerangka tangan dan pose yang terbaca.
4. Tekan `q` untuk keluar.

Pastikan kamera tidak sedang dipakai aplikasi lain (Zoom, Teams, OBS, atau jendela Reactions
yang lain).

## Memilih kamera dan opsi lain

Daftar kamera dicetak di terminal saat aplikasi mulai. Secara default dipilih kamera pertama
yang bukan "OBS Virtual Camera". Contoh memilih Iriun:

```powershell
.\.venv\Scripts\python.exe main.py --camera iriun
```

| Opsi | Fungsi |
| --- | --- |
| `--camera iriun` / `--camera 1` | Pilih kamera berdasarkan sebagian nama atau nomor |
| `--width 960 --height 540` | Minta resolusi lain (default 1280×720) |
| `--people 1` | Mode satu orang, pelacakan tangan lebih ringan |
| `--fps 30` | Laju render. Efek tetap mulus walaupun kamera mengirim frame lebih lambat |
| `--no-mirror` | Gambar tidak dibalik seperti cermin |
| `--no-seg` | Mulai dengan segmentasi mati |
| `--no-gestures` | Hanya tombol keyboard, tanpa pelacakan tangan |
| `--mjpg` | Untuk webcam USB biasa (lebih cepat). Jangan dipakai di Iriun/OBS: gambar rusak |

## Gestur

Tahan gestur sampai progress bar di bawah layar penuh.

| Gestur | Efek | Ditahan |
| --- | --- | --- |
| 👎👎 dua jempol ke bawah | Stormy Rain | 0,5 s |
| 🫶 hati dua tangan (ujung telunjuk bertemu di atas, ujung jempol di bawah) | Love | 0,5 s |
| 🤘🤘 dua tangan rock | Laser Light Show | 0,5 s |
| 👍👍 dua jempol ke atas | Fireworks | 0,5 s |
| ✌️ satu tangan peace | Balloons | 0,75 s |
| ✌️✌️ dua tangan peace | Confetti | 0,5 s |
| 👍 satu jempol ke atas | Like (muncul di samping tangan) | 0,75 s |
| 👎 satu jempol ke bawah | Dislike | 0,75 s |

- Gestur satu tangan ditahan sedikit lebih lama, jadi saat mengangkat tangan kedua untuk
  gestur dua tangan, efek satu tangan tidak keburu muncul.
- Gestur yang terus ditahan hanya memicu sekali; turunkan tangan untuk memicu lagi.
- Tiap efek punya cooldown 2,5 detik. Atur di `trigger.py` (`hold`, `hold_single`, `cooldown`).
- Klasifikasi memakai geometri landmark yang dinormalisasi dengan ukuran telapak, jadi tidak
  tergantung jarak ke kamera. Ambang batasnya ada di `gestures.py`.

### Dua orang

Secara default sampai 4 tangan dilacak, jadi dua orang bisa bergestur bersamaan:

- Dua tangan dianggap milik satu orang kalau ukurannya mirip, jaraknya wajar, dan model tidak
  yakin keduanya tangan di sisi yang sama (`same_person` di `gestures.py`).
- Hati dan jempol muncul di dekat tangan masing-masing, dengan cooldown per orang.
- Efek layar penuh (hujan, laser, dll.) berlaku untuk seluruh layar.
- Ini perkiraan geometri, bukan pengenalan orang. Kalau berdempetan, tangan bisa salah
  dipasangkan; beri sedikit jarak.
- `--people 1` mengembalikan mode satu orang (dua tangan apa pun dianggap sepasang).

## Tombol

| Tombol | Fungsi |
| --- | --- |
| `1` | Stormy Rain |
| `2` | Love / Hearts |
| `3` | Laser Light Show |
| `4` | Fireworks |
| `5` | Balloons |
| `6` | Confetti |
| `7` | Like (jempol atas) |
| `8` | Dislike (jempol bawah) |
| `d` | Mode debug (FPS, efek aktif, thumbnail mask, kerangka tangan + nama pose) |
| `s` | Segmentasi ON/OFF |
| `r` | Mulai/berhenti merekam ke `recordings/*.mp4` (tanpa HUD) |
| `q` / `ESC` | Keluar |

## Kalau ada masalah

| Gejala | Penyebab dan solusi |
| --- | --- |
| `py -3.12` tidak dikenali | Python 3.12 belum terpasang. Pasang dulu, lalu buka PowerShell baru |
| `No camera matching ...` | Nama kamera tidak cocok. Lihat daftar kamera yang dicetak di terminal |
| `Cannot open camera` atau gambar hitam | Kamera dipakai aplikasi lain atau salah pilih. Tutup aplikasi lain, coba `--camera 1`. Untuk Iriun, pastikan HP sudah tersambung |
| Gambar terulang atau warnanya belang | Jangan pakai `--mjpg` pada kamera virtual |
| Efek menutupi badan, bukan di belakang | Segmentasi mati. Tekan `s` |
| Tombol tidak berfungsi | Klik jendela Reactions dulu |
| Gestur susah terbaca | Tambah cahaya, perlihatkan seluruh tangan, lalu cek nama posenya dengan `d` |
| Patah-patah | Lihat baris `[perf]` di terminal. Kalau `camera` jauh di bawah 25 fps, sumber kameranya yang lambat (Iriun: coba kabel USB). Kalau `render` yang turun, kurangi efek yang bertumpuk |
| Error terkait `cv2` | Jangan pasang `opencv-python` bersamaan dengan `opencv-contrib-python`. Hapus folder `.venv`, lalu ulangi langkah 2 |

Rekaman dari tombol `r` tersimpan di `recordings/` tanpa suara.

## Preview tanpa webcam

Untuk menyetel tampilan efek tanpa berpose di depan kamera:

```powershell
.\.venv\Scripts\python.exe tools\preview.py
```

Hasilnya: satu gambar 2×2 per efek di `preview_out/` dan waktu render per frame di terminal.
Pakai `--only lasers` untuk satu efek, `--times 0.3,1,2,3` untuk memilih detik cuplikan.

## Struktur

```
main.py            loop webcam (thread kamera + thread segmentasi), keyboard, HUD, perekaman
gestures.py        HandLandmarker (thread sendiri) + klasifikasi pose dari geometri jari
trigger.py         state machine hold-to-trigger, cooldown, latch
compositor.py      grade -> efek belakang -> orang (mask halus + rim light) -> efek depan
segmentation.py    MediaPipe ImageSegmenter + smoothing temporal + feathering
models.py          unduh model otomatis
effects/
  core.py          siklus hidup efek, easing, bloom/glow, sprite cache, noise
  sprites.py       sprite 3D prosedural (hati, balon, gelembung jempol)
  rain.py  hearts.py  lasers.py  fireworks.py  balloons.py  confetti.py  thumbs.py
tools/preview.py   preview offline + benchmark
```

## Cara efek dibuat halus

- Semua gerakan dihitung dengan waktu nyata (`dt`), jadi kecepatan efek sama walau FPS turun.
- Tiap efek punya kurva intensitas (fade-in → tahan → fade-out); color grade ikut kurva ini.
- Laser, kembang api, kilau jempol memakai additive blending + bloom dua tingkat.
- Sprite (hati, balon, jempol) digambar sekali dengan shading 3D, lalu di-cache per ukuran/sudut.
- Mask segmentasi diproses di ¼ resolusi, dihaluskan antar-frame, lalu di-upscale (tepi lembut, tidak berkedip).
- Semua buffer full-resolution dialokasikan sekali; alokasi ulang tiap frame adalah biaya terbesar di 720p.

## Performa

- Mirror + segmentasi jalan di thread sendiri, deteksi tangan di thread lain; loop render tidak
  menunggu keduanya.
- Saat 2 atau lebih efek berat aktif bersamaan, jumlah partikelnya dikurangi
  (`EffectManager.BUDGET` di `effects/__init__.py`). Satu efek tetap tampil penuh.
- OpenCV dibatasi 4 thread; semua efek dihitung di CPU (GPU tidak dipakai).
- Baris `[perf]` di terminal: kalau `camera` jauh di bawah 25 fps, penyebabnya sumber kamera
  (mis. Iriun), bukan efeknya.

Untuk mengubah tampilan, setel konstanta di atas tiap file efek (durasi, jumlah partikel,
palet warna, kecepatan) lalu cek dengan `tools/preview.py`.
