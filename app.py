import flet as ft
import cv2
import numpy as np


def main(page: ft.Page):
    # Pengaturan Dasar Antarmuka Aplikasi Mobile
    page.title = "FishFresh - Multi-Scan Detector"
    page.window_width = 390  
    page.window_height = 844  
    page.theme_mode = ft.ThemeMode.LIGHT
    page.horizontal_alignment = ft.CrossAxisAlignment.CENTER
    page.scroll = ft.ScrollMode.AUTO

    # State data internal analisis
    tahap_saat_ini = 1
    skor_kondisi = {"mata": 0, "insang": 0, "tubuh": 0, "kertas": 0}
    catatan_kondisi = {"mata": "", "insang": "", "tubuh": "", "kertas": ""}

    # Komponen Judul Utama
    header = ft.Text(
        "FISHFRESH DETECTOR",
        size=22,
        weight=ft.FontWeight.BOLD,
        color="purple700",
    )

    # Komponen Info Alur Kerja Scan
    petunjuk_txt = ft.Text(
        "Langkah 1: Pindai MATA Ikan", size=16, weight=ft.FontWeight.W_500
    )
    progress_bar = ft.ProgressBar(value=0.25, width=300, color="purple400")

    card_petunjuk = ft.Card(
        content=ft.Container(
            content=ft.Column(
                [petunjuk_txt, progress_bar],
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            padding=20,
            width=340,
        )
    )

    hasil_sementara = ft.Text(
        "Status Sensor: Siap", 
        size=14, 
        color="grey600",
        text_align=ft.TextAlign.CENTER
    )

    # Panel Laporan Analisis Akhir (Muncul di akhir sesi)
    rincian_analisis_col = ft.Column(spacing=5)
    card_hasil_rinci = ft.Card(
        visible=False,
        content=ft.Container(
            content=ft.Column(
                [
                    ft.Text(
                        "📊 LAPORAN HASIL ANALISIS SENSOR",
                        size=14,
                        weight=ft.FontWeight.BOLD,
                        color="purple700",
                    ),
                    ft.Divider(),
                    rincian_analisis_col,
                ]
            ),
            padding=15,
            width=340,
        ),
    )

    # Panel Edukasi Parameter Mutu Acuan Laboratorium
    card_panduan = ft.Card(
        content=ft.Container(
            content=ft.Column(
                [
                    ft.Text(
                        "📋 PANDUAN ACUAN MUTU RISET",
                        size=14,
                        weight=ft.FontWeight.BOLD,
                        color="purple700",
                    ),
                    ft.Divider(),
                    ft.Text(
                        "🟢 Ciri Ikan Bagus (Segar):",
                        size=13,
                        weight=ft.FontWeight.BOLD,
                        color="green700",
                    ),
                    ft.Text(
                        "• Mata: Jernih, kornea cembung, pupil hitam pekat.\n"
                        "• Insang: Merah cerah, bersih, tidak berbau busuk.\n"
                        "• Lendir/Tubuh: Elastis, lendir transparan.\n"
                        "• Kertas Indikator: Tetap Ungu/Pink (pH Netral/Asam).",
                        size=12,
                        color="grey800",
                    ),
                    ft.Container(height=5),
                    ft.Text(
                        "🔴 Ciri Ikan Tidak Layak (Busuk):",
                        size=13,
                        weight=ft.FontWeight.BOLD,
                        color="red700",
                    ),
                    ft.Text(
                        "• Mata: Pupil keruh, tenggelam/cekung, kemerahan.\n"
                        "• Insang: Pucat, keabuan, atau cokelat gelap.\n"
                        "• Lendir/Tubuh: Lunak/membekas jika ditekan, bau amis tajam.\n"
                        "• Kertas Indikator: Hijau/Biru (Basa kuat/TVB-N Tinggi).",
                        size=12,
                        color="grey800",
                    ),
                ],
                spacing=5,
            ),
            padding=15,
            width=340,
        )
    )

    # Prosedur Pemrosesan Isyarat Kamera & Ekstraksi Nilai HSV Rata-rata Area
    def proses_scan(e):
        nonlocal tahap_saat_ini

        hasil_sementara.value = "Membuka akses sensor kamera..."
        page.update()

        try:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                raise Exception("Kamera tidak merespon")
            
            ret, frame = cap.read()
            cap.release()
        except Exception:
            hasil_sementara.value = "❌ Gagal mendeteksi kamera!\nPastikan izin aktif & hardware terhubung."
            hasil_sementara.color = "red700"
            page.update()
            return

        if ret and frame is not None:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            h, w, _ = frame.shape
            
            # Pengukuran matriks area fokus 60x60 piksel di tengah frame lensa
            box_size = 60
            x_start = int(w / 2) - int(box_size / 2)
            y_start = int(h / 2) - int(box_size / 2)
            roi = hsv[y_start:y_start+box_size, x_start:x_start+box_size]

            # Kalkulasi rata-rata parameter Hue, Saturation, Value
            rata_hue = np.mean(roi[:, :, 0])
            rata_sat = np.mean(roi[:, :, 1])
            rata_val = np.mean(roi[:, :, 2])

            # PENGKONDISIAN DIAGNOSTIK MULTI-STAGE
            if tahap_saat_ini == 1:
                # Evaluasi Kornea Mata (Indikator Katarak/Kekeruhan Putih)
                if rata_sat < 55 and 60 < rata_val < 220:
                    hasil_sementara.value = "Hasil Mata: Kornea Keruh / Putih Susu (Busuk)"
                    skor_kondisi["mata"] = 1
                    catatan_kondisi["mata"] = "🔴 Keruh / Cekung (Skor 1)"
                else:
                    hasil_sementara.value = "Hasil Mata: Jernih & Pupil Gelap (Segar)"
                    skor_kondisi["mata"] = 3
                    catatan_kondisi["mata"] = "🟢 Jernih / Cembung (Skor 3)"

                tahap_saat_ini = 2
                petunjuk_txt.value = "Langkah 2: Pindai INSANG Ikan"
                progress_bar.value = 0.50
                btn_kamera.content = ft.Text("PINDAI INSANG", color="white", weight=ft.FontWeight.BOLD)

            elif tahap_saat_ini == 2:
                # Evaluasi Degradasi Warna Hemoglobin Insang
                is_merah_segar = (rata_hue < 10 or rata_hue > 165) and rata_sat > 75
                if is_merah_segar:
                    hasil_sementara.value = "Hasil Insang: Merah Cerah Alami (Segar)"
                    skor_kondisi["insang"] = 3
                    catatan_kondisi["insang"] = "🟢 Merah Cerah (Skor 3)"
                else:
                    hasil_sementara.value = "Hasil Insang: Pucat / Cokelat Keabuan (Busuk)"
                    skor_kondisi["insang"] = 1
                    catatan_kondisi["insang"] = "🔴 Pucat / Cokelat (Skor 1)"

                tahap_saat_ini = 3
                petunjuk_txt.value = "Langkah 3: Pindai TUBUH/LENDIR Ikan"
                progress_bar.value = 0.75
                btn_kamera.content = ft.Text("PINDAI TUBUH", color="white", weight=ft.FontWeight.BOLD)

            elif tahap_saat_ini == 3:
                # Evaluasi Tekstur Permukaan Lendir & Kilau Kulit
                if rata_sat < 40 and rata_val > 180:
                    hasil_sementara.value = "Hasil Tubuh: Lendir Kering / Pucat Semu"
                    skor_kondisi["tubuh"] = 1
                    catatan_kondisi["tubuh"] = "🔴 Lunak / Lendir Keruh (Skor 1)"
                else:
                    hasil_sementara.value = "Hasil Tubuh: Tekstur Kilau Normal"
                    skor_kondisi["tubuh"] = 3
                    catatan_kondisi["tubuh"] = "🟢 Padat & Berlendir Normal (Skor 3)"

                tahap_saat_ini = 4
                petunjuk_txt.value = "Langkah 4: Pindai KERTAS KUBIS UNGU"
                progress_bar.value = 0.90
                btn_kamera.content = ft.Text("PINDAI KERTAS INDIKATOR", color="white", weight=ft.FontWeight.BOLD)
                btn_kamera.bgcolor = "amber600"

            elif tahap_saat_ini == 4:
                # Evaluasi Perubahan pH Indikator Kubis Ungu (Deteksi Gas Amonia / TVB-N)
                if 35 <= rata_hue <= 105 and rata_sat > 40:
                    hasil_sementara.value = "Hasil Kertas: Hijau/Biru (Basa Kuat / TVB-N Tinggi)"
                    skor_kondisi["kertas"] = 1
                    catatan_kondisi["kertas"] = "🔴 Hijau/Biru (Amonia Tinggi - Skor 1)"
                else:
                    hasil_sementara.value = "Hasil Kertas: Ungu/Pink (pH Aman/Normal)"
                    skor_kondisi["kertas"] = 3
                    catatan_kondisi["kertas"] = "🟢 Ungu/Pink (Aman/pH Stabil - Skor 3)"

                # Akumulasi Penilaian Akhir Skor Mutu
                total_skor = sum(skor_kondisi.values())

                petunjuk_txt.value = "ANALISIS SELESAI"
                progress_bar.value = 1.0
                progress_bar.color = "green600"

                rincian_analisis_col.controls = [
                    ft.Text(f"1. Sensor Organ Mata: {catatan_kondisi['mata']}", size=12),
                    ft.Text(f"2. Sensor Organ Insang: {catatan_kondisi['insang']}", size=12),
                    ft.Text(f"3. Sensor Lendir Tubuh: {catatan_kondisi['tubuh']}", size=12),
                    ft.Text(f"4. Sensor Kimia Ekstrak: {catatan_kondisi['kertas']}", size=12),
                    ft.Divider(),
                    ft.Text(f"TOTAL AKUMULASI SKOR: {total_skor} / 12", size=13, weight=ft.FontWeight.BOLD),
                ]
                
                if total_skor >= 10:
                    hasil_sementara.value = "KESIMPULAN AKHIR:\nIKAN SEGAR & LAYAK KONSUMSI!"
                    hasil_sementara.color = "green700"
                    rincian_analisis_col.controls.append(
                        ft.Text("💡 Rekomendasi: Sampel aman untuk didistribusikan atau digunakan sebagai bahan baku industri.", size=12, color="green800", weight=ft.FontWeight.W_500)
                    )
                else:
                    hasil_sementara.value = "KESIMPULAN AKHIR:\nIKAN BUSUK / TIDAK LAYAK!"
                    hasil_sementara.color = "red700"
                    rincian_analisis_col.controls.append(
                        ft.Text("⚠️ Peringatan: Tingkat senyawa volatil amonia (TVB-N) terdeteksi tinggi. Jangan dikonsumsi karena berisiko toksik!", size=12, color="red800", weight=ft.FontWeight.W_500)
                    )

                card_hasil_rinci.visible = True
                btn_kamera.visible = False
                btn_ulang.visible = True
        else:
            hasil_sementara.value = "❌ Gagal memproses gambar dari lensa kamera."
            hasil_sementara.color = "red700"

        page.update()

    # Reset State Kerja Aplikasi
    def ulang_scan(e):
        nonlocal tahap_saat_ini
        tahap_saat_ini = 1
        skor_kondisi.update({"mata": 0, "insang": 0, "tubuh": 0, "kertas": 0})
        catatan_kondisi.update({"mata": "", "insang": "", "tubuh": "", "kertas": ""})
        
        petunjuk_txt.value = "Langkah 1: Pindai MATA Ikan"
        progress_bar.value = 0.25
        progress_bar.color = "purple400"
        hasil_sementara.value = "Status Sensor: Siap"
        hasil_sementara.color = "grey600"
        
        card_hasil_rinci.visible = False
        btn_kamera.visible = True
        btn_kamera.content = ft.Text("PINDAI MATA", color="white", weight=ft.FontWeight.BOLD)
        btn_kamera.bgcolor = "purple700"
        btn_ulang.visible = False
        page.update()

    # Konstruksi Komponen Tombol Kontrol Aksi
    btn_kamera = ft.ElevatedButton(
        content=ft.Text("PINDAI MATA", color="white", weight=ft.FontWeight.BOLD),
        icon="camera_alt",
        bgcolor="purple700",
        on_click=proses_scan,
    )

    btn_ulang = ft.ElevatedButton(
        content=ft.Text("Uji Ikan Lain", color="white"),
        icon="refresh",
        bgcolor="blue600",
        on_click=ulang_scan,
        visible=False,
    )

    # Struktur Hirarki Penyusunan layout Grid Halaman
    page.add(
        ft.Container(height=20),
        header,
        ft.Container(height=10),
        ft.Divider(),
        card_petunjuk,
        ft.Container(height=10),
        hasil_sementara,
        ft.Container(height=25),
        btn_kamera,
        btn_ulang,
        ft.Container(height=15),
        card_hasil_rinci,
        ft.Container(height=15),
        card_panduan,
    )

# Konfigurasi target rilis saat dieksekusi mandiri
if __name__ == "__main__":
    ft.run(main)