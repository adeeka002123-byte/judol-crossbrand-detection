# Deteksi Spam Judi Online Lintas-Brand pada Komentar Media Sosial Indonesia

**Klasifikasi teks NLP Bahasa Indonesia — dengan fokus pada generalisasi, bukan sekadar akurasi.**

Proyek ini bukan tentang membangun detektor spam yang mengklaim akurasi sempurna. Ini tentang pertanyaan yang lebih jujur dan lebih sulit: **bisakah sebuah model mendeteksi promosi judi online dari brand yang belum pernah ia lihat?** Jawabannya mengungkap kenapa banyak model deteksi spam yang tampak hebat di atas kertas justru rapuh di dunia nyata.

---

## Ringkasan Hasil

| Model | Precision | Recall | F1 | Spam brand-asing tertangkap |
|---|---|---|---|---|
| Logistic Regression (TF-IDF kata) | 0.500 | 0.002 | 0.005 | ~1 dari 583 |
| + Normalisasi Unicode | 0.500 | 0.002 | 0.005 | ~1 dari 583 |
| + TF-IDF n-gram karakter | 0.500 | 0.001 | 0.002 | <1 dari 583 |
| IndoBERT (tanpa class weight) | 0.818 | 0.139 | 0.242 | ~81 dari 583 |
| **IndoBERT + class weight** | **0.987** | **0.405** | **0.574** | **236 dari 583** |

Semua angka di atas diukur pada **uji lintas-brand murni**: model dilatih pada satu set brand judi dan diuji pada set brand yang **sama sekali berbeda** — tidak ada satu pun brand uji yang muncul saat pelatihan. Ini ujian yang jauh lebih keras daripada evaluasi in-domain yang lazim dipakai.

![Perbandingan Precision, Recall, dan F1 kelima model pada uji lintas-brand](images/perbandingan_model.png)
*Model dangkal (abu-abu) nyaris buta terhadap brand asing — recall-nya mendekati nol berapa pun cara pembersihan tekstnya. Baru setelah beralih ke IndoBERT, dan menambahkan class weight, model benar-benar mulai "melihat" pola promosi di brand yang belum pernah ia temui.*

---

## Konteks & Motivasi

Spam promosi judi online kini mendominasi kolom komentar media sosial Indonesia, memakai penyamaran kata (obfuscation) berupa simbol, karakter Unicode, dan emoji agar lolos moderasi otomatis. Banyak penelitian melaporkan akurasi ~0.99 untuk tugas ini — angka yang, seperti akan ditunjukkan proyek ini, patut dicurigai.

Pertanyaan riset yang saya ajukan: **apakah "akurasi tinggi" itu mencerminkan pemahaman spam, atau sekadar hafalan nama brand dan artefak data?**

---

## Babak 1 — Membongkar Ilusi Data

Dataset awal (komentar live streaming YouTube, ~6.350 baris) tampak seimbang sempurna: 50,2% judol, 49,8% normal. Terlalu bagus.

Audit mengungkap penyebabnya:

- **98,7% duplikasi.** Dari 3.187 baris judol, hanya **36 yang unik** — sisanya template spam yang sama diketik ulang ratusan kali. Setelah deduplikasi, proporsi judol sebenarnya turun ke **1,3%** — mencerminkan realitas (spam adalah minoritas), bukan keseimbangan artifisial.
- **Label yang salah.** Membaca ke-36 spam unik satu per satu menemukan komentar yang salah label: keluhan penonton ("tolong jangan spam", "blokir aja min") ditandai sebagai judol. Ini dikoreksi manual (36 → 34 judol unik).

**Pelajaran:** duplikasi yang tak ditangani sebelum train/test split adalah sumber utama akurasi 0.99 yang menyesatkan — string identik bocor ke train dan test sekaligus, model tinggal menghafal.

---

## Babak 2 — Membuktikan Kegagalan Transfer

Dengan hanya 34 judol unik, dataset pertama terlalu tipis untuk evaluasi kredibel. Saya menambahkan dataset kedua independen (komentar YouTube gaming, sumber & brand berbeda) yang setelah audit menghasilkan **2.503 judol unik** dengan brand yang **nol tumpang tindih** dengan dataset pertama.

Arsitektur uji dirancang untuk menjawab satu pertanyaan bersih: **latih pada brand set A, uji pada brand set B yang tak dikenal.** Pembagian brand dilakukan secara acak (seed terkunci) tanpa cherry-picking, menjaga netralitas.

Hasil model dangkal:

- **TF-IDF kata + Logistic Regression:** recall lintas-brand **0.002** — praktis buta total. Dari 2.503 spam brand-asing, hanya ~6 tertangkap.
- **Diagnosis kuantitatif:** dari 20 fitur terkuat model, 13 (termasuk semua nama brand) **tidak muncul** di domain uji. Model dan test-set secara harfiah "bicara kosakata berbeda".
- **Normalisasi Unicode** (mengubah `𝐃𝐎𝐑𝐀𝟕𝟕` → `dora77`) memulihkan brand yang lenyap saat cleaning — tapi **nol dampak** pada deteksi. Sebab: token yang dinormalisasi tetap kata asing yang tak ada di kosakata latih. *Membersihkan token ≠ mengenali token.*
- **TF-IDF n-gram karakter** — hipotesis bahwa brand berbagi pola karakter — juga gagal. Pemeriksaan langsung: `timo4d` dan `wisdomtoto` berbagi **nol** 4-gram. Brand judi adalah kata rekayasa arbitrer tanpa akar linguistik bersama.

**Kesimpulan babak ini:** deteksi lintas-brand **tidak bisa** diselesaikan model pencocokan permukaan (kata maupun karakter), karena penanda utamanya — nama brand — adalah entitas arbitrer yang tak berbagi pola. Model dangkal hanya bisa mengenali brand yang sudah dilihatnya. Ini keterbatasan fundamental, bukan masalah tuning.

---

## Babak 3 — Menembus Tembok dengan Model Kontekstual

Jika masalahnya adalah model tak memahami *konteks* (hanya mencocokkan token), maka solusinya adalah model yang memahami makna kalimat. Saya fine-tune **IndoBERT** (`indobenchmark/indobert-base-p1`) pada tugas yang sama.

Dua iterasi, dengan diagnosis di antaranya:

1. **IndoBERT naif** — recall 0.139. Lebih baik dari model dangkal (70x), tapi model terlalu konservatif: hanya berani menebak "judol" saat 100% yakin, menyerah pada kelas mayoritas normal (87% data). Analisis probabilitas prediksi mengungkap model menangkap sebagian brand dengan keyakinan sempurna (prob 1.000) namun buta pada yang lain — bukti ia belajar *pola promosi*, bukan nama brand.
2. **IndoBERT + class weight** (bobot 7:1 untuk kelas judol, mengoreksi imbalance) — **recall 0.405, precision 0.987, F1 0.574.**

![F1-score per epoch untuk IndoBERT tanpa vs dengan class weight](images/progres_epoch_indobert.png)
*Class weight bukan cuma menaikkan F1 — ia membuat training jauh lebih stabil. Model naif memuncak sesaat di epoch 2 lalu ambruk lagi di epoch 3; model berbobot bertahan tinggi, sehingga `load_best_model_at_end` otomatis mengunci epoch 2 sebagai checkpoint final.*

Model final menangkap **236 dari 583** spam brand-asing dengan hanya **3 false positive dari 4.078** komentar normal — termasuk tak terpancing jebakan seperti "bet" (=banget) atau "slot" (=roster e-sports) yang bermakna ganda.

![Confusion matrix model final pada uji lintas-brand](images/confusion_matrix_final.png)

**Ini membuktikan tesis proyek:** pemahaman kontekstual mengalahkan pencocokan permukaan untuk generalisasi lintas-brand.

---

## Kenapa 0.574, Bukan 0.99?

Karena 0.574 diukur pada kondisi yang jauh lebih keras dan jujur. Riset yang melaporkan ~0.99 umumnya menguji *in-domain* (brand yang sama muncul di train dan test) di atas data yang sering mengandung duplikasi. Proyek ini mengukur transfer ke brand yang **benar-benar tak dikenal** — skenario deployment sebenarnya, di mana spammer terus mengganti brand.

Angka yang lebih rendah tapi jujur lebih berharga daripada angka tinggi yang rapuh.

---

## Batasan (yang diakui, bukan disembunyikan)

- **347 judol masih lolos.** Sebagian besar komentar ambigu yang bahkan sulit dinilai manusia (menyebut brand tanpa struktur promosi jelas).
- **Data latih terbatas dua platform YouTube.** Uji lintas-*platform* (mis. ke TikTok) belum dilakukan karena dataset TikTok yang tersedia tidak berlabel.
- **Kebocoran mikro:** 1 baris brand uji `berkah99` muncul di data latih (lewat komentar normal). Dampak dapat diabaikan (1 dari 4.676).
- **Deduplikasi membuang ~53% judol** yang brand-nya tak terdeteksi regex, agar split lintas-brand tetap bersih. Ini membatasi volume tapi menjaga integritas eksperimen.

---

## Arah Lanjutan

- Augmentasi data latih dengan brand & platform lebih beragam untuk menaikkan recall.
- Uji lintas-platform sungguhan (YouTube → TikTok/Instagram) dengan data berlabel.
- Eksplorasi fitur hibrida: IndoBERT + sinyal level-karakter eksplisit untuk menangani obfuscation spasi-sisip (`p u l a u 7 7 7`) yang belum tertangani.

---

## Stack Teknis

Python · pandas · scikit-learn (TF-IDF, Logistic Regression) · HuggingFace Transformers · PyTorch · IndoBERT · Google Colab (Tesla T4 GPU)

## Keterampilan yang Ditunjukkan

Audit & pembersihan data · deteksi data leakage · desain eksperimen (uji lintas-brand terkontrol) · diagnosis kegagalan model berbasis bukti · fine-tuning transformer · evaluasi jujur pada data imbalanced (precision/recall/F1, bukan accuracy) · dokumentasi keterbatasan secara transparan.
