# Klasifikasi Buah Citrus (Orange vs Grapefruit)

Proyek ini merupakan implementasi model Machine Learning untuk mengklasifikasikan jenis buah citrus (orange atau grapefruit) berdasarkan fiturnya (diameter, weight, red, green, blue). Proyek ini membandingkan kinerja tiga algoritma klasifikasi: Decision Tree, Naive Bayes, dan Support Vector Machine (SVM).

## Tahapan Pembuatan Model

Berikut adalah tahapan-tahapan yang dilakukan dalam pembuatan dan evaluasi model, mulai dari pemrosesan data hingga komparasi evaluasi:

### 1. Pengumpulan dan Pemahaman Data (Data Loading)
Dataset yang digunakan adalah `citrus.csv` yang terdiri dari 10.000 sampel buah (5000 jeruk/orange dan 5000 grapefruit). Atribut yang digunakan sebagai prediktor meliputi:
- `diameter`: Diameter buah.
- `weight`: Berat buah.
- `red`, `green`, `blue`: Nilai intensitas warna RGB dari buah.

### 2. Pra-pemrosesan Data (Data Preprocessing)
Tahap ini sangat penting agar algoritma dapat belajar dengan baik:
- **Encoding Label**: Mengubah kolom target `name` yang bertipe kategorikal ('orange' dan 'grapefruit') menjadi tipe numerik (0 dan 1) menggunakan `LabelEncoder` dari scikit-learn.
- **Pemisahan Data (Train-Test Split)**: Memisahkan dataset menjadi variabel fitur ($X$) dan variabel target ($y$). Kemudian, data dibagi menjadi Data Latih (Training Set) sebesar 80% dan Data Uji (Testing Set) sebesar 20%.
- **Penskalaan Fitur (Feature Scaling)**: Melakukan standardisasi menggunakan `StandardScaler` agar seluruh fitur memiliki skala yang sama (mean=0, variance=1). Langkah ini bersifat **wajib dan sangat krusial** untuk algoritma yang berbasis jarak seperti Support Vector Machine (SVM) agar tidak bias pada fitur yang memiliki rentang nilai besar (seperti `weight`).

### 3. Pembuatan dan Pelatihan Model (Model Training)
Setelah data siap, tiga model klasifikasi diinisialisasi dan dilatih menggunakan Data Latih:
1. **Decision Tree Classifier**: Membangun model prediksi dengan struktur pohon keputusan. Algoritma memecah data berdasarkan nilai fitur yang memberikan perolehan informasi (information gain) terbaik.
2. **Naive Bayes (GaussianNB)**: Algoritma klasifikasi probabilistik sederhana yang berdasarkan teorema Bayes dengan asumsi independensi fitur yang kuat dan distribusi nilai Gaussian.
3. **Support Vector Machine (SVC)**: Mencari hyperplane optimal yang memisahkan kelas dengan margin paling maksimal (dalam hal ini menggunakan kombinasi kernel default atau linear).

### 4. Prediksi dan Evaluasi Model (Model Evaluation)
Model yang telah dilatih kemudian diuji menggunakan Data Uji (Testing Set) untuk membuat prediksi. Hasil prediksi ini dievaluasi dan dibandingkan:
- **Accuracy**: Menghitung persentase ketepatan model secara keseluruhan.
- **Classification Report**: Mengukur presisi (precision), perolehan (recall), dan f1-score untuk masing-masing kelas guna melihat apakah model cenderung bias terhadap salah satu kelas.

Dengan membandingkan metrik dari ketiga model ini, kita dapat menentukan algoritma mana yang paling cocok dan berkinerja terbaik untuk membedakan antara orange dan grapefruit pada dataset ini.

## Cara Menjalankan Program

1. Pastikan Anda memiliki Python yang telah terinstal.
2. Instal dependensi library yang dibutuhkan:
   ```bash
   pip install pandas scikit-learn
   ```
3. Jalankan script utamanya:
   ```bash
   python klasifikasi_citrus.py
   ```
