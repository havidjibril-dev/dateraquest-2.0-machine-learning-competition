# Data kompetisi

Data DATERAQUEST 2.0 Machine Learning Competition adalah milik panitia dan bisa diunduh dari halaman Kaggle kompetisi setelah bergabung dengan kompetisi:

https://www.kaggle.com/competitions/dateraquest-2-0-machine-learning-competition/data

Ekstrak data ke folder ini dengan struktur berikut:

```
data/
├── train.csv
├── sample_submission.csv
├── class_mapping.csv
├── train/        citra latih
└── test/         citra uji
```

Notebook mencari `train.csv` secara otomatis di `/kaggle/input/` dan di bawah folder kerja, lalu menemukan folder citra `train/` dan `test/` di sebelahnya, jadi notebook langsung siap dijalankan.
