# Prediksi Harga Pakaian menggunakan TabNet (PyTorch)

Notebook ini berisi proses *machine learning* secara lengkap dan terstruktur untuk memprediksi harga pakaian. Model ini memanfaatkan **TabNet**, sebuah arsitektur *deep learning* canggih yang dirancang khusus untuk memproses data tabular.

### Teknologi (Tech Stack) yang Digunakan:
- **PyTorch**: Framework *deep learning* yang menjadi fondasi jalannya model.
- **pytorch-tabnet**: Library spesifik untuk mengimplementasikan algoritma TabNet.
- **skimpy**: Digunakan untuk Exploratory Data Analysis (EDA) yang cepat dan informatif.
- **scikit-learn**: Untuk pra-pemrosesan data (seperti *label encoding* dan *train-test split*).



```python
!pip install pytorch-tabnet skimpy kagglehub pandas matplotlib scikit-learn seaborn
```


```python
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import kagglehub
from pytorch_tabnet.tab_model import TabNetRegressor
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from skimpy import skim
```

## 1. Memuat Dataset
Dataset yang digunakan berasal dari Kaggle dengan nama `mrsimple07/clothes-price-prediction`. Dataset ini memiliki **1000 baris dan 6 kolom** yang terdiri dari: `Brand`, `Category`, `Color`, `Size`, `Material`, dan `Price`.



```python
# Mengunduh dataset
path = kagglehub.dataset_download("mrsimple07/clothes-price-prediction")
print("Path to dataset files:", path)

# Membaca file CSV
csv_file_path = os.path.join(path, os.listdir(path)[0])
df = pd.read_csv(csv_file_path)

# Menampilkan 5 baris pertama data
df.head()

```

    Downloading to /root/.cache/kagglehub/datasets/mrsimple07/clothes-price-prediction/1.archive...
    

    100%|██████████| 6.24k/6.24k [00:00<00:00, 12.4MB/s]

    Extracting files...
    Path to dataset files: /root/.cache/kagglehub/datasets/mrsimple07/clothes-price-prediction/versions/1
    

    
    




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Brand</th>
      <th>Category</th>
      <th>Color</th>
      <th>Size</th>
      <th>Material</th>
      <th>Price</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>New Balance</td>
      <td>Dress</td>
      <td>White</td>
      <td>XS</td>
      <td>Nylon</td>
      <td>182</td>
    </tr>
    <tr>
      <th>1</th>
      <td>New Balance</td>
      <td>Jeans</td>
      <td>Black</td>
      <td>XS</td>
      <td>Silk</td>
      <td>57</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Under Armour</td>
      <td>Dress</td>
      <td>Red</td>
      <td>M</td>
      <td>Wool</td>
      <td>127</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Nike</td>
      <td>Shoes</td>
      <td>Green</td>
      <td>M</td>
      <td>Cotton</td>
      <td>77</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Adidas</td>
      <td>Sweater</td>
      <td>White</td>
      <td>M</td>
      <td>Nylon</td>
      <td>113</td>
    </tr>
  </tbody>
</table>
</div>



## 2. Exploratory Data Analysis (EDA)
Pada tahap ini, kita memeriksa ringkasan statistik dataset dan memvisualisasikan distribusinya.

**Beberapa temuan (insight) dari data ini:**
- **Kebersihan Data**: Dataset ini sangat bersih karena tidak memiliki nilai yang hilang (*missing values* / NA) pada semua kolom.
- **Target Variabel (Price)**: Rata-rata harga pakaian adalah **106.3**, dengan sebaran data (standar deviasi) sebesar **53.7**.



```python
# Menampilkan ringkasan data secara statistik
skim(df)

```


<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">╭──────────────────────────────────────────────── skimpy summary ─────────────────────────────────────────────────╮
│ <span style="font-style: italic">         Data Summary         </span> <span style="font-style: italic">      Data Types       </span>                                                          │
│ ┏━━━━━━━━━━━━━━━━━━━┳━━━━━━━━┓ ┏━━━━━━━━━━━━━┳━━━━━━━┓                                                          │
│ ┃<span style="color: #008080; text-decoration-color: #008080; font-weight: bold"> Dataframe         </span>┃<span style="color: #008080; text-decoration-color: #008080; font-weight: bold"> Values </span>┃ ┃<span style="color: #008080; text-decoration-color: #008080; font-weight: bold"> Column Type </span>┃<span style="color: #008080; text-decoration-color: #008080; font-weight: bold"> Count </span>┃                                                          │
│ ┡━━━━━━━━━━━━━━━━━━━╇━━━━━━━━┩ ┡━━━━━━━━━━━━━╇━━━━━━━┩                                                          │
│ │ Number of rows    │ 1000   │ │ string      │ 5     │                                                          │
│ │ Number of columns │ 6      │ │ int64       │ 1     │                                                          │
│ └───────────────────┴────────┘ └─────────────┴───────┘                                                          │
│ <span style="font-style: italic">                                                    number                                                    </span>  │
│ ┏━━━━━━━━━━━━┳━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━┳━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━┓  │
│ ┃<span style="font-weight: bold"> column     </span>┃<span style="font-weight: bold"> NA   </span>┃<span style="font-weight: bold"> NA %    </span>┃<span style="font-weight: bold"> mean      </span>┃<span style="font-weight: bold"> sd      </span>┃<span style="font-weight: bold"> p0   </span>┃<span style="font-weight: bold"> p25       </span>┃<span style="font-weight: bold"> p50    </span>┃<span style="font-weight: bold"> p75   </span>┃<span style="font-weight: bold"> p100    </span>┃<span style="font-weight: bold"> hist     </span>┃  │
│ ┡━━━━━━━━━━━━╇━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━╇━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━┩  │
│ │ <span style="color: #008000; text-decoration-color: #008000">  Price   </span> │ <span style="color: #008080; text-decoration-color: #008080">   0</span> │ <span style="color: #008080; text-decoration-color: #008080">      0</span> │ <span style="color: #008080; text-decoration-color: #008080">    106.3</span> │ <span style="color: #008080; text-decoration-color: #008080">   53.7</span> │ <span style="color: #008080; text-decoration-color: #008080">  10</span> │ <span style="color: #008080; text-decoration-color: #008080">    59.75</span> │ <span style="color: #008080; text-decoration-color: #008080">   108</span> │ <span style="color: #008080; text-decoration-color: #008080">  150</span> │ <span style="color: #008080; text-decoration-color: #008080">    199</span> │ <span style="color: #008000; text-decoration-color: #008000"> ▇▇██▇▇ </span> │  │
│ └────────────┴──────┴─────────┴───────────┴─────────┴──────┴───────────┴────────┴───────┴─────────┴──────────┘  │
│ <span style="font-style: italic">                                                    string                                                    </span>  │
│ ┏━━━━━━━━━━┳━━━━┳━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━┓  │
│ ┃<span style="font-weight: bold">          </span>┃<span style="font-weight: bold">    </span>┃<span style="font-weight: bold">      </span>┃<span style="font-weight: bold">          </span>┃<span style="font-weight: bold">            </span>┃<span style="font-weight: bold">        </span>┃<span style="font-weight: bold">            </span>┃<span style="font-weight: bold"> chars per  </span>┃<span style="font-weight: bold"> words per   </span>┃<span style="font-weight: bold"> total      </span>┃  │
│ ┃<span style="font-weight: bold"> column   </span>┃<span style="font-weight: bold"> NA </span>┃<span style="font-weight: bold"> NA % </span>┃<span style="font-weight: bold"> shortest </span>┃<span style="font-weight: bold"> longest    </span>┃<span style="font-weight: bold"> min    </span>┃<span style="font-weight: bold"> max        </span>┃<span style="font-weight: bold"> row        </span>┃<span style="font-weight: bold"> row         </span>┃<span style="font-weight: bold"> words      </span>┃  │
│ ┡━━━━━━━━━━╇━━━━╇━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━┩  │
│ │ <span style="color: #008000; text-decoration-color: #008000"> Brand  </span> │ <span style="color: #008080; text-decoration-color: #008080"> 0</span> │ <span style="color: #008080; text-decoration-color: #008080">   0</span> │ <span style="color: #008000; text-decoration-color: #008000">  Nike  </span> │ <span style="color: #008000; text-decoration-color: #008000">  Under   </span> │ <span style="color: #008000; text-decoration-color: #008000">Adidas</span> │ <span style="color: #008000; text-decoration-color: #008000">  Under   </span> │ <span style="color: #008080; text-decoration-color: #008080">      7.23</span> │ <span style="color: #008080; text-decoration-color: #008080">        1.3</span> │ <span style="color: #008080; text-decoration-color: #008080">      1343</span> │  │
│ │          │    │      │          │ <span style="color: #008000; text-decoration-color: #008000">  Armour  </span> │        │ <span style="color: #008000; text-decoration-color: #008000">  Armour  </span> │            │             │            │  │
│ │ <span style="color: #008000; text-decoration-color: #008000">Category</span> │ <span style="color: #008080; text-decoration-color: #008080"> 0</span> │ <span style="color: #008080; text-decoration-color: #008080">   0</span> │ <span style="color: #008000; text-decoration-color: #008000"> Dress  </span> │ <span style="color: #008000; text-decoration-color: #008000"> Sweater  </span> │ <span style="color: #008000; text-decoration-color: #008000">Dress </span> │ <span style="color: #008000; text-decoration-color: #008000"> T-shirt  </span> │ <span style="color: #008080; text-decoration-color: #008080">       5.8</span> │ <span style="color: #008080; text-decoration-color: #008080">          1</span> │ <span style="color: #008080; text-decoration-color: #008080">      1000</span> │  │
│ │ <span style="color: #008000; text-decoration-color: #008000"> Color  </span> │ <span style="color: #008080; text-decoration-color: #008080"> 0</span> │ <span style="color: #008080; text-decoration-color: #008080">   0</span> │ <span style="color: #008000; text-decoration-color: #008000">  Red   </span> │ <span style="color: #008000; text-decoration-color: #008000">  Yellow  </span> │ <span style="color: #008000; text-decoration-color: #008000">Black </span> │ <span style="color: #008000; text-decoration-color: #008000">  Yellow  </span> │ <span style="color: #008080; text-decoration-color: #008080">      4.67</span> │ <span style="color: #008080; text-decoration-color: #008080">          1</span> │ <span style="color: #008080; text-decoration-color: #008080">      1000</span> │  │
│ │ <span style="color: #008000; text-decoration-color: #008000">  Size  </span> │ <span style="color: #008080; text-decoration-color: #008080"> 0</span> │ <span style="color: #008080; text-decoration-color: #008080">   0</span> │ <span style="color: #008000; text-decoration-color: #008000">   M    </span> │ <span style="color: #008000; text-decoration-color: #008000">   XXL    </span> │ <span style="color: #008000; text-decoration-color: #008000">  L   </span> │ <span style="color: #008000; text-decoration-color: #008000">   XXL    </span> │ <span style="color: #008080; text-decoration-color: #008080">      1.71</span> │ <span style="color: #008080; text-decoration-color: #008080">          1</span> │ <span style="color: #008080; text-decoration-color: #008080">      1000</span> │  │
│ │ <span style="color: #008000; text-decoration-color: #008000">Material</span> │ <span style="color: #008080; text-decoration-color: #008080"> 0</span> │ <span style="color: #008080; text-decoration-color: #008080">   0</span> │ <span style="color: #008000; text-decoration-color: #008000">  Silk  </span> │ <span style="color: #008000; text-decoration-color: #008000">Polyester </span> │ <span style="color: #008000; text-decoration-color: #008000">Cotton</span> │ <span style="color: #008000; text-decoration-color: #008000">   Wool   </span> │ <span style="color: #008080; text-decoration-color: #008080">      5.52</span> │ <span style="color: #008080; text-decoration-color: #008080">          1</span> │ <span style="color: #008080; text-decoration-color: #008080">      1000</span> │  │
│ └──────────┴────┴──────┴──────────┴────────────┴────────┴────────────┴────────────┴─────────────┴────────────┘  │
╰────────────────────────────────────────────────────── End ──────────────────────────────────────────────────────╯
</pre>




```python
# Set tema seaborn untuk visualisasi yang lebih rapi
sns.set_theme(style="whitegrid")

# 1. Distribusi Target: Price
plt.figure(figsize=(8, 5))
sns.histplot(df['Price'], kde=True, color='teal')
plt.title('Distribusi Harga Pakaian (Price)')
plt.xlabel('Harga')
plt.ylabel('Frekuensi')
plt.show()

# 2. Countplot untuk setiap fitur kategorikal
cat_features = ['Brand', 'Category', 'Color', 'Size', 'Material']

plt.figure(figsize=(15, 12))
for i, feature in enumerate(cat_features, 1):
    plt.subplot(3, 2, i)
    sns.countplot(y=df[feature], order=df[feature].value_counts().index, palette="viridis")
    plt.title(f'Distribusi Fitur: {feature}')
    plt.xlabel('Jumlah')
    plt.ylabel(feature)

plt.tight_layout()
plt.show()

# 3. Boxplot: Pengaruh fitur kategorikal terhadap Harga
plt.figure(figsize=(15, 12))
for i, feature in enumerate(cat_features, 1):
    plt.subplot(3, 2, i)
    sns.boxplot(x=df['Price'], y=df[feature], order=df[feature].value_counts().index, palette="Set2")
    plt.title(f'Sebaran Harga Berdasarkan {feature}')
    plt.xlabel('Harga')
    plt.ylabel(feature)

plt.tight_layout()
plt.show()

```


<img width="705" height="479" alt="clothes-prices_7_0" src="https://github.com/user-attachments/assets/7ca9d05f-1bfb-4ea7-a07c-6bd349b8f2db" />



    /tmp/ipykernel_5165/3779883396.py:18: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.countplot(y=df[feature], order=df[feature].value_counts().index, palette="viridis")
    /tmp/ipykernel_5165/3779883396.py:18: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.countplot(y=df[feature], order=df[feature].value_counts().index, palette="viridis")
    /tmp/ipykernel_5165/3779883396.py:18: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.countplot(y=df[feature], order=df[feature].value_counts().index, palette="viridis")
    /tmp/ipykernel_5165/3779883396.py:18: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.countplot(y=df[feature], order=df[feature].value_counts().index, palette="viridis")
    /tmp/ipykernel_5165/3779883396.py:18: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.countplot(y=df[feature], order=df[feature].value_counts().index, palette="viridis")
    


<img width="1483" height="1184" alt="clothes-prices_7_2" src="https://github.com/user-attachments/assets/326aee30-2726-4d0a-a238-4d45ed538ca4" />


    /tmp/ipykernel_5165/3779883396.py:30: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.boxplot(x=df['Price'], y=df[feature], order=df[feature].value_counts().index, palette="Set2")
    /tmp/ipykernel_5165/3779883396.py:30: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.boxplot(x=df['Price'], y=df[feature], order=df[feature].value_counts().index, palette="Set2")
    /tmp/ipykernel_5165/3779883396.py:30: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.boxplot(x=df['Price'], y=df[feature], order=df[feature].value_counts().index, palette="Set2")
    /tmp/ipykernel_5165/3779883396.py:30: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.boxplot(x=df['Price'], y=df[feature], order=df[feature].value_counts().index, palette="Set2")
    /tmp/ipykernel_5165/3779883396.py:30: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.boxplot(x=df['Price'], y=df[feature], order=df[feature].value_counts().index, palette="Set2")
    


    
<img width="1483" height="1184" alt="clothes-prices_7_4" src="https://github.com/user-attachments/assets/7c7d588b-048b-4a7c-813c-e454354cbe25" />


## 3. Pra-pemrosesan Data (Preprocessing)
Karena sebagian besar fitur adalah teks (kategorikal), kita harus mengubahnya menjadi bentuk angka (numerik) menggunakan `LabelEncoder`.
Selain itu, kita memisahkan fitur (`X`) dan target (`y`), serta membagi dataset menjadi data latih (*training*) dan data validasi dengan porsi 80:20.



```python
# Memisahkan fitur (X) dan target (y)
X = df.drop(columns=["Price"])
y = df["Price"]

# Proses Label Encoding untuk semua kolom kategorikal
cat_cols = X.columns.tolist()
cat_idxs = []
cat_dims = []

for i, col in enumerate(cat_cols):
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    cat_idxs.append(i)
    # Menyimpan jumlah dimensi (kategori unik) untuk setiap kolom
    cat_dims.append(len(le.classes_))

# Pembagian data latih dan validasi (80% Train, 20% Validasi)
X_train, X_valid, y_train, y_valid = train_test_split(
    X.values, y.values, test_size=0.2, random_state=42
)

# Menentukan ukuran embedding (representasi vektor) untuk setiap kolom kategorikal
cat_emb_dim = [min(50, (dim + 1) // 2) for dim in cat_dims]

print(f"Dimensi X_train: {X_train.shape}")
print(f"Dimensi X_valid: {X_valid.shape}")

```

    Dimensi X_train: (800, 5)
    Dimensi X_valid: (200, 5)
    

## 4. Pelatihan Model (Training) TabNet
Kita melakukan inisialisasi model `TabNetRegressor`.

**Spesifikasi Hyperparameter:**
- **Algoritma Optimasi**: Menggunakan `Adam` dengan *learning rate* `2e-2`.
- **Ukuran Pemrosesan Data**: `batch_size` diatur sebesar `256`, dan `virtual_batch_size` diatur sebesar `128` untuk optimalisasi *Ghost Batch Normalization*.
- **Konfigurasi Pelatihan**: Pelatihan akan berjalan maksimal hingga `200 epoch`. Terdapat mekanisme `early stopping` dengan batas kesabaran (`patience`) 20 epoch. Artinya, jika metrik tidak membaik selama 20 putaran, proses *training* akan otomatis berhenti untuk menghindari *overfitting*.



```python
# Definisi Model TabNetRegressor
model = TabNetRegressor(
    cat_idxs=cat_idxs,
    cat_dims=cat_dims,
    cat_emb_dim=cat_emb_dim,
    optimizer_fn=torch.optim.Adam,
    optimizer_params=dict(lr=2e-2),
    scheduler_params={"step_size":50, "gamma":0.9},
    scheduler_fn=torch.optim.lr_scheduler.StepLR,
    verbose=10
)

# Proses Training
model.fit(
    X_train, y_train.reshape(-1, 1),
    eval_set=[(X_valid, y_valid.reshape(-1, 1))],
    eval_metric=["rmse"],
    max_epochs=200,
    patience=20,
    batch_size=256,
    virtual_batch_size=128
)

```

    /usr/local/lib/python3.12/dist-packages/pytorch_tabnet/abstract_model.py:82: UserWarning: Device used : cpu
      warnings.warn(f"Device used : {self.device}")
    

    epoch 0  | loss: 13861.86979| val_0_rmse: 116.86267|  0:00:00s
    epoch 10 | loss: 8824.26432| val_0_rmse: 91.99768|  0:00:00s
    epoch 20 | loss: 3257.35417| val_0_rmse: 57.90317|  0:00:01s
    epoch 30 | loss: 2578.75439| val_0_rmse: 57.58011|  0:00:02s
    epoch 40 | loss: 2388.11792| val_0_rmse: 57.8114 |  0:00:03s
    
    Early stopping occurred at epoch 42 with best_epoch = 22 and best_val_0_rmse = 56.41852
    

    /usr/local/lib/python3.12/dist-packages/pytorch_tabnet/callbacks.py:172: UserWarning: Best weights from best epoch are automatically used!
      warnings.warn(wrn_msg)
    

## 5. Evaluasi & Performa (Learning Curve)
Mari kita visualisasikan performa model selama masa pelatihan.

**Kesimpulan Evaluasi:**
- Kurva pembelajaran menunjukkan penurunan yang stabil dan signifikan pada *Training Loss* dan *Validation RMSE* di tahap awal.
- **Tidak terjadi overfitting yang berarti** karena pergerakan kurva validasi dan latih sangat dekat (gap sangat kecil).
- Proses training berhenti secara otomatis (*early stopping*) di sekitar epoch 42. Performa optimal (*best epoch*) didapat pada epoch 22 dengan skor kesalahan terendah (RMSE validasi) sebesar **56.41**.
- Model mencapai kestabilan (*convergence*) mulai di rentang epoch 20-25.



```python
# Visualisasi Learning Curve
history = model.history

fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(history.history['loss'], label='Train Loss', color='blue')
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Train Loss", color='blue')

ax2 = ax1.twinx()
ax2.plot(history.history['val_0_rmse'], label='Val RMSE', color='orange')
ax2.set_ylabel("Validation RMSE", color='orange')

plt.title("Learning Curve - TabNet")
fig.legend(loc="upper right", bbox_to_anchor=(1,1), bbox_transform=ax1.transAxes)
plt.grid(alpha=0.3)
plt.show()

```


    
<img width="790" height="479" alt="clothes-prices_13_0" src="https://github.com/user-attachments/assets/47f4d7b5-9cf1-47e5-8ac3-db4970f1b5ee" />



## 6. Penjelasan Model (Feature Importance / Explainability)
Salah satu keunggulan TabNet adalah kemampuannya untuk menjelaskan (explainability) faktor apa yang paling dipertimbangkan oleh model saat memprediksi harga.

**Kesimpulan Penting (Insights):**
- Fitur **Material (Bahan)** dan **Category (Kategori)** adalah dua faktor dominan yang paling berpengaruh kuat terhadap prediksi harga pakaian.
- Sebaliknya, fitur **Color (Warna)** adalah atribut yang pengaruhnya paling kecil di antara semua fitur yang ada.



```python
# Mengambil nilai matriks explainability dari model
explain_matrix, masks = model.explain(X_valid)

# Visualisasi Feature Importance
plt.figure(figsize=(8, 5))
plt.barh(cat_cols, explain_matrix.mean(axis=0), color='steelblue')
plt.title("Feature Importance (TabNet)")
plt.xlabel("Tingkat Kepentingan")
plt.ylabel("Fitur (Kolom)")
plt.grid(axis='x', alpha=0.3)
plt.show()

```


    
# Prediksi Harga Pakaian menggunakan TabNet (PyTorch)

Notebook ini berisi proses *machine learning* secara lengkap dan terstruktur untuk memprediksi harga pakaian. Model ini memanfaatkan **TabNet**, sebuah arsitektur *deep learning* canggih yang dirancang khusus untuk memproses data tabular.

### Teknologi (Tech Stack) yang Digunakan:
- **PyTorch**: Framework *deep learning* yang menjadi fondasi jalannya model.
- **pytorch-tabnet**: Library spesifik untuk mengimplementasikan algoritma TabNet.
- **skimpy**: Digunakan untuk Exploratory Data Analysis (EDA) yang cepat dan informatif.
- **scikit-learn**: Untuk pra-pemrosesan data (seperti *label encoding* dan *train-test split*).



```python
!pip install pytorch-tabnet skimpy kagglehub pandas matplotlib scikit-learn seaborn
```


```python
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import kagglehub
from pytorch_tabnet.tab_model import TabNetRegressor
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from skimpy import skim
```

## 1. Memuat Dataset
Dataset yang digunakan berasal dari Kaggle dengan nama `mrsimple07/clothes-price-prediction`. Dataset ini memiliki **1000 baris dan 6 kolom** yang terdiri dari: `Brand`, `Category`, `Color`, `Size`, `Material`, dan `Price`.



```python
# Mengunduh dataset
path = kagglehub.dataset_download("mrsimple07/clothes-price-prediction")
print("Path to dataset files:", path)

# Membaca file CSV
csv_file_path = os.path.join(path, os.listdir(path)[0])
df = pd.read_csv(csv_file_path)

# Menampilkan 5 baris pertama data
df.head()

```

    Downloading to /root/.cache/kagglehub/datasets/mrsimple07/clothes-price-prediction/1.archive...
    

    100%|██████████| 6.24k/6.24k [00:00<00:00, 12.4MB/s]

    Extracting files...
    Path to dataset files: /root/.cache/kagglehub/datasets/mrsimple07/clothes-price-prediction/versions/1
    

    
    




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Brand</th>
      <th>Category</th>
      <th>Color</th>
      <th>Size</th>
      <th>Material</th>
      <th>Price</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>New Balance</td>
      <td>Dress</td>
      <td>White</td>
      <td>XS</td>
      <td>Nylon</td>
      <td>182</td>
    </tr>
    <tr>
      <th>1</th>
      <td>New Balance</td>
      <td>Jeans</td>
      <td>Black</td>
      <td>XS</td>
      <td>Silk</td>
      <td>57</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Under Armour</td>
      <td>Dress</td>
      <td>Red</td>
      <td>M</td>
      <td>Wool</td>
      <td>127</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Nike</td>
      <td>Shoes</td>
      <td>Green</td>
      <td>M</td>
      <td>Cotton</td>
      <td>77</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Adidas</td>
      <td>Sweater</td>
      <td>White</td>
      <td>M</td>
      <td>Nylon</td>
      <td>113</td>
    </tr>
  </tbody>
</table>
</div>



## 2. Exploratory Data Analysis (EDA)
Pada tahap ini, kita memeriksa ringkasan statistik dataset dan memvisualisasikan distribusinya.

**Beberapa temuan (insight) dari data ini:**
- **Kebersihan Data**: Dataset ini sangat bersih karena tidak memiliki nilai yang hilang (*missing values* / NA) pada semua kolom.
- **Target Variabel (Price)**: Rata-rata harga pakaian adalah **106.3**, dengan sebaran data (standar deviasi) sebesar **53.7**.



```python
# Menampilkan ringkasan data secara statistik
skim(df)

```


<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">╭──────────────────────────────────────────────── skimpy summary ─────────────────────────────────────────────────╮
│ <span style="font-style: italic">         Data Summary         </span> <span style="font-style: italic">      Data Types       </span>                                                          │
│ ┏━━━━━━━━━━━━━━━━━━━┳━━━━━━━━┓ ┏━━━━━━━━━━━━━┳━━━━━━━┓                                                          │
│ ┃<span style="color: #008080; text-decoration-color: #008080; font-weight: bold"> Dataframe         </span>┃<span style="color: #008080; text-decoration-color: #008080; font-weight: bold"> Values </span>┃ ┃<span style="color: #008080; text-decoration-color: #008080; font-weight: bold"> Column Type </span>┃<span style="color: #008080; text-decoration-color: #008080; font-weight: bold"> Count </span>┃                                                          │
│ ┡━━━━━━━━━━━━━━━━━━━╇━━━━━━━━┩ ┡━━━━━━━━━━━━━╇━━━━━━━┩                                                          │
│ │ Number of rows    │ 1000   │ │ string      │ 5     │                                                          │
│ │ Number of columns │ 6      │ │ int64       │ 1     │                                                          │
│ └───────────────────┴────────┘ └─────────────┴───────┘                                                          │
│ <span style="font-style: italic">                                                    number                                                    </span>  │
│ ┏━━━━━━━━━━━━┳━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━┳━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━┓  │
│ ┃<span style="font-weight: bold"> column     </span>┃<span style="font-weight: bold"> NA   </span>┃<span style="font-weight: bold"> NA %    </span>┃<span style="font-weight: bold"> mean      </span>┃<span style="font-weight: bold"> sd      </span>┃<span style="font-weight: bold"> p0   </span>┃<span style="font-weight: bold"> p25       </span>┃<span style="font-weight: bold"> p50    </span>┃<span style="font-weight: bold"> p75   </span>┃<span style="font-weight: bold"> p100    </span>┃<span style="font-weight: bold"> hist     </span>┃  │
│ ┡━━━━━━━━━━━━╇━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━╇━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━┩  │
│ │ <span style="color: #008000; text-decoration-color: #008000">  Price   </span> │ <span style="color: #008080; text-decoration-color: #008080">   0</span> │ <span style="color: #008080; text-decoration-color: #008080">      0</span> │ <span style="color: #008080; text-decoration-color: #008080">    106.3</span> │ <span style="color: #008080; text-decoration-color: #008080">   53.7</span> │ <span style="color: #008080; text-decoration-color: #008080">  10</span> │ <span style="color: #008080; text-decoration-color: #008080">    59.75</span> │ <span style="color: #008080; text-decoration-color: #008080">   108</span> │ <span style="color: #008080; text-decoration-color: #008080">  150</span> │ <span style="color: #008080; text-decoration-color: #008080">    199</span> │ <span style="color: #008000; text-decoration-color: #008000"> ▇▇██▇▇ </span> │  │
│ └────────────┴──────┴─────────┴───────────┴─────────┴──────┴───────────┴────────┴───────┴─────────┴──────────┘  │
│ <span style="font-style: italic">                                                    string                                                    </span>  │
│ ┏━━━━━━━━━━┳━━━━┳━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━┓  │
│ ┃<span style="font-weight: bold">          </span>┃<span style="font-weight: bold">    </span>┃<span style="font-weight: bold">      </span>┃<span style="font-weight: bold">          </span>┃<span style="font-weight: bold">            </span>┃<span style="font-weight: bold">        </span>┃<span style="font-weight: bold">            </span>┃<span style="font-weight: bold"> chars per  </span>┃<span style="font-weight: bold"> words per   </span>┃<span style="font-weight: bold"> total      </span>┃  │
│ ┃<span style="font-weight: bold"> column   </span>┃<span style="font-weight: bold"> NA </span>┃<span style="font-weight: bold"> NA % </span>┃<span style="font-weight: bold"> shortest </span>┃<span style="font-weight: bold"> longest    </span>┃<span style="font-weight: bold"> min    </span>┃<span style="font-weight: bold"> max        </span>┃<span style="font-weight: bold"> row        </span>┃<span style="font-weight: bold"> row         </span>┃<span style="font-weight: bold"> words      </span>┃  │
│ ┡━━━━━━━━━━╇━━━━╇━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━┩  │
│ │ <span style="color: #008000; text-decoration-color: #008000"> Brand  </span> │ <span style="color: #008080; text-decoration-color: #008080"> 0</span> │ <span style="color: #008080; text-decoration-color: #008080">   0</span> │ <span style="color: #008000; text-decoration-color: #008000">  Nike  </span> │ <span style="color: #008000; text-decoration-color: #008000">  Under   </span> │ <span style="color: #008000; text-decoration-color: #008000">Adidas</span> │ <span style="color: #008000; text-decoration-color: #008000">  Under   </span> │ <span style="color: #008080; text-decoration-color: #008080">      7.23</span> │ <span style="color: #008080; text-decoration-color: #008080">        1.3</span> │ <span style="color: #008080; text-decoration-color: #008080">      1343</span> │  │
│ │          │    │      │          │ <span style="color: #008000; text-decoration-color: #008000">  Armour  </span> │        │ <span style="color: #008000; text-decoration-color: #008000">  Armour  </span> │            │             │            │  │
│ │ <span style="color: #008000; text-decoration-color: #008000">Category</span> │ <span style="color: #008080; text-decoration-color: #008080"> 0</span> │ <span style="color: #008080; text-decoration-color: #008080">   0</span> │ <span style="color: #008000; text-decoration-color: #008000"> Dress  </span> │ <span style="color: #008000; text-decoration-color: #008000"> Sweater  </span> │ <span style="color: #008000; text-decoration-color: #008000">Dress </span> │ <span style="color: #008000; text-decoration-color: #008000"> T-shirt  </span> │ <span style="color: #008080; text-decoration-color: #008080">       5.8</span> │ <span style="color: #008080; text-decoration-color: #008080">          1</span> │ <span style="color: #008080; text-decoration-color: #008080">      1000</span> │  │
│ │ <span style="color: #008000; text-decoration-color: #008000"> Color  </span> │ <span style="color: #008080; text-decoration-color: #008080"> 0</span> │ <span style="color: #008080; text-decoration-color: #008080">   0</span> │ <span style="color: #008000; text-decoration-color: #008000">  Red   </span> │ <span style="color: #008000; text-decoration-color: #008000">  Yellow  </span> │ <span style="color: #008000; text-decoration-color: #008000">Black </span> │ <span style="color: #008000; text-decoration-color: #008000">  Yellow  </span> │ <span style="color: #008080; text-decoration-color: #008080">      4.67</span> │ <span style="color: #008080; text-decoration-color: #008080">          1</span> │ <span style="color: #008080; text-decoration-color: #008080">      1000</span> │  │
│ │ <span style="color: #008000; text-decoration-color: #008000">  Size  </span> │ <span style="color: #008080; text-decoration-color: #008080"> 0</span> │ <span style="color: #008080; text-decoration-color: #008080">   0</span> │ <span style="color: #008000; text-decoration-color: #008000">   M    </span> │ <span style="color: #008000; text-decoration-color: #008000">   XXL    </span> │ <span style="color: #008000; text-decoration-color: #008000">  L   </span> │ <span style="color: #008000; text-decoration-color: #008000">   XXL    </span> │ <span style="color: #008080; text-decoration-color: #008080">      1.71</span> │ <span style="color: #008080; text-decoration-color: #008080">          1</span> │ <span style="color: #008080; text-decoration-color: #008080">      1000</span> │  │
│ │ <span style="color: #008000; text-decoration-color: #008000">Material</span> │ <span style="color: #008080; text-decoration-color: #008080"> 0</span> │ <span style="color: #008080; text-decoration-color: #008080">   0</span> │ <span style="color: #008000; text-decoration-color: #008000">  Silk  </span> │ <span style="color: #008000; text-decoration-color: #008000">Polyester </span> │ <span style="color: #008000; text-decoration-color: #008000">Cotton</span> │ <span style="color: #008000; text-decoration-color: #008000">   Wool   </span> │ <span style="color: #008080; text-decoration-color: #008080">      5.52</span> │ <span style="color: #008080; text-decoration-color: #008080">          1</span> │ <span style="color: #008080; text-decoration-color: #008080">      1000</span> │  │
│ └──────────┴────┴──────┴──────────┴────────────┴────────┴────────────┴────────────┴─────────────┴────────────┘  │
╰────────────────────────────────────────────────────── End ──────────────────────────────────────────────────────╯
</pre>




```python
# Set tema seaborn untuk visualisasi yang lebih rapi
sns.set_theme(style="whitegrid")

# 1. Distribusi Target: Price
plt.figure(figsize=(8, 5))
sns.histplot(df['Price'], kde=True, color='teal')
plt.title('Distribusi Harga Pakaian (Price)')
plt.xlabel('Harga')
plt.ylabel('Frekuensi')
plt.show()

# 2. Countplot untuk setiap fitur kategorikal
cat_features = ['Brand', 'Category', 'Color', 'Size', 'Material']

plt.figure(figsize=(15, 12))
for i, feature in enumerate(cat_features, 1):
    plt.subplot(3, 2, i)
    sns.countplot(y=df[feature], order=df[feature].value_counts().index, palette="viridis")
    plt.title(f'Distribusi Fitur: {feature}')
    plt.xlabel('Jumlah')
    plt.ylabel(feature)

plt.tight_layout()
plt.show()

# 3. Boxplot: Pengaruh fitur kategorikal terhadap Harga
plt.figure(figsize=(15, 12))
for i, feature in enumerate(cat_features, 1):
    plt.subplot(3, 2, i)
    sns.boxplot(x=df['Price'], y=df[feature], order=df[feature].value_counts().index, palette="Set2")
    plt.title(f'Sebaran Harga Berdasarkan {feature}')
    plt.xlabel('Harga')
    plt.ylabel(feature)

plt.tight_layout()
plt.show()

```


   
<img width="705" height="479" alt="clothes-prices_7_0" src="https://github.com/user-attachments/assets/e4797db2-1c10-4f7c-800f-3c7be6996450" />


    /tmp/ipykernel_5165/3779883396.py:18: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.countplot(y=df[feature], order=df[feature].value_counts().index, palette="viridis")
    /tmp/ipykernel_5165/3779883396.py:18: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.countplot(y=df[feature], order=df[feature].value_counts().index, palette="viridis")
    /tmp/ipykernel_5165/3779883396.py:18: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.countplot(y=df[feature], order=df[feature].value_counts().index, palette="viridis")
    /tmp/ipykernel_5165/3779883396.py:18: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.countplot(y=df[feature], order=df[feature].value_counts().index, palette="viridis")
    /tmp/ipykernel_5165/3779883396.py:18: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.countplot(y=df[feature], order=df[feature].value_counts().index, palette="viridis")
    


    
<img width="1483" height="1184" alt="clothes-prices_7_2" src="https://github.com/user-attachments/assets/06ee7076-02bc-4ff6-87ea-8c5596d09bb5" />



    /tmp/ipykernel_5165/3779883396.py:30: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.boxplot(x=df['Price'], y=df[feature], order=df[feature].value_counts().index, palette="Set2")
    /tmp/ipykernel_5165/3779883396.py:30: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.boxplot(x=df['Price'], y=df[feature], order=df[feature].value_counts().index, palette="Set2")
    /tmp/ipykernel_5165/3779883396.py:30: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.boxplot(x=df['Price'], y=df[feature], order=df[feature].value_counts().index, palette="Set2")
    /tmp/ipykernel_5165/3779883396.py:30: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.boxplot(x=df['Price'], y=df[feature], order=df[feature].value_counts().index, palette="Set2")
    /tmp/ipykernel_5165/3779883396.py:30: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.boxplot(x=df['Price'], y=df[feature], order=df[feature].value_counts().index, palette="Set2")
    
    
<img width="1483" height="1184" alt="clothes-prices_7_4" src="https://github.com/user-attachments/assets/f4f50001-382c-460a-a102-48978a72b1b1" />


## 3. Pra-pemrosesan Data (Preprocessing)
Karena sebagian besar fitur adalah teks (kategorikal), kita harus mengubahnya menjadi bentuk angka (numerik) menggunakan `LabelEncoder`.
Selain itu, kita memisahkan fitur (`X`) dan target (`y`), serta membagi dataset menjadi data latih (*training*) dan data validasi dengan porsi 80:20.



```python
# Memisahkan fitur (X) dan target (y)
X = df.drop(columns=["Price"])
y = df["Price"]

# Proses Label Encoding untuk semua kolom kategorikal
cat_cols = X.columns.tolist()
cat_idxs = []
cat_dims = []

for i, col in enumerate(cat_cols):
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    cat_idxs.append(i)
    # Menyimpan jumlah dimensi (kategori unik) untuk setiap kolom
    cat_dims.append(len(le.classes_))

# Pembagian data latih dan validasi (80% Train, 20% Validasi)
X_train, X_valid, y_train, y_valid = train_test_split(
    X.values, y.values, test_size=0.2, random_state=42
)

# Menentukan ukuran embedding (representasi vektor) untuk setiap kolom kategorikal
cat_emb_dim = [min(50, (dim + 1) // 2) for dim in cat_dims]

print(f"Dimensi X_train: {X_train.shape}")
print(f"Dimensi X_valid: {X_valid.shape}")

```

    Dimensi X_train: (800, 5)
    Dimensi X_valid: (200, 5)
    

## 4. Pelatihan Model (Training) TabNet
Kita melakukan inisialisasi model `TabNetRegressor`.

**Spesifikasi Hyperparameter:**
- **Algoritma Optimasi**: Menggunakan `Adam` dengan *learning rate* `2e-2`.
- **Ukuran Pemrosesan Data**: `batch_size` diatur sebesar `256`, dan `virtual_batch_size` diatur sebesar `128` untuk optimalisasi *Ghost Batch Normalization*.
- **Konfigurasi Pelatihan**: Pelatihan akan berjalan maksimal hingga `200 epoch`. Terdapat mekanisme `early stopping` dengan batas kesabaran (`patience`) 20 epoch. Artinya, jika metrik tidak membaik selama 20 putaran, proses *training* akan otomatis berhenti untuk menghindari *overfitting*.



```python
# Definisi Model TabNetRegressor
model = TabNetRegressor(
    cat_idxs=cat_idxs,
    cat_dims=cat_dims,
    cat_emb_dim=cat_emb_dim,
    optimizer_fn=torch.optim.Adam,
    optimizer_params=dict(lr=2e-2),
    scheduler_params={"step_size":50, "gamma":0.9},
    scheduler_fn=torch.optim.lr_scheduler.StepLR,
    verbose=10
)

# Proses Training
model.fit(
    X_train, y_train.reshape(-1, 1),
    eval_set=[(X_valid, y_valid.reshape(-1, 1))],
    eval_metric=["rmse"],
    max_epochs=200,
    patience=20,
    batch_size=256,
    virtual_batch_size=128
)

```

    /usr/local/lib/python3.12/dist-packages/pytorch_tabnet/abstract_model.py:82: UserWarning: Device used : cpu
      warnings.warn(f"Device used : {self.device}")
    

    epoch 0  | loss: 13861.86979| val_0_rmse: 116.86267|  0:00:00s
    epoch 10 | loss: 8824.26432| val_0_rmse: 91.99768|  0:00:00s
    epoch 20 | loss: 3257.35417| val_0_rmse: 57.90317|  0:00:01s
    epoch 30 | loss: 2578.75439| val_0_rmse: 57.58011|  0:00:02s
    epoch 40 | loss: 2388.11792| val_0_rmse: 57.8114 |  0:00:03s
    
    Early stopping occurred at epoch 42 with best_epoch = 22 and best_val_0_rmse = 56.41852
    

    /usr/local/lib/python3.12/dist-packages/pytorch_tabnet/callbacks.py:172: UserWarning: Best weights from best epoch are automatically used!
      warnings.warn(wrn_msg)
    

## 5. Evaluasi & Performa (Learning Curve)
Mari kita visualisasikan performa model selama masa pelatihan.

**Kesimpulan Evaluasi:**
- Kurva pembelajaran menunjukkan penurunan yang stabil dan signifikan pada *Training Loss* dan *Validation RMSE* di tahap awal.
- **Tidak terjadi overfitting yang berarti** karena pergerakan kurva validasi dan latih sangat dekat (gap sangat kecil).
- Proses training berhenti secara otomatis (*early stopping*) di sekitar epoch 42. Performa optimal (*best epoch*) didapat pada epoch 22 dengan skor kesalahan terendah (RMSE validasi) sebesar **56.41**.
- Model mencapai kestabilan (*convergence*) mulai di rentang epoch 20-25.



```python
# Visualisasi Learning Curve
history = model.history

fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(history.history['loss'], label='Train Loss', color='blue')
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Train Loss", color='blue')

ax2 = ax1.twinx()
ax2.plot(history.history['val_0_rmse'], label='Val RMSE', color='orange')
ax2.set_ylabel("Validation RMSE", color='orange')

plt.title("Learning Curve - TabNet")
fig.legend(loc="upper right", bbox_to_anchor=(1,1), bbox_transform=ax1.transAxes)
plt.grid(alpha=0.3)
plt.show()

```


    
<img width="790" height="479" alt="clothes-prices_13_0" src="https://github.com/user-attachments/assets/d4d620b5-56ab-4257-933d-ae7c18eb4f84" />


## 6. Penjelasan Model (Feature Importance / Explainability)
Salah satu keunggulan TabNet adalah kemampuannya untuk menjelaskan (explainability) faktor apa yang paling dipertimbangkan oleh model saat memprediksi harga.

**Kesimpulan Penting (Insights):**
- Fitur **Material (Bahan)** dan **Category (Kategori)** adalah dua faktor dominan yang paling berpengaruh kuat terhadap prediksi harga pakaian.
- Sebaliknya, fitur **Color (Warna)** adalah atribut yang pengaruhnya paling kecil di antara semua fitur yang ada.



```python
# Mengambil nilai matriks explainability dari model
explain_matrix, masks = model.explain(X_valid)

# Visualisasi Feature Importance
plt.figure(figsize=(8, 5))
plt.barh(cat_cols, explain_matrix.mean(axis=0), color='steelblue')
plt.title("Feature Importance (TabNet)")
plt.xlabel("Tingkat Kepentingan")
plt.ylabel("Fitur (Kolom)")
plt.grid(axis='x', alpha=0.3)
plt.show()

```

<img width="746" height="479" alt="clothes-prices_15_0" src="https://github.com/user-attachments/assets/a516b33f-b910-4c46-93d0-1c7460b5b251" />