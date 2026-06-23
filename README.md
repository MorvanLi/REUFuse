# REUFuse
Codes for ***REUFuse: Rotation-Equivariant Unfolding Fusion Network
for Multi-Focus Image Fusion.***


## 🌐 Usage

### ⚙ Network Architecture

Our REUFuse is implemented in ``network.py``.

### 🏊 Training
**1. Virtual Environment**
```
# create virtual environment
conda create -n reufuse python=3.8.10
conda activate reufuse
# select pytorch version yourself
# install reufuse requirements
pip install -r requirements.txt
```

**2. Data Preparation**


Download the Real-MFF dataset and place it in the ``'./train_data/'`` directory following the structure expected by the code. For example:

 ```
  train_data/
└── Real-MFF/
    ├── imageA/
    │   ├── 001_A.png
    │   ├── 002_A.png
    │   ├── ...
    ├── imageB/
    │   ├── 001_B.png
    │   ├── 002_B.png
    │   ├── ...
    └── Fusion/
        ├── 001_F.png
        ├── 002_F.png
        ├── ...
 ```

**3. REUFuse Training**

Run 
```
python train.py
```
and the trained model is available in ``'./weights/'``.

### 🏄 Testing

**1. Test datasets**

The test datasets used in the paper have been stored in ``'./test_img/Lytro'``, ``'./test_img/MFFW'``, ``'./test_img/MFI-WHU'`` and ``'./test_img/Road-MF'`` .

**2. REUFuse Testing**

Run 
```
python mian.py
```
