# Kansas County Wheat Yield Prediction

County-level wheat yield forecasting for Kansas using Sentinel-2 NDVI, ERA5-Land weather, and USDA NASS yield data. Everything runs locally (no Colab/Jupyter required).

## Hızlı Başlangıç
1) Python ortamını kur:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
2) Zorunlu kimlik bilgilerini ayarla:
- USDA QuickStats: `export USDA_NASS_API_KEY=<key>`
- Planetary Computer: ekstra değişken gerekmez; `planetary_computer` otomatik token alır (aşağıda notlar var)
- ERA5: `~/.cdsapirc` dosyasına CDS API hesabını yaz (aşağıda örnek var).

3) Veri ve model pipeline'ını çalıştır:
```bash
python scripts/pipeline.py
# veya indirme adımlarını atlamak için:
# python scripts/pipeline.py --skip-sentinel --skip-era5 --skip-usda
```
Çıktılar `data/processed/model_features.parquet` ve `artifacts/models/yield_model.joblib` olarak kaydedilir.

## Veri İndirme Talimatları
### 1. İlçe Sınırları (TIGER/2018)
- Kaynak: https://www2.census.gov/geo/tiger/TIGER2018/COUNTY/tl_2018_us_county.zip  
- Script: `python -m src.data.download_boundaries`  
- Üretim: `data/interim/kansas_counties.parquet`

### 2. USDA NASS QuickStats (Yer Gerçeği)
- API anahtarı al: https://quickstats.nass.usda.gov/api  
- Ortam değişkeni: `export USDA_NASS_API_KEY=<key>`  
- Script: `python -m src.data.download_usda_yield`  
- Filtreler: `commodity=WHEAT`, `statisticcat=YIELD`, `agg=COUNTY`, `state=KS`, `unit=BU/ACRE`, `years=2017-2024`.  
- Üretim: `data/raw/usda_wheat_yield.csv`

**Manuel indirme seçeneği:** QuickStats web arayüzünde aynı filtrelerle CSV indirip `data/raw/usda_wheat_yield.csv` olarak kaydet.

### 3. ERA5-Land (Hava Verisi)
- CDS hesabı aç: https://cds.climate.copernicus.eu/  
- `~/.cdsapirc` içeriği örneği:
```
url: https://cds.climate.copernicus.eu/api
key: <api_key>   # artık UID prefix gerekmez
```
- Script: `python -m src.data.download_era5` (Kansas bounding box, Mart-Haziran, 2m sıcaklık & toplam yağış)  
- Ardından ilçeye göre agrega: `python -m src.features.aggregate_era5`  
- Üretim: `data/interim/era5_features.parquet`

**Manuel indirme seçeneği:** CDS web arayüzünde “ERA5-Land monthly means” datasetini seç, bölgeyi Kansas bounding box (`N=40.0031, W=-102.0517, S=36.9931, E=-94.5884`), ayları `03-06`, yılları `2017-2024`, değişkenleri `2m_temperature`, `total_precipitation` olarak indir. NetCDF dosyasını `data/raw/era5/era5_land_monthly_ks.nc` konumuna koy ve `python -m src.features.aggregate_era5` çalıştır.

### 4. Sentinel-2 NDVI
- Script: `python -m src.data.download_sentinel` (Mart-Haziran 2017-2024, cloud<40%, 100m çözünürlük, aylık median NDVI)  
- Üretim: `data/interim/ndvi_features.parquet`

**Planetary Computer kimliklendirme (önerilen, otomatik)**  
Varsayılan STAC: `https://earth-search.aws.element84.com/v1` (AWS Sentinel-2 COG, imzasız).  
PC kullanmak istersen `export STAC_URL=https://planetarycomputer.microsoft.com/api/stac/v1` yapabilirsin; `planetary_computer` token'ı otomatik alıp `pc.sign(item)` içinde imzalar.
```python
import planetary_computer as pc
from pystac_client import Client

client = Client.open("https://earth-search.aws.element84.com/v1")  # veya PC STAC
items = client.search(collections=["sentinel-2-l2a"], bbox=[-102.05, 36.99, -94.59, 40.00]).get_items()
signed = [pc.sign(item) for item in items]  # PC kullanıyorsan; AWS için sign gerekmez
```
- Çok sık token isteğinde 429 görürsen ücretsiz subscription key alıp `export PC_SDK_SUBSCRIPTION_KEY=<key>` yapabilirsin; bu veri içeriğini değil token alma limitini etkiler.
- İlle manuel token kullanmak istersen (gerekmez): `curl -s "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a"` çıktısındaki token'ı `export PC_SAS_TOKEN=<token>` olarak verebilirsin.

**Manuel indirme/işleme alternatifi:**  
Planetary Computer STAC veya AWS `sentinel-cogs` üzerinden Kansas için Mart-Haziran aylarında B04 ve B08 bantlarını indirip aylık median NDVI rasterları üret; her ay için ilçe ortalamasını hesapla ve `geoid,year,month,ndvi_mean` kolonlarıyla `data/interim/ndvi_features.parquet` oluştur.

## Özellik Oluşturma ve Model
- Özellik tablosu üret: `python -m src.features.build_features`  
  - NDVI, sıcaklık ve yağış aylık pivotlanır (`*_m03`, `*_m04`, `*_m05`, `*_m06`).  
  - Çıktı: `data/processed/model_features.parquet`
- Model eğitimi: `python -m src.models.train`  
  - Varsayılan model: RandomForest; test yılları: 2023-2024.  
  - Kaydedilen model: `artifacts/models/yield_model.joblib`

## CNN/Computer Vision Pipeline (uydu raster + hava kanalları)
Uydu rasterlarından (aylık median NDVI) üretilen 64x64 yaması ve sabit hava kanallarıyla CNN eğitimi:
1) NDVI rasterları pipeline ile gelir (`data/interim/ndvi_rasters/ndvi_YYYYMM.tif`). Atladıysan: `python -m src.data.download_sentinel`.
2) CNN veri seti oluştur (NDVI Mart-Haziran 4 kanal + hava için 2 sabit kanal, 64x64):
```bash
python scripts/build_cnn_dataset.py
```
   Çıktılar: `data/processed/cnn_dataset.npz` (X,y) ve `data/processed/cnn_metadata.parquet`.
3) CNN eğitimi (PyTorch; GPU varsa otomatik kullanır):
```bash
python -m src.models.train_cnn --epochs 20 --batch-size 16
```
   Model: `artifacts/models/cnn_model.pt`; loglarda train/val/test MAE/RMSE/R2. Hava kanalları county-year ortalama sıcaklık/yağışın sabit matrisleri olarak eklenir.

## Dosya Yapısı (özet)
- `src/data/`: indirme ve ham veri üretimi
- `src/features/`: ERA5 agregasyon ve nihai özellik birleşimi
- `src/models/`: eğitim ve değerlendirme
- `scripts/pipeline.py`: uçtan uca işlemci
- `scripts/build_cnn_dataset.py`: NDVI raster + ERA5 ile CNN veri seti üretimi
- `data/`: ham/interim/işlenmiş veri (git ignore)
- `artifacts/`: eğitilmiş modeller

## Performans Notları
- Sentinel-2 ve ERA5 indirmeleri birkaç GB olabilir; yeterli disk alanı ve bant genişliği gerektirir.
- Planetary Computer token'ı otomatik alınır; sık isteklerde rate-limit için `PC_SDK_SUBSCRIPTION_KEY` yardımcı olabilir.
- `scripts/pipeline.py --skip-*` bayraklarıyla mevcut verileri kullanarak sadece model/özellik adımlarını çalıştırabilirsin.
- CNN eğitimi CPU'da yavaş olabilir; GPU varsa otomatik kullanılır. Ek bağımlılıklar: `torch`, `torchvision`, `scikit-image`.

## CropNet (Hugging Face / PyPI) ile CNN Yield Tahmini
CropNet veri seti Sentinel-2 AG/NDVI görüntüleri (224x224), HRRR hava verisi ve USDA yield etiketlerini içerir; yield regression için uygundur.

1) Kurulum:
```bash
pip install cropnet ecmwflibs datasets huggingface_hub
```

2) Kansas için veri indirme (CropNet API):
```bash
python scripts/cropnet_download.py --crop-type "Winter Wheat" --years 2017,2018,2019,2020,2021,2022,2023
```
Varsayılan hedef: `data/cropnet/`. FIPS listesi Kansas ilçe sınırlarından otomatik çıkarılır.
Not: CropNet USDA linkleri şu an 2022'ye kadar mevcut; script USDA için 2023 ve sonrası yılları otomatik atlar.
Eğer indirme sırasında "Segmentation fault" alırsan adımları tek tek dene:
```bash
python scripts/cropnet_download.py --crop-type "Winter Wheat" --years 2017,2018,2019,2020,2021,2022 --skip-sentinel --skip-hrrr
python scripts/cropnet_download.py --crop-type "Winter Wheat" --years 2017,2018,2019,2020,2021,2022 --skip-usda --skip-hrrr --image-type NDVI
python scripts/cropnet_download.py --crop-type "Winter Wheat" --years 2017,2018,2019,2020,2021,2022 --skip-usda --skip-sentinel
```
AG indirmesinde segfault görürsen iş parçacığını düşür:
```bash
HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
python scripts/cropnet_download.py --crop-type "Winter Wheat" --years 2017,2018,2019,2020,2021,2022 \\
  --skip-usda --skip-hrrr --image-type AG --num-workers 1
```
Segfault devam ederse tek-thread Sentinel indirme modunu kullan:
```bash
HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
python scripts/cropnet_download.py --crop-type "Winter Wheat" --years 2017,2018,2019,2020,2021,2022 \\
  --skip-usda --skip-hrrr --image-type AG --num-workers 1 --sentinel-serial
```

3) CropNet Hugging Face (indirici sorunluysa alternatif):
```bash
python scripts/cropnet_hf_info.py --dataset CropNet/CropNet --split train
```
Örnek anahtarları öğrendikten sonra eğitim:
```bash
python -m src.models.train_cropnet_hf \
  --dataset CropNet/CropNet \
  --train-split train --val-split validation --test-split test \
  --image-keys NDVI \
  --ys-key ys --yl-key yl --target-key z \
  --epochs 10 --batch-size 8
```
`--image-keys NDVI,AG` ile iki görüntüyü birleştirip (kanal olarak) eğitebilirsin.

4) HF üzerinden sadece Kansas AG/NDVI indir (segfault'a takılmaz, local CropNet yapısına kopyalar):
```bash
python scripts/cropnet_hf_download_sentinel.py --state KS --years 2017,2018,2019,2020,2021,2022 --image-type BOTH
```
Bu komut, HF deposundaki `Sentinel-2 Imagery/...` dosyalarını `data/cropnet/Sentinel/data/...` altına kopyalar.

5) HF üzerinden Kansas HRRR CSV indir (computed HRRR; local layout'a kopyalar):
```bash
python scripts/cropnet_hf_download_hrrr.py --state KS --years 2017,2018,2019,2020,2021,2022
```

6) CropNet konfig dosyaları (otomatik):
```bash
python scripts/cropnet_build_configs.py --image-type NDVI --crop-type WinterWheat --require-hrrr
```

Eğer USDA dosyalarındaki Kansas satırları çok azsa, QuickStats verisinden CropNet formatı üret:
```bash
python scripts/cropnet_build_usda_from_quickstats.py
```
Sonra config üretimini tekrar çalıştır.

7) CropNet konfig dosyaları (manuel):
CropNet `DataLoader`/dataset sınıfları JSON config ister (örnek: `soybeans_train.json`). Bu JSON formatını CropNet dökümantasyonuna göre düzenleyip `data/cropnet/` altında sakla.  
Örn: `data/cropnet/ks_train.json`, `data/cropnet/ks_val.json`, `data/cropnet/ks_test.json`.

8) CNN eğitimi:
```bash
python -m src.models.train_cropnet \
  --base-dir data/cropnet \
  --train-config data/cropnet/ks_train.json \
  --val-config data/cropnet/ks_val.json \
  --test-config data/cropnet/ks_test.json \
  --crop-type "Winter Wheat" \
  --epochs 20 --batch-size 8
```
Model çıktısı: `artifacts/models/cropnet_model.pt`.
