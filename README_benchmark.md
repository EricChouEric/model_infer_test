# YOLO Model Inference Benchmark

這是一個用於測試不同數量、圖像大小、模型大小在 Hailo NPU 上推論速度的基準測試工具。

## 文件結構

- `main.py` - 主控制器，協調所有測試
- `test_n1.py` - N=1 單一模型推論測試
- `test_n2.py` - N=2 雙模型切換推論測試  
- `test_n3.py` - N=3 三模型切換推論測試
- `nxva/` - YOLO 依賴包（不可修改）

## 使用方法

### 1. 運行完整基準測試

```bash
python main.py --test-img /path/to/test/image.jpg
```

### 2. 指定測試參數

```bash
python main.py \
    --versions yolov5 yolo11 \
    --sizes n s m \
    --img-sizes 224 512 \
    --test-img /path/to/test/image.jpg \
    --output-dir ./test_results \
    --iterations 10 \
    --warmup-iterations 2 \
    --test-types n1 n2 n3 n3-no-switch
```

### 3. 運行單一測試

#### N=1 測試（單一模型）
```bash
python test_n1.py \
    --version yolov5 \
    --size n \
    --img-size 224 \
    --test-img /path/to/test/image.jpg \
    --iterations 10 \
    --warmup-iterations 2 \
    --output-file result.csv
```

#### N=2 測試（雙模型切換）
```bash
python test_n2.py \
    --v1 yolov5 --s1 n --img1 224 \
    --v2 yolo11 --s2 s --img2 512 \
    --test-img /path/to/test/image.jpg \
    --iterations 10 \
    --warmup-iterations 2 \
    --output-file result.csv
```

#### N=3 測試（三模型切換）
```bash
python test_n3.py \
    --test-type switching \
    --v1 yolov5 --s1 n --img1 224 \
    --v2 yolo11 --s2 s --img2 512 \
    --v3 yolov5 --s3 m --img3 224 \
    --test-img /path/to/test/image.jpg \
    --iterations 10 \
    --warmup-iterations 2 \
    --output-file result.csv
```

#### N=3 無切換測試（同一模型推論3次）
```bash
python test_n3.py \
    --test-type no-switch \
    --version yolov5 \
    --size n \
    --img-size 224 \
    --test-img /path/to/test/image.jpg \
    --iterations 10 \
    --warmup-iterations 2 \
    --output-file result.csv
```

## 參數說明

### main.py 參數
- `--versions`: YOLO 版本列表 (預設: ['yolov5', 'yolo11'])
- `--sizes`: 模型大小列表 (預設: ['n', 's', 'm'])
- `--img-sizes`: 圖像大小列表 (預設: [224, 512])
- `--test-img`: 測試圖像路徑 (必需)
- `--output-dir`: 輸出目錄 (預設: './test_results')
- `--iterations`: 測量迭代次數 (預設: 10)
- `--warmup-iterations`: Warmup 迭代次數 (預設: 1)
- `--test-types`: 測試類型 (預設: ['n1', 'n2', 'n3', 'n3-no-switch'])

### 個別測試文件參數
- `--version`: YOLO 版本
- `--size`: 模型大小 (n/s/m)
- `--img-size`: 圖像大小
- `--test-img`: 測試圖像路徑
- `--output-dir`: 輸出目錄
- `--iterations`: 測量迭代次數
- `--output-file`: 結果輸出文件

## 輸出結果

### CSV 文件
- `n1_results.csv` - N=1 測試結果
- `n2_results.csv` - N=2 測試結果
- `n3_results.csv` - N=3 測試結果
- `n3_no_switch_results.csv` - N=3 無切換測試結果
- `benchmark_consolidated.csv` - 所有結果合併

### Excel 文件
- `benchmark_results.xlsx` - 包含所有結果的工作表

## 結果字段

每個測試結果包含以下字段：
- `test_type`: 測試類型
- `n`: 模型數量
- `model_version`: 模型版本
- `model_size`: 模型大小
- `model_img_size`: 圖像大小
- `fps`: 每秒幀數
- `elapsed_s`: 總耗時（秒）
- `iterations`: 測量迭代次數
- `timestamp`: 測試時間戳

## 注意事項

1. 確保 HEF 模型文件存在於 `./src/weights/` 目錄下
2. 測試圖像必須是可讀的圖像文件
3. 確保有足夠的磁盤空間存儲結果
4. 測試過程可能需要較長時間，特別是 N=3 測試

## 範例輸出

```
🚀 Starting YOLO Benchmark Controller
Versions: ['yolov5', 'yolo11']
Sizes: ['n', 's', 'm']
Image sizes: [224, 512]
Test image: /path/to/test/image.jpg
Output directory: ./test_results
Measure iterations: 10
Test types: ['n1', 'n2', 'n3', 'n3-no-switch']

🚀 Starting N=1 Tests
============================================================
單模型設定總數: 12 種

[1/12] Testing yolov5n_224
  ✅ Success: FPS: 45.2
...
```
