# FreshGuard — Hệ thống Kiểm tra & Cảnh báo Hư hỏng Trái cây

## 1. Ý tưởng
**FreshGuard** là ứng dụng thị giác máy tính hỗ trợ nhân viên sơ chế, phân loại nông sản tại kho thu mua hoặc quầy sơ chế phát hiện sớm trái cây bị hư hỏng/nấm mốc trước khi đóng gói. Hệ thống nhận ảnh tĩnh hoặc luồng video khay/rổ trái cây, phát hiện từng quả thuộc 2 lớp (`fresh_fruit`, `rotten_fruit`), tự động đếm số lượng, tính tỷ lệ hư hỏng, phát hiện cặp quả hỏng nằm sát quả tươi (nguy cơ lây mốc chéo) và xuất quyết định vận hành (`PASS`, `SORT_REQUIRED`, `REJECT_LOT`). Mục tiêu chất lượng: vượt baseline zero-shot về F1 và Precision trên tập test chưa từng thấy, giữ độ trễ suy luận dưới 50 ms/ảnh để xử lý được luồng video, đồng thời tránh cảnh báo chớp tắt bằng bộ lọc trễ $N/M$ frame.

## 2. Dữ liệu (data card)
Dữ liệu được xây dựng bằng pipeline tự động trong `src/data_pipeline.py` kết hợp rà soát/sửa nhãn thủ công trên `val` và `test` qua `dataset/label_overrides.json`, ghi đầy đủ nguồn gốc tại `dataset/manifest.csv`:

- **Phần tải chọn lọc từ Wikimedia Commons Categories (`wikimedia_curated`)**: 116 ảnh thật sau rà soát (từ 101 `source_group` tác giả khác nhau), chỉ lấy các giấy phép mở (`CC BY-SA 4.0`, `CC BY 2.0`, `CC BY-SA 3.0`, `CC BY 4.0`, `Public domain`, `CC0`, `CC BY 3.0`) cho táo, cam, chanh, chuối, lê, cà chua tươi và quả bị thối/mốc (`Monilinia`, `Penicillium`, `Venturia`). Tự động loại ảnh chứa người, biểu đồ, bìa sách/tạp chí, trùng lặp SHA-1 và chuẩn hóa xoay EXIF.
- **Phần tự tổng hợp chỉ trên tập train (`synthetic_tray`)**: 90 ảnh khay đa vật thể (`640x640`) ghép từ các cutout tách nền GrabCut lấy **duy nhất từ ảnh `train`**, đặt lên nền gỗ/bìa/khay kèm bóng đổ và góc xoay ngẫu nhiên để tăng mẫu nhiều quả sát nhau.
- **Cách gán nhãn & rà nhãn**: đề xuất box nháp bằng `YOLO-World` (`yolov8s-worldv2.pt`) + kiểm phân loại crop bằng `CLIP ViT-B/32`. Toàn bộ tập `val` và `test` được xuất lưới ảnh kiểm tra (`docs/label_check_val_grid.jpg`, `docs/label_check_test_grid.jpg`) để rà bằng mắt và sửa 13 file sai nhãn nháp (loại ảnh đen trắng, ảnh nhộng bướm, ảnh chụp trùng góc; sửa lớp cho quả lê/chanh/táo tươi bị chấm nhầm và gộp box nải chuối) trước khi train.
- **Chia split không rò rỉ**: gom nhóm tuyệt đối theo `source_group` (tác giả) và kiểm tra trùng `sha1` qua `check_split_leakage()`:
  - `train`: `171` ảnh (`81` ảnh thật từ `71` tác giả + `90` ảnh tổng hợp từ cutout `train`; `261` box `fresh_fruit`, `228` box `rotten_fruit`).
  - `val`: `17` ảnh thật từ `15` tác giả độc lập (`28` box `fresh_fruit`, `7` box `rotten_fruit`).
  - `test`: `18` ảnh thật từ `15` tác giả độc lập (`31` box `fresh_fruit`, `6` box `rotten_fruit`).
- **Riêng tư**: toàn bộ tập ảnh chỉ gồm trái cây, không chứa khuôn mặt người hay biển số xe.

## 3. Model và train
- **Bài toán & Kiến trúc**: 2D Object Detection (2 lớp `fresh_fruit`, `rotten_fruit`) dùng `YOLO26n` (`yolo26n.pt`, 2.39M tham số sau fuse, 5.4 GFLOPs). Chọn bản nano để trọng số nhẹ (`5.18 MB < 50 MB`) và suy luận nhanh trên GPU phổ thông.
- **Cấu hình train**: `epochs=35`, `imgsz=416`, `batch=12`, `optimizer=AdamW` (`lr0=0.001667`), `amp=True`, `workers=0`, `seed=42`.
- **Môi trường & Thời gian**: train trực tiếp trên máy cục bộ dùng `NVIDIA GeForce RTX 3050 Laptop GPU` (4 GB VRAM, PyTorch `2.14.1+cu126`, Ultralytics `8.4.225`), hết `0.058 giờ` (~3.5 phút) cho cấu hình được chọn.
- **Chọn mô hình trên `val`**: chạy so sánh giữa train chỉ ảnh thật (`baseline_real_only`) và ảnh thật + tổng hợp (`final_real_plus_synth`); chọn `baseline_real_only` vì đạt `val mAP50 = 0.849` cao hơn (`0.785`). Trọng số lưu tại `models/final.pt`, log train lưu tại `docs/train-log.csv`.

## 4. Đo trung thực
Sau khi chốt trọng số `models/final.pt`, thực hiện quét ngưỡng trên `val` (`docs/val-threshold-sweep.csv`) và chọn ngưỡng `conf = 0.20` (đạt `val F1 = 0.738`, `val Precision = 0.800`, `val Recall = 0.686`, `rotten_recall = 0.714`), lưu vào `models/conf.txt`. Sau đó mới mở khóa đo **đúng 1 lượt** trên tập `test` (`18` ảnh, `37` vật thể thật, tốc độ trung bình `42.3 ms/ảnh`, chi tiết tại `docs/test-metrics.txt`):

Kết quả test: mAP50 = 0.528, mAP50-95 = 0.425, Precision = 0.667, Recall = 0.432, F1 = 0.525

- Chi tiết theo lớp ở ngưỡng vận hành `conf = 0.20` (`TP = 16`, `FP = 8`, `FN = 21`):
  - `fresh_fruit`: `Precision = 0.929`, `Recall = 0.419`, `F1 = 0.578` (`TP=13, FP=1, FN=18`).
  - `rotten_fruit`: `Precision = 0.300`, `Recall = 0.500`, `F1 = 0.375` (`TP=3, FP=7, FN=3`).

**Phân tích các lỗi thật trên tập test** (ảnh trái là Ground Truth, ảnh phải là dự đoán của model):

1. **Bỏ sót quả trong cụm xếp chồng sát nhau (`FN`)**: Trên ảnh 7 quả cam (`wiki_cogdogblog_ccd5cd1236`), model chỉ phát hiện 1/7 quả (bỏ sót 6 quả đứng sát nhau). Nguyên nhân là phần lớn ảnh thật trong `baseline_real_only` chỉ có 1–2 quả tách rời nên model yếu với cảnh nhiều quả che khuất một phần.
   ![Lỗi bỏ sót nhiều quả cam xếp sát nhau](docs/errors/error_01_wiki_cogdogblog_ccd5cd1236.jpg)

2. **Nhầm đốm tự nhiên / giọt nước trên vỏ quả tươi thành quả hỏng (`misclassified_as_rotten_fruit`)**: Trên ảnh chuối chín có đốm nâu đường tự nhiên (`wiki_assianir_fa35f2ca46`) và ảnh táo đỏ phủ giọt nước (`wiki_mohandoss_sampath_33b0779aed`), kết cấu lốm đốm khiến model dự đoán sai thành `rotten_fruit` (`conf=0.50`).
   ![Lỗi nhầm đốm chuối chín và giọt nước trên táo](docs/errors/error_06_wiki_assianir_fa35f2ca46.jpg)
   ![Lỗi nhầm giọt nước trên táo đỏ thành rotten_fruit](docs/errors/error_07_wiki_mohandoss_sampath_33b07.jpg)

3. **Dự đoán trùng box khác lớp & báo nhầm nền lá cây (`FP`)**: Trên ảnh táo trên cành (`wiki_digihum_3e3b4cc106`), model bắt đúng 3 quả `fresh_fruit` nhưng sinh thêm box `rotten_fruit` (`conf=0.45`) đè lên quả góc trên trái do không dùng class-agnostic NMS. Trên ảnh 2 quả lê mốc (`wiki_algirdas_..._46074c71d7`), model tách đúng 2 quả lê mốc nhưng tạo 1 `FP` lên lá cây (`conf=0.43`), đồng thời làm lộ giới hạn của nhãn GT khi box GT ban đầu gộp chung cả 2 quả thành 1 box.
   ![Lỗi dự đoán hai box đè lên nhau khác lớp](docs/errors/error_08_wiki_digihum_3e3b4cc106.jpg)
   ![Lỗi báo nhầm lá cây và giới hạn box GT gộp trên hai quả lê mốc](docs/errors/error_03_wiki_algirdas_at_lithuanian_.jpg)

- **Giới hạn của phép đo**: Tập `test` hiện có `18` ảnh với chỉ `6` instance `rotten_fruit`, nên mỗi ca `FP`/`FN` làm dao động mạnh Precision/Recall của lớp `rotten_fruit`. Ngoài ra, một vài ảnh nhiều quả sát nhau như `wiki_judgefloro_db32c2cd35` hoặc `wiki_algirdas_..._46074c71d7` vẫn còn thiếu hoặc gộp box ở khâu nhãn nháp ban đầu.

## 5. App
Ứng dụng web xây dựng bằng **Streamlit** (`src/app.py`) kết hợp module luật quyết định thuần Python (`src/logic.py`):

- **Đếm & Quyết định lô (`evaluate_lot`)**: Lọc dự đoán theo ngưỡng `conf` từ `models/conf.txt` (có thanh kéo thử trực tiếp trên giao diện), đếm số quả `fresh_fruit`, `rotten_fruit`, số ca cận ngưỡng tin cậy, tính tỷ lệ hư hỏng (`spoilage_rate`) và phân loại lô thành 4 mức: `EMPTY`, `PASS` (đạt chuẩn đóng gói), `SORT_REQUIRED` (nhặt bỏ quả hỏng) và `REJECT_LOT` (từ chối/cách ly khi tỷ lệ hỏng `>= 20%` hoặc `>= 2` quả hỏng).
- **Cảnh báo lây nhiễm chéo (`find_cross_contamination_pairs`)**: Tính khoảng cách chuẩn hóa theo đường chéo box; nếu quả hỏng nằm sát quả tươi (`<= 0.85`), vẽ đường cảnh báo màu vàng và gắn khuyến nghị cách ly ngay.
- **Ổn định luồng video (`HysteresisAlert` & `SlidingCountSmoother`)**: Chỉ bật cảnh báo sau `N` frame liên tiếp thấy hư hỏng và tắt sau `M` frame liên tiếp an toàn (mặc định `N=3, M=5`), kết hợp lấy trung vị số lượng trong cửa sổ `7–10` frame để chống nhấp nháy. Giao diện hỗ trợ tải lên ảnh/video `.mp4` hoặc mô phỏng băng chuyền từ tập ảnh test và xuất báo cáo JSON.

Demo: docs/demo.gif

## 6. Thử nghiệm thêm (tuỳ chọn)
Thực hiện **2 so sánh công bằng**:

1. **Thử nghiệm trên cùng tập `val` (`docs/val-experiments.csv`)**: Kiểm chứng tác dụng của 90 ảnh khay đa vật thể tổng hợp (`synthetic_tray`) bổ sung vào `train` với cùng kiến trúc `YOLO26n`, `35 epochs`, `imgsz=416`, `seed=42`:

| Tag | Dữ liệu train | `val mAP50` | `val mAP50-95` | `val Precision` | `val Recall` | Chọn |
|---|---|---:|---:|---:|---:|---|
| `baseline_real_only` | 81 ảnh thật Wikimedia | **0.849** | **0.714** | 0.665 | **0.807** | Có |
| `final_real_plus_synth` | 81 thật + 90 ghép GrabCut | 0.785 | 0.706 | **0.965** | 0.582 | Không |

Kết quả cho thấy ảnh ghép GrabCut làm model quá tự tin ở biên cắt nhân tạo (Precision tăng vọt lên `0.965` nhưng Recall trên ảnh thực tụt xuống `0.582`), nên lựa chọn giữ `baseline_real_only` theo `val` là hợp lý.

2. **So sánh với baseline zero-shot trên cùng tập `test` (`docs/test-metrics.txt`)**: Chốt ngưỡng của `YOLO-World` (`yolov8s-worldv2.pt`) trên `val` (`conf = 0.15`), sau đó đo cùng 1 lượt trên `test`:

| Mô hình | Chốt ngưỡng trên `val` | `test Precision` | `test Recall` | `test F1` | Tốc độ (ms/ảnh) |
|---|---:|---:|---:|---:|---:|
| `YOLO-World` (zero-shot) | `0.15` | 0.380 | **0.514** | 0.437 | **38.0** |
| `YOLO26n` fine-tuned (`models/final.pt`) | `0.20` | **0.667** | 0.432 | **0.525** | 42.3 |

Mô hình tự fine-tune vượt zero-shot `+0.088 F1` và tăng gần gấp đôi độ chính xác báo cảnh báo (`Precision 0.667` vs `0.380`) với dung lượng chỉ `5.18 MB`.

## 7. Hạn chế và bước tiếp
- **Hạn chế ngoài đời thực**:
  - Độ phân giải train thấp (`416 px`) và ít ảnh thực tế nhiều quả xếp chồng nên dễ bỏ sót quả trong rổ đông hoặc quả bị che một phần.
  - Mô hình dễ nhầm các mẫu có đốm tự nhiên (chuối chín chấm nâu, táo đọng giọt nước, chanh vỏ sần) với bệnh nấm mốc; ngược lại có thể bỏ sót quả mới thối mặt dưới chưa lộ vết mốc.
  - Dữ liệu Wikimedia đa dạng điều kiện chụp nhưng chưa phản ánh đồng nhất góc camera cố định từ trên xuống của băng chuyền thực tế.
- **Nếu có thêm 1 tuần**:
  1. Tự chụp thêm 150–200 ảnh thực tế bằng điện thoại dưới góc camera khay/băng chuyền cố định, gán box tay đầy đủ cho mọi quả chồng lấp và thêm lớp hard-negative (chuối chín đốm, quả ướt nước).
  2. Thử fine-tune `YOLO26s` ở `imgsz=640`, bật class-agnostic NMS và tách riêng ngưỡng/kiểm tra lại toàn bộ nhãn cụm đông trên `val` và `test`.

## 8. Cách chạy lại
- **Đường dẫn trong repo**: dataset (`dataset/data.yaml`, `dataset/data_real_only.yaml`, `dataset/manifest.csv`, `dataset/label_overrides.json`), trọng số (`models/final.pt`), ngưỡng tối ưu (`models/conf.txt`), log (`docs/train-log.csv`, `docs/val-experiments.csv`, `docs/val-threshold-sweep.csv`, `docs/test-metrics.txt`), ảnh lỗi (`docs/errors/`), demo (`docs/demo.gif`). Tất cả tệp cần thiết nằm trực tiếp trong repo, không cần tải ngoài.

```sh
# 1. Cài môi trường Python >= 3.10 (ví dụ tạo venv ngoài repo trên Windows)
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. (Tuỳ chọn) Tái tạo dataset từ Wikimedia Commons và áp dụng rà nhãn
python src/data_pipeline.py --per-category 35 --per-query 20 --max-per-author 2 --synth-count 90
python src/data_pipeline.py --apply-overrides

# 3. Train & so sánh cấu hình trên val, xuất models/final.pt và docs/train-log.csv
python src/train.py --mode compare --epochs 35 --imgsz 416 --batch 12

# 4. Chọn ngưỡng trên val, đo 1 lượt trên test và lưu docs/test-metrics.txt + docs/errors/
python src/evaluate.py

# 5. Tạo GIF demo và chạy ứng dụng web Streamlit
python src/make_demo.py
streamlit run src/app.py

# 6. Chạy unit test và kiểm tra định dạng nộp bài
pytest -v
PYTHONUTF8=1 python verify.py
```
