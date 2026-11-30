# Tối ưu siêu tham số XGBoost: Random Search và Bayesian Optimization (TPE)

Đồ án môn **Nhập môn tối ưu hóa** (Trường Đại học Văn Lang).

Bài toán: dự đoán khách hàng có đăng ký **tiền gửi có kỳ hạn** hay không (bộ dữ liệu công khai *Bank Marketing*, UCI #222). Đồ án so sánh hai phương pháp tối ưu siêu tham số cho XGBoost, **Random Search** và **Bayesian Optimization (thuật toán TPE trong Optuna)**, với cùng không gian tìm kiếm, cùng cách đánh giá và cùng ngân sách 30 lần thử, lặp lại với 5 seed.

## Kết quả chính

Trung bình ± độ lệch chuẩn qua 5 seed (42 đến 46). Mục tiêu tối ưu là ROC-AUC trung bình trên Stratified 5-fold CV (tập huấn luyện); tập kiểm tra chỉ dùng một lần ở cuối.

| Cấu hình | ROC-AUC CV | ROC-AUC Test | PR-AUC Test |
|---|---|---|---|
| XGBoost mặc định | 0,7688 | 0,7759 | 0,4299 |
| Random Search | 0,7999 ± 0,0010 | 0,8065 ± 0,0010 | 0,4695 ± 0,0030 |
| TPE | 0,8005 ± 0,0004 | 0,8070 ± 0,0012 | 0,4690 ± 0,0035 |

Nhận xét ngắn:

- Tối ưu siêu tham số cải thiện ROC-AUC khoảng 0,031 (khoảng 4%) so với cấu hình mặc định, và mức cải thiện giữ nguyên trên tập kiểm tra.
- Giữa hai phương pháp, chênh lệch rất nhỏ (TPE cao hơn khoảng 0,0006 trên CV) và **chưa có ý nghĩa thống kê** (Wilcoxon p = 0,44; với 5 seed, p nhỏ nhất có thể đạt là 0,0625).
- TPE lấy mẫu hiệu quả hơn ở các lần thử có dẫn hướng và ổn định hơn qua các seed, nhưng chạy lâu hơn khoảng 25%.

Chi tiết xem trong báo cáo đồ án và thư mục `results/`.

## Prototype web (chạy trên máy, localhost)

Ngoài script thực nghiệm, repo có một **ứng dụng web chạy cục bộ** (Flask) với 3 chức năng:

1. **Dự đoán khách hàng:** nhập hồ sơ (hoặc chọn khách mẫu từ tập kiểm tra), nhận xác suất đăng ký tiền gửi, quyết định "nên ưu tiên gọi" theo ngưỡng đã chọn trên tập huấn luyện, và 6 yếu tố ảnh hưởng nhiều nhất (giải thích bằng giá trị SHAP của XGBoost).
2. **Demo tối ưu siêu tham số trực tiếp:** Random Search và TPE lần lượt thử từng cấu hình trên một mẫu con của dữ liệu; đường hội tụ cập nhật theo thời gian thực.
3. **Kết quả thực nghiệm:** biểu đồ cột so sánh, biểu đồ theo từng seed, bảng thống kê, độ quan trọng siêu tham số và đặc trưng, thư viện hình (bấm để phóng to).

Giao diện viết bằng HTML/CSS/JS thuần (không cần Internet): chế độ sáng/tối, đồng hồ đo xác suất dạng vòng, dự đoán cập nhật tức thì khi kéo thanh trượt, cuộc đua Random Search và TPE hiển thị theo thời gian thực, dùng được trên điện thoại.

```bash
pip install -r requirements.txt
python app.py --data bank-full.csv      # bỏ --data nếu muốn tự tải dữ liệu từ UCI
```

**Quan trọng:** phải chạy `python app.py` rồi mở địa chỉ http://127.0.0.1:5000 trong trình duyệt. Nếu bấm đúp mở thẳng file `static/index.html`, trang sẽ không có dữ liệu (không có máy chủ phía sau) và hiện thông báo lỗi màu đỏ.

Lần chạy đầu, app tự huấn luyện mô hình (khoảng 10 đến 60 giây) và lưu vào `models/model.joblib`, rồi mở trình duyệt tại http://127.0.0.1:5000. Tùy chọn: `--port 5001` (nếu cổng 5000 đang bận), `--no-browser`. Có thể huấn luyện riêng bằng `python train_model.py --data bank-full.csv`.

Mô hình dùng cấu hình có ROC-AUC CV cao nhất trong 10 lượt thực nghiệm (đọc từ `results/results.json`), huấn luyện trên cùng tập Train (80%, `random_state = 42`) như trong báo cáo; ROC-AUC Test được in ra sau khi huấn luyện để đối chiếu.

> Lưu ý về điểm số: mô hình dùng `scale_pos_weight` để bù lớp hiếm nên **điểm dự đoán không phải xác suất đã hiệu chuẩn**. Giao diện vì vậy hiển thị thêm "tỉ lệ đăng ký thực tế" của nhóm khách có điểm tương tự, đo trên tập kiểm tra.

> Lưu ý: đây là sản phẩm minh họa học thuật, dữ liệu là chiến dịch 2008 đến 2010 của một ngân hàng Bồ Đào Nha, không dùng để ra quyết định thật.

## Cấu trúc thư mục

```
.
├── hpo_xgb_bank.py      # toàn bộ mã thực nghiệm (HPO)
├── train_model.py       # huấn luyện mô hình cuối cho web
├── app.py               # máy chủ web Flask (prototype)
├── static/index.html    # giao diện web
├── requirements.txt     # thư viện cần cài
├── README.md
├── models/              # (tự sinh) mô hình đã huấn luyện, không đưa lên git
└── results/             # kết quả đã chạy
    ├── results.json     # tổng hợp số liệu
    ├── trials_all.csv   # toàn bộ các lần thử
    ├── runs/            # kết quả từng lượt chạy (method x seed)
    └── *.png            # hình: hội tụ, biểu đồ hộp, ROC/PR, ma trận nhầm lẫn, độ quan trọng...
```

## Cài đặt và chạy

```bash
pip install -r requirements.txt

# Cách 1: để script tự tải dữ liệu từ UCI (cần Internet)
python hpo_xgb_bank.py

# Cách 2: dùng file bank-full.csv đã tải
#   https://archive.ics.uci.edu/dataset/222/bank+marketing  (giải nén bank.zip)
python hpo_xgb_bank.py --data bank-full.csv

# Chạy thử nhanh (vài phút): 6 lần thử, 2 seed, 8.000 mẫu
python hpo_xgb_bank.py --data bank-full.csv --quick
```

Tùy chọn: `--n_trials 30`, `--seeds 42 43 44 45 46`, `--out results`, `--n_jobs -1`, `--test_size 0.2`.

Script lưu từng lượt chạy vào `results/runs/`; nếu bị ngắt, chạy lại cùng lệnh và các lượt đã xong sẽ được bỏ qua.

**Chạy trên Google Colab:**

```python
!pip -q install optuna
# tải hpo_xgb_bank.py lên Colab, rồi:
!python hpo_xgb_bank.py --out /content/results
```

Toàn bộ chạy thật mất khoảng 1 đến 2 giờ trên Colab miễn phí (2 vCPU).

## Thiết lập thực nghiệm

- **Dữ liệu:** Bank Marketing, 45.211 mẫu, 16 đặc trưng (15 đặc trưng gốc sau khi loại `duration`, cộng 1 đặc trưng `previously_contacted` tạo thêm). Cột `duration` bị loại để tránh rò rỉ nhãn (chỉ biết sau cuộc gọi).
- **Chia dữ liệu:** 80% huấn luyện (36.168 mẫu), 20% kiểm tra (9.043 mẫu), phân tầng theo nhãn.
- **Mô hình:** `XGBClassifier` (tree_method = hist) với `scale_pos_weight` bằng tỉ lệ lớp âm/dương của tập huấn luyện.
- **Không gian tìm kiếm (6 siêu tham số):**

| Siêu tham số | Miền |
|---|---|
| n_estimators | 100 đến 500, bước 50 |
| learning_rate | 0,01 đến 0,3 (thang log) |
| max_depth | 3 đến 10 |
| subsample | 0,5 đến 1,0 |
| colsample_bytree | 0,5 đến 1,0 |
| min_child_weight | 1 đến 10 |

- **Ngân sách:** 30 lần thử mỗi lượt; TPE có 10 lần thử khởi đầu ngẫu nhiên (`n_startup_trials = 10`).
- **Chọn ngưỡng phân loại:** cực đại hóa F1 trên dự đoán out-of-fold của tập huấn luyện (không dùng tập kiểm tra).

## Môi trường đã dùng để tạo kết quả

Google Colab (2 vCPU), Python 3.13, xgboost 3.4.1, optuna 5.1.0, scikit-learn 1.6.1, pandas 2.2.3, numpy 2.4.6. Thời gian chạy và độ trễ suy luận phụ thuộc phần cứng nên chỉ có giá trị so sánh tương đối.

## Hình minh họa

![Đường hội tụ](results/convergence.png)

![Độ ổn định qua các seed](results/boxplot_cv.png)

## Hạn chế

Chỉ 30 lần thử, 5 seed và một bộ dữ liệu; cấu hình mặc định dùng làm đối chứng khá yếu; một số cấu hình tốt chạm cận trên của `n_estimators` và `min_child_weight`, nên miền tìm kiếm có thể còn hẹp. Xem thêm mục 5.3 của báo cáo.

## Dữ liệu và tài liệu tham khảo

- S. Moro, P. Rita, P. Cortez. *Bank Marketing* [Dataset]. UCI Machine Learning Repository, 2014. https://doi.org/10.24432/C5K306
- S. Moro, P. Cortez, P. Rita. A Data-Driven Approach to Predict the Success of Bank Telemarketing. *Decision Support Systems*, 62, 22-31, 2014.
- T. Chen, C. Guestrin. XGBoost: A Scalable Tree Boosting System. *KDD*, 2016.
- J. Bergstra, R. Bardenet, Y. Bengio, B. Kégl. Algorithms for Hyper-Parameter Optimization. *NeurIPS*, 2011.
- J. Bergstra, Y. Bengio. Random Search for Hyper-Parameter Optimization. *JMLR*, 13, 281-305, 2012.
- T. Akiba et al. Optuna: A Next-generation Hyperparameter Optimization Framework. *KDD*, 2019.

Dữ liệu gốc không được đưa vào repo; hãy tải từ UCI và tuân theo điều khoản trên trang dữ liệu.

## Tác giả

Trần Khánh Hưng (MSSV 2474802010157).
