# PLAN: Adapter phương ngữ cho ViSoBERT, so TADA với L2 + KL

Tài liệu này giao cho Claude Code. Đọc hết trước khi viết dòng code nào.

Đi kèm: `test3_tada_vs_ours.ipynb`, gọi tắt là **notebook tham chiếu**. Nó đã chạy trọn trên model và data giả ở CPU, **chưa chạy trọn trên GPU**. Dùng để đối chiếu công thức. Nếu nó mâu thuẫn với plan thì theo plan và báo lại.

---

## 0. Luật làm việc

1. Làm đúng thứ tự Bước 1 → 8. Bước nào có **CỔNG** thì phải đạt mới đi tiếp.
2. **Không tự đổi** loss, data, model, số seed, thước đo, tiêu chí thắng thua. Thấy cần đổi thì dừng và hỏi.
3. Không thêm loss khớp từng cặp từ, không thêm loss giữ câu chuẩn. Đó là việc của lần sau.
4. Kết quả xấu **không phải là bug**. Không chỉnh rồi chạy lại cho tới khi bản của mình thắng.
5. Không nhìn điểm trên `test` để chọn bất cứ thứ gì.
6. Nếu repo có sẵn `tada_vi` (bản PhoBERT v1): chỉ đọc, **không sửa**. Code mới nằm trong thư mục riêng `dialect_kd/`.
7. Không in, không commit token Kaggle hay Hugging Face.
8. Con số nào chưa chạy ra thì ghi "chưa đo", không đoán.

---

## 1. Mục tiêu

**Câu hỏi:** khi dạy ViSoBERT đọc phương ngữ, thêm KL trên xác suất nhãn vào L2 có tốt hơn L2 + critic (TADA) không, và có dùng lại được cho task chưa thấy không?

**Cách làm:**
- **Teacher** (đóng băng) đọc câu chuẩn: "Sao mày làm thế?"
- **Student** (cùng ViSoBERT đóng băng + adapter dialect) đọc câu phương ngữ: "Răng mi làm rứa?"
- Chỉ train adapter dialect, để student ra giống teacher.

| Bản | Loss |
|---|---|
| `NONE` | Không train, đọc thẳng câu dialect |
| `DICT` | Không train, thay từ bằng từ điển rồi đọc |
| `TADA` | L2 trên [CLS] + critic |
| `L2` | L2 trên [CLS] |
| `OURS` | L2 trên [CLS] + KL trên xác suất **cảm xúc** |

**Task chưa thấy là sentiment.** Adapter dialect không được dùng bất kỳ tín hiệu sentiment nào, kể cả khi chọn epoch hay tham số.

### Tiêu chí kết luận (chốt trước, không sửa sau khi thấy kết quả)

Thước đo chính: **tỉ lệ đoán sentiment trên câu dialect giống với đoán trên câu chuẩn, ở nhóm CÂU KHÓ**.

- **Làm tiếp:** `OURS` hơn cả `TADA` lẫn `DICT`, đúng ở **cả 3 seed**, và khoảng tin cậy 95% của phần hơn không chứa 0.
- **Chưa đủ:** hơn `TADA` nhưng không hơn `DICT`.
- **Bỏ ý KL:** không hơn `TADA`, hoặc không hơn `L2`.
- Trường hợp nằm giữa: ghi là "chưa kết luận được", không diễn giải có lợi.

---

## 2. Data

### 2.1 Nguồn

| Data | Địa chỉ | Dùng làm gì |
|---|---|---|
| ViDia2Std | `https://huggingface.co/datasets/Biu3010/ViDia2Std/resolve/main/{train,dev,test}.csv` | Cặp câu, từ điển, chấm điểm |
| UIT-VSMEC | `https://huggingface.co/datasets/clapAI/UIT-VSMEC/resolve/main/{train,val,test}.csv` | Train bộ cảm xúc |
| ViSoBERT | `uitnlp/visobert` | Thân model |
| 5CD | `5CD-AI/Vietnamese-Sentiment-visobert` | Gán nhãn sentiment cho câu chuẩn |

Giấy phép ViDia2Std là CC BY-NC 4.0, chỉ dùng cho nghiên cứu. Không đẩy data lên repo công khai.

### 2.2 Cấu trúc và bẫy đã biết

**ViDia2Std**
- Cột `dialect, standard, region`. Riêng `test.csv` có thêm `sentiment` (`positive`, `negative`, `neutral`).
- **Bẫy:** vì `test.csv` lệch cột nên `datasets.load_dataset` dễ lỗi. Dùng `pandas.read_csv`.
- **Bẫy:** có dòng `standard` bị null. `dropna` theo đúng cột cần dùng.
- **Bẫy:** có câu lặp giữa các file. Phải lọc (mục 2.3).
- Nhãn `sentiment` do LLM gán, không phải người. Phải ghi điều này trong báo cáo.
- `train` và `dev` **không có** nhãn sentiment.

**UIT-VSMEC (bản clapAI)**
- Cột `text`, `label`. Tên file validation là `val.csv`, không phải `validation.csv`.
- **Bẫy đã làm hỏng 2 lần chạy trước:** đọc bằng pandas thì `label` là **chữ** ("Other", "Disgust"...), dù trang xem trước của Hugging Face hiện số. Không được `.astype(int)`.
- Thứ tự nhãn cố định:

```python
EMO = ["Other", "Disgust", "Enjoyment", "Anger", "Surprise", "Sadness", "Fear"]  # id 0..6
```

- Gặp nhãn lạ thì báo lỗi và dừng, không âm thầm bỏ dòng.

**Model 5CD**
- `id2label` là `{0: NEG, 1: POS, 2: NEU}`. Thứ tự này **khác** thứ tự của mình. Phải đổi qua tên nhãn, không dùng số.

```python
SEN = ["negative", "neutral", "positive"]  # id 0..2, dùng thống nhất toàn code
```

### 2.3 Tiền xử lý, làm đúng thứ tự

```python
norm = lambda s: " ".join(re.findall(r"\w+", str(s).lower()))
```

1. Đọc `train`, `dev`: `dropna(subset=["dialect","standard"])`. Đọc `test`: thêm `sentiment` vào `subset`.
2. Bỏ khỏi `test` những câu có `norm(dialect)` trùng với `train`.
3. Bỏ khỏi `train` những câu trùng `test` (sau bước 2 thì thường không còn, nhưng vẫn giữ để chặn).
4. Bỏ khỏi `dev` những câu trùng `train` hoặc `test`.
5. `reset_index(drop=True)` cho cả ba. Quên bước này là lệch chỉ số giữa DataFrame và tensor.

### 2.4 Số phải khớp

Đây là số đã chạy ra thật trên Kaggle. Đưa thành `assert` hoặc bảng kiểm. Lệch thì **dừng, tìm nguyên nhân**, không sửa số cho khớp.

| Thứ cần kiểm | Giá trị |
|---|---|
| Cặp train sau lọc | 10.859 |
| Cặp dev sau lọc | 1.157 |
| Câu test sau lọc | 1.581 (bỏ 22 câu) |
| Nhãn test | negative 895, neutral 345, positive 341 |
| Vùng test | central 1.056, southern 325, northern 200 |
| VSMEC | train 5.548, val 686, test 693 |
| Số từ trong từ điển | 341 |
| Vài mục từ điển | mô→đâu, ni→này, rứa→vậy, răng→sao, chi→gì, mi→mày |
| Từ bị đổi ghép được 1-1 | 68,9% |
| Số từ nhiều nghĩa | 117 |
| Nhóm câu dễ / nhiều nghĩa / không 1-1 / ngoài từ điển | 405 / 904 / 546 / 322 |

### 2.5 Từ điển và nhóm câu

Chép nguyên logic từ notebook tham chiếu, chỉ học từ `train`:
- Tách từ: `re.findall(r"\w+|[^\w\s]", s.lower())`.
- Căn từ bằng `difflib.SequenceMatcher(None, a, b, autojunk=False)`. Chỉ nhận đoạn `equal`, hoặc `replace` có số từ hai bên bằng nhau.
- Đưa vào từ điển khi: nghĩa hay gặp nhất khác chính nó, gặp từ 3 lần trở lên, và từ gồm toàn chữ cái.
- **Từ nhiều nghĩa:** giữ nguyên ≥ 5 lần, bị đổi ≥ 5 lần, và phía ít hơn chiếm ≥ 10%.
- **CÂU KHÓ:** câu có thay đổi, và có ít nhất một trong ba: từ nhiều nghĩa, chỗ không đổi 1-1, từ ngoài từ điển.
- **Câu dễ:** câu có thay đổi và không dính cả ba điều trên.

Các nhóm nhỏ trong CÂU KHÓ có thể chồng nhau. Ghi chú điều này dưới bảng.

---

## 3. Model

### 3.1 Thân

- `AutoModel.from_pretrained("uitnlp/visobert", add_pooling_layer=False)`, `.eval()`, `requires_grad_(False)`. Giữ `eval()` suốt quá trình train.
- Tokenizer: `AutoTokenizer.from_pretrained("uitnlp/visobert", use_fast=False)`. Dùng chung cho mọi thứ, kể cả 5CD.
- **Bẫy:** transformers 5 không đọc được tokenizer của ViSoBERT. Phải ghim `transformers==4.57.1`.
- **Bẫy:** `use_fast=False` có thể trả về `False` thay vì báo lỗi khi repo thiếu file sentencepiece. Kiểm tra tokenizer thật sự là object và thử tách "Răng mi làm rứa?" ra `['▁Răng', '▁mi', '▁làm', '▁rứa', '?']`.
- `max_length = 64`.

### 3.2 Adapter

Một adapter kiểu Houlsby sau **mỗi** lớp encoder, thu nhỏ 16 lần (768 → 48 → 768), GELU, có cộng tắt.

- `up` khởi tạo bằng 0, `down.weight` chuẩn 0,01. Nhờ vậy lúc chưa train adapter **không đổi gì**.
- Tổng tham số phải đúng **894.528**.
- Gắn bằng `register_forward_hook` trên từng lớp. Output của lớp có thể là tuple hoặc tensor, xử lý cả hai.
- Thứ tự trong mỗi lớp: **adapter dialect trước, adapter task sau**. Giống nhau cho mọi bản.
- Danh sách adapter đang gắn phải được xóa sau mỗi lần forward, kể cả khi có lỗi (`try/finally`). Đây là chỗ dễ có bug âm thầm nhất: adapter của lần trước dính sang teacher.

### 3.3 Bộ task

Mỗi task: adapter riêng + head `Dropout(0.1) → Linear → Tanh → Dropout(0.1) → Linear(k)`, đọc vector [CLS] lớp cuối.

- **Cảm xúc:** 7 lớp, train bằng VSMEC `train`, chọn epoch bằng macro-F1 trên `val`.
- **Sentiment:** 3 lớp, train bằng cột `standard` của ViDia2Std `train`, nhãn do 5CD gán. Chọn epoch bằng macro-F1 trên cột `standard` của `dev`, nhãn cũng do 5CD gán.
- AdamW, lr 5e-4, weight decay 0,01, batch 32, 10 epoch, clip gradient 1,0, seed 0.
- Xong thì `eval()` và khóa toàn bộ.

### 3.4 Teacher

Tính **một lần** rồi lưu trong bộ nhớ, cho cả train, dev, test:
- [CLS] của câu chuẩn, không gắn adapter nào.
- Logits cảm xúc và logits sentiment của câu chuẩn, chỉ gắn adapter task.

---

## 4. Ba cách train adapter dialect

Chung: Adam, batch 32, warmup 6% rồi giảm tuyến tính, clip gradient 1,0. Cùng tập cặp câu, cùng adapter, cùng số epoch.

```python
# h      = thân + adapter dialect, đọc câu dialect
# t_cls  = [CLS] teacher đã lưu
l2 = (h[:, 0] - t_cls).norm(dim=-1).mean()          # khoảng cách L2, KHÔNG bình phương
```

**`L2`:** `loss = l2`

**`OURS`:** cần thêm một lần forward có gắn cả adapter dialect và adapter cảm xúc.

```python
logp = emo.head(h_emo[:, 0]).log_softmax(-1)        # student
kl   = F.kl_div(logp, t_emo_prob, reduction="batchmean")   # KL(teacher || student)
loss = l2 + w * LAM0 * kl
```

`LAM0 = L2 ban đầu / KL ban đầu`, đo một lần trên `dev` lúc chưa gắn adapter, để hai phần cùng cỡ.

**`TADA`:** critic là 1 lớp transformer gộp cả câu + MLP 2 lớp chấm điểm, đọc hidden state lớp cuối.

```python
# bước critic: h và h_std đều detach
c_loss = critic(h.detach(), m).mean() - critic(h_std, m_std).mean()   # cho câu chuẩn điểm cao
# bước adapter: khóa tham số critic
loss = l2 - w * critic(h, m).mean()                                  # đánh lừa critic
```

- **Kiểm tra dấu:** critic đẩy điểm câu chuẩn lên, điểm dialect xuống. Adapter đẩy điểm dialect lên. Ngược dấu là critic thành vô nghĩa mà code vẫn chạy.
- Critic optimizer: Adam, cùng lr, `betas=(0.5, 0.9)`. Mỗi batch cập nhật critic 1 lần rồi adapter 1 lần.
- Dùng spectral norm cho các lớp Linear của critic. Paper TADA không ghi ràng buộc nào, đây là lựa chọn của mình.
- Trong báo cáo phải gọi là **"TADA (viết lại)"**, vì chưa đối chiếu được với code gốc.

### 4.1 Chọn epoch và tham số

Một điểm dev **dùng chung cho cả ba bản**:

```
điểm dev = (tỉ lệ đoán cảm xúc giống câu chuẩn + tỉ lệ tìm đúng câu chuẩn cùng nghĩa) / 2
```

Tính trên cặp câu `dev`. Không có sentiment trong này.

Mỗi bản được thử đúng **4 cấu hình**, seed 0, 3 epoch:

| Bản | Lưới |
|---|---|
| `TADA` | lr ∈ {5e-4, 2e-3} × w ∈ {0,1; 1} |
| `L2` | lr ∈ {2e-4, 5e-4, 1e-3, 2e-3} |
| `OURS` | lr ∈ {5e-4, 2e-3} × w ∈ {0,3; 1} |

Sau đó train chính: cấu hình tốt nhất, **10 epoch, seed 0, 1, 2**. Giữ checkpoint có điểm dev cao nhất. Ghi lại cả L2 trên dev theo từng epoch, vì paper TADA chọn checkpoint theo L2.

---

## 5. Đo

Trên `test`, cho `NONE`, `DICT` (1 lần) và `TADA`, `L2`, `OURS` (3 seed), theo từng nhóm: tất cả, câu dễ, CÂU KHÓ, nhiều nghĩa, không 1-1, ngoài từ điển.

| Thước đo | Ghi chú |
|---|---|
| **Sentiment giống câu chuẩn (%)** | Chính |
| Macro-F1 sentiment theo nhãn file | Phụ, nhãn do LLM gán |
| Tìm đúng câu chuẩn cùng nghĩa, top-1 (%) | Cosine trên [CLS]. Hai câu chuẩn có `norm` giống nhau thì tính là đúng |
| Cảm xúc giống câu chuẩn (%) | Chỉ xem thêm, `OURS` đã học theo cái này |
| Đọc câu chuẩn khi gắn adapter dialect | F1 và tỉ lệ giữ nguyên dự đoán, để xem có làm hỏng câu chuẩn không |
| Phân bố nhãn đoán | Để phát hiện model đoán bừa một nhãn |

Báo cáo trung bình ± độ lệch chuẩn 3 seed, **và in riêng từng seed**. Khoảng tin cậy: bootstrap theo câu 4.000 lần, trên giá trị đã trung bình qua 3 seed, cho `OURS − DICT`, `OURS − TADA`, `OURS − L2`, ở "tất cả" và "CÂU KHÓ".

Mức trần là câu chuẩn do người viết. `DICT` phải **đo lại** trong bài này, không lấy số cũ, vì lần trước dùng model sentiment khác.

---

## 6. Tổ chức code

Kaggle chạy **một file duy nhất**, để không có chuyện sai đường dẫn hay thiếu module.

```
dialect_kd/
  run.py                 # toàn bộ code, có hàm main() và cờ dòng lệnh
  tests/test_run.py      # pytest, import từ run.py, dùng model tí hon
  kaggle/kernel-metadata.json
  REPORT.md              # sinh ra ở bước cuối
  outputs/               # gitignore
```

Cờ của `run.py`:
- `--audit`: chỉ tải data và kiểm bảng 2.4, không cần GPU.
- `--smoke`: chạy trọn pipeline trên **data thật, ViSoBERT thật**, cắt nhỏ, chạy được trên CPU.
- không cờ: chạy đầy đủ, bắt buộc có GPU.

Trên Kaggle không truyền được cờ, nên mặc định phải là chạy đầy đủ.

---

## 7. Chống bug

### 7.1 Đường dẫn

- Chỉ dùng `pathlib`. Không viết cứng đường dẫn tuyệt đối, trừ đúng một chỗ dưới đây.

```python
OUT = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path(__file__).resolve().parent / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
```

- Data tải thẳng từ URL, thử lại 3 lần, có thời gian chờ. Tải xong ghi bản sao và mã sha256 vào `OUT`.
- Mọi lần đọc, ghi file chữ đều có `encoding="utf-8"`. Đầu file gọi `sys.stdout.reconfigure(encoding="utf-8")`, vì Windows mặc định không phải UTF-8 và sẽ chết ở chữ tiếng Việt.

### 7.2 Thư viện

- Cài `transformers==4.57.1` và `sentencepiece` bằng `subprocess` **trước** khi `import transformers`. Cài xong kiểm tra `transformers.__version__`.
- **Không** cài lại hay nâng cấp `torch` trên Kaggle. Bản có sẵn (2.11.0+cu130) đã chạy được với T4.
- Cảnh báo xung đột của `gradio`, `diffusers` khi cài là vô hại, bỏ qua.
- Dòng log "Could not find cuda drivers" là của TensorFlow, không phải PyTorch. Chỉ tin `torch.cuda`.

### 7.3 GPU

- Đầu chương trình: `torch.cuda.is_available()`, in tên GPU, và **chạy thử một phép nhân ma trận thật trên GPU**. Có GPU nhưng PyTorch không hỗ trợ thì chỉ phép tính thật mới lộ ra.
- Bản đầy đủ mà không có GPU thì dừng ngay, không lặng lẽ chạy CPU.
- Chỉ dùng `cuda:0`. Không dùng `DataParallel`, dù máy có 2 T4.
- T4 không hỗ trợ bf16 tốt: dùng autocast **fp16** cho thân, tính loss ở **float32**, có `GradScaler`. Trình tự: `scale → backward → unscale_ → clip → step → update`.
- Tham số adapter để float32. Không gọi `.half()`.
- Trên CPU: tắt autocast và `GradScaler(enabled=False)`.
- Hết bộ nhớ thì giảm batch của phần **suy luận** (đang là 256). Không đổi batch train 32.

### 7.4 Chống mất kết quả

- Ghi `results.jsonl` ngay sau **mỗi** lần train xong (bản, seed, cấu hình, điểm dev, dự đoán trên test). Lỗi ở phần in bảng thì vẫn còn số.
- Lưu adapter từng bản, từng seed.
- Khi khởi động lại trong cùng `OUT`, bỏ qua cặp (bản, seed) đã xong. Chỉ bỏ qua khi cấu hình và mã sha256 của data khớp.
- `print(..., flush=True)`, kèm thời gian đã chạy.
- Loss ra NaN hoặc vô cực: dừng, in bản nào, bước nào.
- Đo 40 bước mỗi bản rồi ước lượng tổng thời gian. **Quá 180 phút thì dừng và báo người dùng.**

### 7.5 Tái lập

- Đặt seed cho `random`, `numpy`, `torch` ở đầu mỗi lần train. Xáo trộn data bằng `np.random.default_rng(seed)`.
- Ghi vào `OUT/env.json`: phiên bản thư viện, tên GPU, sha256 data, mã commit của các repo Hugging Face, toàn bộ cấu hình.

---

## 8. Các bước

### Bước 1. Khảo sát
Đọc plan, đọc notebook tham chiếu, xem repo có gì. Liệt kê chỗ nào trong plan chưa rõ hoặc thấy sai. Có thì hỏi trước khi code.

### Bước 2. Kiểm data
Viết phần data và `--audit`. Chạy trên máy.
In 5 dòng đầu, kiểu dữ liệu, số null, tập nhãn của **từng file**.
**CỔNG 1:** khớp toàn bộ bảng 2.4.

### Bước 3. Viết code và test
Viết `run.py` và `tests/`. Tối thiểu có các test sau, dùng model XLM-R tí hon khởi tạo ngẫu nhiên:

1. Adapter mới tạo: output giống hệt khi không gắn.
2. Tham số adapter với cấu hình thật là 894.528.
3. Sau một lần forward có adapter, forward teacher vẫn ra y như cũ (hook không dính).
4. Forward lỗi giữa chừng thì danh sách adapter vẫn được xóa.
5. Train vài bước: chỉ adapter dialect đổi. Thân, bộ task, teacher **không đổi một bit nào**.
6. Dấu của critic: sau vài bước chỉ train critic, điểm câu chuẩn cao hơn điểm dialect.
7. KL bằng 0 khi hai bên giống nhau, và chiều là KL(teacher ‖ student).
8. Kết quả suy luận trả về đúng thứ tự câu ban đầu, dù bên trong gom batch theo độ dài.
9. Padding không làm đổi [CLS] (sai số nhỏ).
10. Nhãn: VSMEC dạng chữ đổi đúng, nhãn lạ thì báo lỗi, 5CD đổi theo tên.
11. Hàm tìm câu: câu giống hệt thì ra 100%, câu chuẩn bị lặp vẫn tính đúng.
12. Macro-F1 khớp `sklearn`.
13. Điểm dev không đụng tới sentiment: thay bộ sentiment bằng rác thì điểm dev không đổi.
14. Khởi động lại thì bỏ qua đúng phần đã xong.

**CỔNG 2:** `pytest` xanh hết.

### Bước 4. Chạy smoke trên data thật
`python run.py --smoke` trên CPU: 256 cặp train, 64 dev, 64 test, 200 câu VSMEC, 1 epoch, 1 seed, 1 cấu hình mỗi bản, batch 8. Chạy từ đầu tới tận bảng kết quả. Ở chế độ này bỏ các `assert` về số lượng, còn `--audit` thì vẫn giữ.

Điểm số ở bước này **không có ý nghĩa**, chỉ để bắt lỗi. Hai lần chạy trước chết vì chỉ test bằng data giả, nên bước này bắt buộc.
**CỔNG 3:** chạy hết không lỗi, mọi file trong `OUT` đầy đủ và đọc lại được.

### Bước 5. Review lần 1: đúng plan chưa
Đọc lại toàn bộ `run.py` từ dòng đầu tới dòng cuối, đối chiếu từng mục 2 → 5. Lập bảng: mục trong plan, dòng code, đúng hay sai. Trọng tâm:
- Công thức và dấu của ba loss. L2 không bình phương.
- Thứ tự adapter: dialect trước, task sau.
- Teacher đọc câu **chuẩn**, student đọc câu **dialect**. Không lẫn cột.
- Sentiment không lọt vào train hay chọn tham số của adapter dialect.
- Từ điển và nhóm câu chỉ học từ `train`.
- Ba bản có cùng data, cùng số epoch, cùng 4 lần thử.

Sửa xong chạy lại test và smoke.

### Bước 6. Review lần 2: săn bug
Dùng một subagent mới, không xem quá trình viết code, chỉ đưa cho nó plan và code. Giao nhiệm vụ **tìm cách làm code chết hoặc ra số sai**. Danh sách phải dò:
- Đường dẫn, encoding, quyền ghi, file chưa tồn tại.
- Tensor nằm khác thiết bị, khác kiểu, chỉ số lệch sau khi lọc DataFrame.
- fp16: loss tràn, quên `unscale_` trước khi clip, `GradScaler` dùng chung cho critic.
- `train()`/`eval()`, `no_grad`, quên `zero_grad`, dropout còn bật khi suy luận.
- Hook gắn hai lần, adapter dính sang lần sau.
- `deepcopy(state_dict)` khi giữ checkpoint. Quên copy thì checkpoint tốt nhất sẽ bị ghi đè.
- Batch cuối bị lẻ, nhóm câu rỗng, chia cho 0.
- Rò bộ nhớ GPU qua 21 lần train (12 lần thử + 9 lần chính).
- Kết quả "đẹp bất thường": giống nhau y hệt giữa các bản hoặc giữa các seed là dấu hiệu bug.

Mỗi lỗi ghi: ở đâu, gây ra gì, sửa thế nào. Sửa xong chạy lại test và smoke.
**CỔNG 4:** hai lần review không còn lỗi mức nghiêm trọng, test xanh, smoke chạy hết.

### Bước 7. Chạy trên Kaggle
**Dừng lại hỏi người dùng trước khi đẩy lên**, vì sẽ tốn quota GPU.

`kernel-metadata.json`: `kernel_type: script`, `language: python`, `code_file` trỏ đúng `run.py`, `is_private: true`, `enable_gpu: true`, `enable_internet: true`, `id` là `<username>/<slug>`. Lấy username từ cấu hình Kaggle CLI. Tạo mẫu bằng `kaggle kernels init` để chắc tên trường khớp với bản CLI đang cài.

```
kaggle kernels push -p <thư mục> --accelerator NvidiaTeslaT4
kaggle kernels status <username>/<slug>
kaggle kernels output <username>/<slug> -p <thư mục kết quả>
```

Chạy `kaggle kernels push --help` trước để xem bản CLI có `--accelerator` không.

- Lần trước phải xếp hàng khoảng 4 tiếng mới có GPU. Đang chờ thì **cứ chờ**, không đẩy thêm bản thứ hai.
- Lỗi code: sửa, chạy lại smoke trên máy, rồi mới đẩy lại. Tối đa **3 lần**, quá thì dừng và hỏi.
- Lần đẩy mới sẽ mất `OUT` cũ, nên tải output về trước khi đẩy lại.

### Bước 8. Báo cáo
Viết `REPORT.md`, tối đa 2 trang:
1. Kết luận theo đúng tiêu chí mục 1, viết ở dòng đầu.
2. Bảng thước đo chính, có từng seed.
3. Bảng phụ và khoảng tin cậy.
4. 15 câu CÂU KHÓ: `OURS` đúng mà `DICT` sai, và ngược lại. Lấy ngẫu nhiên theo seed cố định, không chọn câu đẹp.
5. Hạn chế, bắt buộc có đủ:
   - Nhãn sentiment train do 5CD gán, nhãn test do LLM gán.
   - Cảm xúc và sentiment là hai task gần nhau, nên `OURS` có lợi thế hơn `TADA`. Thắng ở đây chưa đủ, phải thử thêm một task khác hẳn.
   - TADA là bản viết lại, có thêm spectral norm.
   - Mới một model, một bộ data.

---

## 9. Kết quả đã có (để đối chiếu, không trộn vào bảng mới)

Đo bằng model 5CD có sẵn, chưa train gì, trên 1.581 câu test:

| Đầu vào | Accuracy | Macro-F1 | Giống câu chuẩn |
|---|---|---|---|
| Câu dialect | 50,54 | 47,73 | 71,2% |
| Từ điển | 62,37 | 58,48 | 84,8% |
| Câu chuẩn | 61,54 | 57,82 | 100% |

Từ điển đã rất mạnh: F1 ngang câu chuẩn. Chỗ còn lại để adapter hơn là nhóm câu khó, nơi từ điển còn lệch với câu chuẩn 16-23%.

---

## 10. Xong khi

- [ ] Qua đủ 4 cổng.
- [ ] Có bảng của review lần 1 và danh sách lỗi của review lần 2.
- [ ] Chạy đầy đủ xong trên GPU, đủ 9 lần train chính.
- [ ] Có `results.jsonl`, 9 adapter, `env.json`, log đầy đủ.
- [ ] `REPORT.md` kết luận theo tiêu chí đã chốt, có phần hạn chế.
