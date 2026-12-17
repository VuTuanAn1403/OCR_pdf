# OCR PDF v8.0 · Báo cáo tài chính tiếng Việt

Chuyển một PDF hoặc cả thư mục báo cáo thành **Markdown để đọc**, **JSON để truy vết từng khối chữ và ô bảng** và **Excel để so sánh số lần xuất hiện của từ khóa**. Bạn có thể đối chiếu kết quả với vị trí trên trang gốc và đếm lại từ khóa mà không cần chạy lại OCR.

[Cài đặt](#cài-đặt) · [Chạy OCR](#chạy-ocr) · [Đọc kết quả](#đọc-kết-quả) · [Đếm lại từ khóa](#đếm-từ-khóa-v1-và-tầng-2) · [Kaggle](#kaggle) · [Kiểm chứng](#kiểm-chứng)

Pipeline **8.0.0** dùng profile `unified_gpu_full_ocr` trong [`config/profiles.yaml`](config/profiles.yaml). OCR toàn trang cần GPU NVIDIA hỗ trợ CUDA. Phân tích lại từ khóa trên kết quả đã xác minh chỉ cần CPU.

## Hiệu năng P1 vòng 2

Ngày 17/12/2026, hệ thống xử lý **10 PDF, 1.172 trang** trên RTX 2050 4 GiB với FP32 và 4 ảnh mỗi nhóm. Mỗi lượt bắt đầu với cache trống và thư mục đầu ra mới. Hai cặp chạy đảo thứ tự để kiểm tra ảnh hưởng của điều kiện máy.

| Thời gian CLI | Đối chứng | P1 vòng 2 | Mức giảm |
| --- | ---: | ---: | ---: |
| Cặp 1, đối chứng chạy trước | 17.692,57 giây | 16.560,04 giây | 6,40% |
| Cặp 2, P1 vòng 2 chạy trước | 18.363,74 giây | 17.798,60 giây | 3,08% |
| **Trung bình cả bộ** | **18.028,16 giây** | **17.179,32 giây** | **4,71%** |
| Trung bình mỗi trang | 15,38 giây | **14,66 giây** | 4,71% |

Trung bình một lượt mất **4 giờ 46 phút 19 giây**, tiết kiệm khoảng **14 phút 9 giây** so với đối chứng chạy cùng đợt. Nếu so riêng với mốc ngày 16/12 (17.598,36 giây), mức giảm là 2,38%. Kết quả còn phụ thuộc vào tài liệu và phần cứng. Hai PDF ASM và HDC chậm hơn lần lượt 0,33% và 0,52%.

**Cả hai cặp đều khớp 1.172/1.172 trang** về chữ, dấu, độ tin cậy của kết quả được chọn, thứ tự đọc, 50.821 số liệu, 1.351 bảng, 49.173 ô, liên kết bảng, Markdown, cảnh báo và số đếm từ khóa. VietOCR ghi riêng chỉ mục, mức lề và lý do cho 9.639 lượt thử được lược bỏ trong `omitted_candidate`.

> [!IMPORTANT]
> Phép so sánh trên kiểm tra hồi quy so với phiên bản đối chứng. Toàn bộ nhãn tham chiếu là bản nháp AI. Cả 10 PDF vẫn cần duyệt, với 25.574 cảnh báo mỗi lượt. Độ chính xác so với nhãn do con người xác nhận vẫn ở trạng thái `NOT_EVALUATED`. Hãy đối chiếu các số liệu quan trọng với PDF gốc.

Xem [báo cáo nghiệm thu và mã băm từng pha](benchmark/evidence/p1r2_20261217.md). Mã nhận dạng bản trích xuất sau tích hợp là `0ada8700d6ff5f1a`.

### Bật và tắt tối ưu

Bốn tùy chọn dưới đây đều bật trong [profile mặc định](config/profiles.yaml). Đặt từng khóa thành `false` để tắt. Cấu hình cũ thiếu khóa nào sẽ giữ hành vi trước đây của phần đó.

| Khóa trong `unified_gpu_full_ocr` | Tác dụng |
| --- | --- |
| `vietocr_inference.context_group_skip` | Bỏ cả nhóm thử lề khi mọi phiếu trong nhóm đều không thể thay đổi kết quả. Giữ nguyên thành phần các nhóm GPU còn chạy. |
| `vietocr_inference.context_window_2` | Kiểm tra kết thúc chuỗi sau mỗi hai bước khi thử lề. Cần bật `context_gpu_prefix`. |
| `document_layout.index_table_occurrences` | Tra vị trí token trong từng hàng khi đối chiếu chữ OCR với ô bảng. |
| `document_layout.cache_layout_geometry` | Dùng lại kết quả tính hình học trong cùng lượt xử lý bố cục. |

Thứ tự đọc vẫn dùng `region_tree_graph_v1`. Khi đổi cấu hình, hãy chọn thư mục đầu ra mới.

## Luồng xử lý

```text
PDF gốc, cấu hình, từ điển và model đã nhận dạng
  → Pha A GPU: PP-OCRv6_medium_det ONNX + VietOCR vgg_transformer
               + PP-DocLayout_plus-L ONNX + tái dựng bảng hình học
  → xác minh cây tiến trình A đã thoát
  → Pha B GPU: Docling trên bridge ảnh + chữ OCR, giữ Heron cho layout pha B
               + TableFormer / CodeFormula theo cấu hình
  → xác minh cây tiến trình B đã thoát
  → CPU: ghép tài liệu, xuất Markdown/JSON, xác minh OCR receipt
  → một bước hoàn tất keyword: Literal / Tier 2 / Pending, Excel riêng
  → SQLite prepare → ghi ma trận → đọc kiểm → acknowledge
  → PDF tiếp theo
```

Để truy vết một giá trị, dùng ID của khối chữ, văn bản thô `text_raw` và khung tọa độ `bbox` để đối chiếu với PDF gốc.

## Công nghệ hiện hành

| Thành phần | Triển khai |
| --- | --- |
| Phát hiện chữ | PP-OCRv6_medium_det ONNX, CUDA |
| Nhận dạng chữ | VietOCR `vgg_transformer`, retry dấu/token ngắn theo profile |
| Layout pha A | PP-DocLayout_plus-L ONNX |
| Cấu trúc pha B | Docling trên `raster-plus-gpu-text-v1`, Heron/TableFormer/CodeFormula |
| Bảng tài chính không viền | Mép phải số, leaf headers, colspan, nhãn nhiều dòng; kiểm nguồn và numeric guard |
| Đầu ra | Markdown, JSON theo trang, plain text, Excel và ledger SQLite |
| Từ khóa | Từ điển v1 gồm 86 cụm; literal, alias đã duyệt và hàng chờ riêng |

Model/revision/hash được ghim tại [`models/v62/runtime-models.json`](models/v62/runtime-models.json). Bảng hình học có engine `deterministic_geometry`, confidence chưa hiệu chuẩn là `null` và vẫn cần review. Cấu trúc không đủ bằng chứng giữ fallback/review theo hợp đồng; không suy tọa độ token từ độ dài chữ hoặc tự sửa số tài chính.

VietOCR Transformer đọc lại các dòng yếu với nhiều mức lề trắng để giảm lỗi tự thêm chữ ở crop sát nét. Dòng đã đọc tốt giữ nguyên; ứng viên phải đồng thuận, không thêm số mới và vẫn cần review. Bản đọc ban đầu được giữ trong provenance. Xem [bằng chứng chẩn đoán trên PDF VIB](benchmark/evidence/vib_context_retry_20261121.json); đây chưa phải nghiệm thu accuracy tổng thể.

## Cài đặt

Dùng **Python 3.11** cho cả ba môi trường và trình điều khiển NVIDIA tương thích với các thư viện CUDA trong [các tệp khóa phiên bản](requirements/v62). Nên dùng Git để lấy mã nguồn vì ký tự xuống dòng ảnh hưởng đến mã băm. Git áp dụng quy tắc trong [`.gitattributes`](.gitattributes).

| Môi trường | Vai trò |
| --- | --- |
| `.venv` | Supervisor, CLI, keyword, Excel/SQLite trên CPU |
| `.venv-v62/text` | OCR và layout pha A |
| `.venv-v62/docling` | Docling pha B |

### Windows PowerShell

```powershell
git clone https://github.com/VuTuanAn1403/OCR_pdf.git
Set-Location OCR_pdf
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[app]" uv
$env:Path = "$PWD\.venv\Scripts;$env:Path"
.\.venv\Scripts\python.exe scripts/setup_v62.py --python 3.11 --env-root .venv-v62
```

Lệnh cập nhật `Path` giúp `setup_v62.py` tìm thấy `uv` trong phiên PowerShell hiện tại. Giữ riêng hai môi trường GPU để mỗi worker dùng đúng phiên bản thư viện.

### Linux

```bash
git clone https://github.com/VuTuanAn1403/OCR_pdf.git
cd OCR_pdf
python3.11 -m venv .venv
.venv/bin/python -m pip install -e ".[app]" uv
export PATH="$PWD/.venv/bin:$PATH"
.venv/bin/python scripts/setup_v62.py --python 3.11 --env-root .venv-v62
```

Các lệnh bên dưới dùng PowerShell. Trên Linux, thay `.\.venv\Scripts\python.exe` bằng `.venv/bin/python`. Mã nguồn cũng có [Dockerfile](docker/Dockerfile). Kết quả đo P1 vòng 2 áp dụng cho môi trường Windows đã kiểm thử.

### Chuẩn bị model

```powershell
.\.venv\Scripts\python.exe scripts/setup_vietocr_model.py
```

Script trên chỉ tải VietOCR, gồm cả `vgg_transformer`. Bạn cũng cần các mô hình ONNX và bản chụp Docling đúng phiên bản, đường dẫn và SHA-256 trong [danh mục mô hình](models/v62/runtime-models.json). Phần chuẩn bị mô hình của [notebook Kaggle](kaggle/ocr_pdf_kaggle.ipynb) có mã tải và kiểm tra các tệp này.

Chạy kiểm tra môi trường CUDA trước khi xử lý PDF.

```powershell
.\.venv\Scripts\python.exe scripts/preflight_v62.py --device cuda --env-root .venv-v62 --output scratch/preflight_v8_001.json
```

## Chạy OCR

Đặt PDF vào thư mục `inputs/` và chạy từ thư mục gốc của dự án. Thay `bao_cao.pdf` bằng tên tệp thực tế.

```powershell
# Một PDF
.\.venv\Scripts\python.exe run_ocr.py inputs/bao_cao.pdf --output output/one_v8_001

# Một batch
.\.venv\Scripts\python.exe run_batch.py --input inputs --output output/batch_v8_001

# Tiếp tục cùng input/config/code/model/runtime
.\.venv\Scripts\python.exe run_batch.py --input inputs --output output/batch_v8_001 --resume

# Thử lại tài liệu lỗi trong cùng batch
.\.venv\Scripts\python.exe run_batch.py --input inputs --output output/batch_v8_001 --resume --retry-failed
```

Chỉ dùng `--resume` khi đầu vào, cấu hình, mã nguồn, mô hình và môi trường chạy vẫn khớp với lần trước. Thay đổi tệp Python trong `src/` cũng có thể đổi mã nhận dạng OCR. Khi nâng cấp từ bản cũ, giữ kết quả cũ để đối chiếu và chọn một thư mục `--output` mới.

## Đọc kết quả

| Bạn muốn làm gì? | Tệp cần mở |
| --- | --- |
| Xem tài liệu nào hoàn tất hoặc cần kiểm tra | `batch_report.json` trong thư mục batch |
| Đọc nội dung một báo cáo | `result.md` hoặc `result.txt` trong thư mục của PDF |
| Kiểm tra chữ, số liệu và ô bảng trên trang đầu | `pages/page-0001.json` cùng PDF gốc |
| Xem cảnh báo và kết quả kiểm tra | `quality.json` và `validation.json` |
| So sánh từ khóa giữa các báo cáo | `MA_TRAN_DEM_TU_KHOA_<N>_FILES.xlsx` |

Ở chế độ mặc định `compact`, trường `page_refs` của `result.json` trỏ tới tệp JSON của từng trang. Dùng `--output-mode legacy` nếu phần mềm đọc kết quả cần toàn bộ trang trong trường `pages` của `result.json`.

Để tạo gói duyệt tối đa 20 mục kèm ảnh cắt và bằng chứng OCR, giữ PDF gốc tại đường dẫn cũ và chọn thư mục mới bên ngoài batch nguồn.

```powershell
.\.venv\Scripts\python.exe run_batch.py --review-from output/batch_v8_001 --review-limit 20 --output output/review_v8_001
```

## Đếm từ khóa v1 và tầng 2

| Luồng | Quy tắc |
| --- | --- |
| Literal v1 | Unicode NFC + `casefold`; không phân biệt hoa/thường; đếm chuỗi con không chồng lấn trong từng keyword |
| Tier 2 | Cộng các alias được rule hoặc quyết định occurrence chấp nhận; giữ riêng literal |
| Pending | Biến thể chưa đủ điều kiện; giữ ngữ cảnh/vị trí đã xác định và trạng thái chờ |

`CHUYỂN ĐỔI SỐ`, `Chuyển đổi số` và `chuyển đổi số` khớp cùng keyword. Literal vẫn phân biệt dấu và khoảng trắng; không tự gộp khoảng trắng hoặc xuống dòng, không fuzzy, mỗi keyword độc lập và có thể khớp trong cụm dài hơn.

Rules dùng chung nằm tại [`config/alias_rules.json`](config/alias_rules.json). Đợt duyệt 20/11 thêm 10 biến thể từ 22 occurrence đã được người dùng chấp nhận; [nguồn duyệt](config/alias_rules_review_20261120.md) giữ phạm vi và hash. Hai trường hợp `tài chính` nối đoạn với `Số` giữ quyết định loại theo occurrence, không trở thành rule multiline.

Thay từ điển/rules hoặc bổ sung quyết định duyệt dùng analysis CPU trên extraction đã xác minh, xuất sang thư mục mới:

```powershell
.\.venv\Scripts\python.exe run_batch.py --analysis-from output/batch_v8_001 --output output/analysis_v8_001 --alias-rules config/alias_rules.json

# Bundle chuẩn alias-decisions-bundle-v2, ràng buộc hash và offset của nguồn
.\.venv\Scripts\python.exe run_batch.py --analysis-from output/batch_v8_001 --output output/analysis_v8_reviewed_001 --alias-rules config/alias_rules.json --alias-decisions review/alias-decisions.json
```

Sửa nhãn trực tiếp trong `new_suspicions_queue.json` chưa tự cập nhật số đếm hoặc Excel. Quyết định cần được nhập bằng bundle hợp lệ và phân tích lại; giữ nguyên snapshot nguồn. Tổng sau duyệt còn trống ở keyword chưa xử lý hết pending; tài liệu lỗi/chưa đánh giá không bị thay bằng số 0.

## Cấu trúc mã nguồn và bảo trì bảng

| Module | Trách nhiệm |
| --- | --- |
| `ocr_pipeline`, `ocr_workers`, `ocr_runtime` | Điều phối, pha GPU, identity/process/cache |
| `ocr_contracts`, `ocr_artifacts` | Schema, hình học chung, hash/receipt và ghi nguyên tử |
| `ocr_pdf_io`, `ocr_recognition`, `ocr_layout` | PDF/render, đọc chữ và layout |
| `ocr_structure`, `ocr_document`, `ocr_text` | Bridge/cấu trúc, ghép/export tài liệu, hậu xử lý |
| `ocr_keywords`, `ocr_reporting` | Đếm từ khóa và Excel/readback |

Hai file đầu vào giữ đường gọi tương thích; thuật toán được chia theo trách nhiệm:

```text
src/ocr_structure/
  financial_table_reconstructor.py     # API import tương thích
  financial_tables/
    reconstructor.py                  # Điều phối tài chính
    patterns.py                       # Nhãn và token tài chính
    segmentation.py                   # Gom dòng, tách bảng
    columns.py                        # Cụm số và biên cột
    cells.py                          # Header/colspan và ô dữ liệu
    provenance.py                     # Ánh xạ nguồn, numeric guard
  document_layout_engine.py           # Điều phối layout bảng
  table_layout/
    patterns.py, row_rules.py          # Vocabulary, header, dòng
    ocr.py, ocr_cells.py               # Detector OCR chung và cell projection
    geometry.py                       # Biên cột, bao vùng
    vector.py, image_regions.py        # Chiến lược vector/vùng ảnh
```

Xem [hướng dẫn sửa bảng tài chính](src/ocr_structure/financial_tables/README.md), [hướng dẫn chiến lược layout](src/ocr_structure/table_layout/README.md) và [hợp đồng hình học](src/ocr_structure/FINANCIAL_GEOMETRY.md). Helper import một chiều; thay cột/ô/nguồn tại module phụ trách rồi chạy test sát phạm vi.

## Cấu trúc thư mục đầu ra

```text
output/batch_v8_001/
  batch_config.json, batch_input_manifest.json, batch_report.json
  batch_state.sqlite
  keyword_dictionary.snapshot.json
  MA_TRAN_DEM_TU_KHOA_<N>_FILES.xlsx
  new_suspicions_queue.json
  logs/
  <document_id>/
    result.md, result.txt, result.json, pages/
    document.json, document.md, extraction.json, structure.json
    manifest.json, quality.json, validation.json
    keyword_counts.json, keyword_two_tier.json, count_keywords.xlsx
    ocr_receipt.json, keyword_receipt.json, COMPLETED.json
```

Các sheet chính: `Ma trận từ khóa`, `Dem_Tier2`, `Cho_duyet`, `Tong_sau_duyet`, `Trich_dan_chi_tiet`, `Trich_dan_Tier2`; kèm sheet trạng thái/thông tin/lỗi và các cột review-only `Cho_duyet_dong_bi_loai`, `Ung_vien_chu_so`. Cột review-only không tự cộng vào tổng sau duyệt. `COMPLETED.json` và receipt nhận dạng/hash các artifact, không phải chứng nhận accuracy.

## Kaggle

Dùng [`kaggle/ocr_pdf_kaggle.ipynb`](kaggle/ocr_pdf_kaggle.ipynb), bật accelerator GPU và Internet, gắn dataset PDF rồi chạy các cell theo thứ tự. Đặt `REPO_URL` về repository này và `REPO_REF` về nhánh/commit cần kiểm. `GLOBAL_ALIASES=True` dùng rules của checkout, `ASSETS="none"` xuất gọn; `PREVIOUS_RESULTS_DIR` nhận gói kết quả cũ đã giải nén và giữ identity khi resume.

Để chạy đúng checkout local trước khi phát hành:

```powershell
.\.venv\Scripts\python.exe scripts/build_kaggle_source.py --output scratch/kaggle_source_v8_001.zip
```

Gắn ZIP qua Kaggle Input, điền `SOURCE_ARCHIVE` cùng `SOURCE_ARCHIVE_SHA256` do script in ra. Khi đổi rules hoặc mã, dùng lượt/output mới phù hợp; bản ZIP/checkout cũ không tự có cập nhật mới. Trong gói Kaggle, batch thường nằm dưới `documents/`, nên queue/ma trận nằm ở thư mục đó.

## Kiểm chứng

Hồi quy đầy đủ cần dependency legacy như [workflow CI](.github/workflows/tests.yml). Dùng môi trường kiểm thử riêng:

```powershell
py -3.11 -m venv .venv-test
.\.venv-test\Scripts\python.exe -m pip install -e ".[legacy,test]" --extra-index-url https://download.pytorch.org/whl/cpu

# Hồi quy unit, scientific và legacy compatibility
.\.venv-test\Scripts\python.exe scripts/run_pytest_scratch.py tests/unit tests/scientific tests/legacy_compat -q --capture=fd

# Registry và bản đồ kiến thức
.\.venv\Scripts\python.exe scripts/check_knowledge_map.py --check

# Chỉ khi cần kiểm thực thi GPU; dùng đường dẫn mới
.\.venv\Scripts\python.exe scripts/smoke_unified.py --output output/smoke_v8_001
.\.venv\Scripts\python.exe scripts/audit_batch_outputs.py --output output/smoke_v8_001 --report scratch/smoke_v8_001_audit.json --validate
```

Ngày 17/12/2026, [đợt kiểm thử P1 vòng 2](benchmark/evidence/p1r2_20261217.md) trên Windows có **3.202 bài đạt**, bỏ qua một bài kiểm tra liên kết tượng trưng dành cho Linux. Kiểm tra thực thi CLI và kiểm tra đầu ra trên GPU đều đạt. Xem thêm [GitHub Actions của bản mã đã đo](https://github.com/VuTuanAn1403/OCR_pdf/actions/runs/50073418676) và [kết quả ngày 21/11](benchmark/evidence/v8_publication_20261121.json).

Để đánh giá độ chính xác trên tài liệu thật, cần tập nhãn độc lập, dữ liệu và môi trường có thể nhận dạng lại cùng [quy trình chấm điểm](docs/quality_assurance/GROUND_TRUTH_PROTOCOL.md). Trạng thái `SUCCEEDED` chỉ xác nhận lượt chạy đã hoàn tất.

## Tài liệu liên quan

- [Trạng thái lộ trình v8](cai%20tien%20v2/10_TRANG_THAI_V8.json)
- [Kiến trúc và invariant](ARCHITECTURE.md)
- [Bản đồ tra cứu mã nguồn](docs/development/PROJECT_MAP.md)
- [Quy trình phát triển và kiểm chứng](docs/development/README.md)
- [Bàn giao gần nhất](docs/development/HANDOFF.md)
- [Ground Truth protocol](docs/quality_assurance/GROUND_TRUTH_PROTOCOL.md)
- [QA registry](benchmark/qa/README.md)
