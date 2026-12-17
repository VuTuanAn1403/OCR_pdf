# ocr_runtime

Paths/config, registry/model/dependency lock, fingerprint, GPU lease, process tree và chẩn đoán môi trường. Supervisor chỉ dùng API nhẹ; model/probe chạy trong process mục tiêu khi được yêu cầu.

- API: `paths`, `config`, `pipeline_policy`, `models`, `fingerprint`, `dependency_lock`, `process_tree.supervised_run`, `gpu_lease`; `python -m ocr_runtime.diagnose --json` chỉ đọc.
- `model_registry.first_changed_file` đọc lại từng tệp khi xác minh. `preflight.ProbeSequence` cho phép nhập Torch sớm trong tiến trình phụ thứ hai, chỉ cấp quyền chạy phép thử GPU khi lượt đầu thoát thành công. [Cờ, phạm vi và rollback](../../docs/performance/worker_startup_20261212/OPTIMIZATION_PLAN.md).
- `config/profiles.yaml` là cấu hình vận hành chuẩn. Tên YAML theo phiên bản chỉ tham chiếu về cùng tệp; mọi entry point kiểm policy OCR GPU toàn trang. Cấu hình baseline được lưu riêng trong `benchmark/baselines`.
- Dependency runtime: contracts/artifacts, PyYAML, psutil; `.[app]` là extra hỗ trợ sẵn. Cài `python -m pip install -e ".[app,dev]" pytest`.
- Test: `tests/unit/runtime`, `test_migration_code_roots.py`, `test_model_identity.py`, `test_venv_interpreter_paths.py`. Hai test import worker trong `test_runtime_package.py` skip khi chưa có runtime; không phải pass inference.
- Không resolve symlink Python venv thành interpreter hệ thống. Không sync runtime đang được batch dùng. Hash model phải chọn đúng file engine nạp, kể cả model nằm ngoài checkout.
- Khi đổi fingerprint, kiểm coverage mã coordinator/worker và stage invalidation bằng call counter, không chỉ chuỗi hash.
- Lỗi quan sát cây tiến trình (kể cả thiếu commit/pagefile) vẫn phải dọn Windows job hoặc process group rồi báo lại lỗi; không trả thành công khi kiểm tra thoát chưa đủ. Test nhánh lỗi dùng `tests/unit/runtime/test_process_tree_cleanup.py`, không thay nghiệm thu fault/soak thật.
- `torch_placement` kiểm thiết bị của tham số hiện hành và tensor đầu vào/đầu ra ở mỗi lần gọi module. Ghi CUDA Graph vẫn kiểm thiết bị nhưng không được tính là inference. Lượt phát lại chạy trực tiếp trên GPU, có bộ đếm riêng `placement.recognizer.vietocr_inference.decoder.replayed_steps` cho graph rộng. Cộng riêng `decoder.split[batch].replayed_steps` cho các cỡ batch trong receipt pha A. Bộ đếm tích lũy theo predictor. Cổng inference từng trang vẫn yêu cầu forward thực tế. Kiểm tra tại `tests/unit/runtime/test_torch_placement_audit.py`.

[Cài đặt, cách chạy và kiểm thử](../../README.md).
