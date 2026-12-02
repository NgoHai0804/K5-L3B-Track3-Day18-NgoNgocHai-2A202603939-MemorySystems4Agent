# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Ngô Ngọc Hải
- MSSV: 2A202603939
- Link repo: https://github.com/NgoHai0804/K5-L3B-Track3-Day18-NgoNgocHai-2A202603939-MemorySystems4Agent
- Commit code/báo cáo đã chạy: `289e104` (`nopbai`, gồm CP1–CP5 + bonus). Log trong `lab/results/` được sinh từ code tại commit này.
- Môi trường: Windows, Python `3.12.10`, chạy trong `.venv`.
- Dependency offline: `pytest 8.4.2`, `python-dotenv 1.0.1`, `tabulate 0.9.0`.
- Lệnh chạy chính:

```powershell
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
python lab/tools/test_lab.py -q
python lab/tools/test_lab.py lab/tests/autograder -q
python lab/tools/test_lab.py lab/tests/student -q
python lab/src/benchmark.py
```

- Kết quả tổng: `54 passed` (20 hạ tầng + 27 autograder + 4 test cá nhân + 3 test bonus), `check_frozen.py` báo `39/39 protected files match`, benchmark chạy hai lần cho kết quả giống nhau.

## Thiết kế CP1–CP3

### CP1 — `memory_store.py`

- **Estimator:** `estimate_tokens(text)` trả `0` cho chuỗi rỗng và `max(1, (len(text.strip()) + 3) // 4)` cho chuỗi có nội dung. Cùng một estimator được dùng ở Baseline, Advanced và benchmark.
- **Persistent profile:** `UserProfileStore` ánh xạ mỗi `user_id` sang `profiles/<user_id>/User.md`. `path_for` chỉ nhận ID khớp `[A-Za-z0-9_-]+`, chặn `..`, `/`, `\`, `:` và kiểm tra `resolve().is_relative_to(root_dir)`. `read_text`, `write_text`, `edit_text` (thay đúng lần đầu), `file_size` đúng hợp đồng. Thêm helper `facts()` và `upsert_facts()` để Advanced đọc/ghi fact có cấu trúc dạng `- key: value`.
- **Trích fact:** `extract_profile_updates` tách câu, bỏ câu hỏi/yêu cầu (`?`, từ hỏi, `nhắc lại`, `cho mình biết`...), bỏ nhiễu (`nơi đi họp`, `câu đùa`), chọn giá trị mới khi có correction. Location dùng `find_known_locations` kết hợp điểm âm/dương theo ngữ cảnh (`không còn ở`, `chuyển sang sống ở`, `chỉ là nơi đi họp`). Nghề dùng cặp modifier + role (`backend engineer`, `MLOps engineer`, `Product manager`). Style và interests được gom theo cue.
- **Compact:** `summarize_messages` luôn giữ summary cũ trước, thêm các dòng có fact, cắt tối đa 2000 ký tự. `CompactMemoryManager` giữ tối đa `keep_messages` message gần nhất, nén phần cũ vào summary khi `len(messages) > keep_messages` và context vượt `threshold_tokens`; counter tăng theo từng lần nén và tách theo thread.

### CP2 — `agent_baseline.py`

- Session key theo `thread_id`, chỉ nhớ trong thread hiện tại.
- Không tạo `User.md`; `memory_file_size` và `compaction_count` luôn `0`.
- `token_usage` cộng `estimate_tokens(user) + estimate_tokens(response)` mỗi lượt; `prompt_token_usage` cộng context thực dùng (lịch sử thread đang dài dần).

### CP3 — `agent_advanced.py`

- Đúng thứ tự: extract fact → ghi `User.md` → append user vào compact → đo prompt → sinh response → append assistant → cộng counter.
- `_estimate_prompt_context_tokens` gồm profile + summary + recent messages (message hiện tại đã nằm trong recent, không cộng đôi).
- Interests và style được merge; pet giữ giá trị có tên; correction thay giá trị cũ.
- Tạo instance mới từ cùng `state_dir` vẫn đọc được fact; user `a`/`b` không lẫn hồ sơ.

## Hai bảng benchmark CP4

### Công thức chất lượng và cách chấm

- **Recall:** chuẩn hóa Unicode `NFC` rồi `casefold()`; so khớp dạng substring. `expected` rỗng trả `0`; đủ tất cả = `1`; một phần = `0.5`; không có = `0`.
- **Quality 0–5:** `5 * (0.7 * coverage + 0.2 * has_structure + 0.1 * concise)`, trong đó `coverage = recall_points`, `has_structure` nếu câu trả lời có bullet/số, `concise` nếu độ dài 1–600 ký tự. Đây là heuristic offline, không phải đánh giá ngữ nghĩa của LLM thật.
- **Agent tokens only:** cộng `user + assistant` một lần cho mọi lượt, gồm cả lượt recall; không cộng phần lịch sử lặp lại.
- **Prompt tokens processed:** cộng context thực sự dùng ở từng lượt (profile + summary + recent + user hiện tại), gồm cả training và recall threads.
- **Memory growth:** tổng `after - before` của profile cho mọi user trong suite; Baseline luôn `0`.
- **Compactions:** tổng số lần compact trên mọi thread của suite, gồm cả thread recall.
- **State sạch:** dùng `tempfile.TemporaryDirectory` và `dataclasses.replace(config, state_dir=...)` cho từng suite.

### Standard — `conversations.json` (10 conversation, 101 turn, 14 recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3339 | 14289 | 0.00 | 0.50 | 0 | 0 |
| Advanced | 3126 | 22353 | 1.00 | 4.00 | 383 | 0 |

### Stress — `advanced_long_context.json` (1 conversation, 16 turn, 3 recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2955 | 24012 | 0.00 | 0.50 | 0 | 0 |
| Advanced | 2966 | 11002 | 1.00 | 4.00 | 238 | 22 |

- Benchmark chạy hai lần trên state sạch; hash SHA-256 của hai log giống nhau.
- Standard: Advanced recall `1.00` so với Baseline `0.00`.
- Stress: Advanced prompt `11002` thấp hơn Baseline `24012` nhờ `22` lần compact.

## Phân tích và test CP5

- **Recall qua instance mới:** Advanced ghi fact vào `User.md`, nên instance mới vẫn trả lời đúng tên/nơi ở; Baseline chỉ có short-term nên quên khi đổi thread.
- **Advanced tốn hơn ở hội thoại ngắn:** profile được mang vào prompt mỗi lượt, trong khi thread Standard ngắn chưa đủ lớn để compact, nên prompt Advanced cao hơn Baseline.
- **Compact giúp thread dài:** ở Stress, summary thay phần lịch sử cũ nên prompt Advanced giảm mạnh (`24012 → 11002`), nhưng vẫn phải giữ recent message và fact ổn định.
- **Correction và nhiễu:** giá trị mới thay giá trị cũ; câu hỏi và nhiễu `Hà Nội`/`product manager` không ghi vào hồ sơ.
- **Memory growth:** Advanced tăng `383` byte (Standard) và `238` byte (Stress) do `User.md`; đây là chi phí thật của persistent memory.
- **Giới hạn:** chấm recall bằng so khớp chuỗi có thể đúng chuỗi nhưng sai nghĩa; quality là heuristic; offline simulation không phải đo chất lượng LLM thật hay hóa đơn API; summary có thể làm mất chi tiết.
- **Lỗi đã tìm và sửa:** ban đầu tên thú cưng (`Bơ`) bị trích nhầm thành `name`, và câu yêu cầu không có dấu `?` bị ghi thành fact. Đã sửa bằng cách bỏ qua câu có cue thú cưng khi trích tên, cắt tên tại connector (`vì`, `và`, ...), và nhận diện request phrase. Bằng chứng kiểm lại: Standard `14/14` câu recall, Stress `3/3`, toàn bộ `51` test pass.
- **Bốn test cá nhân:** `test_user_markdown_read_write_edit`, `test_compact_trigger`, `test_cross_session_recall`, `test_compact_reduces_prompt_load_on_long_thread`; mỗi test dùng `tmp_path`, `force_offline=True` và có assertion thật.
- **Log:** `lab/results/pytest-core.txt`, `pytest-student.txt`, `benchmark.txt` (thêm `pytest-full.txt`, `benchmark-run2.txt`); log bonus `bonus-tests.txt`, `bonus-confidence.txt`, `bonus-decay.txt`.

## Bonus và tự đánh giá

- **B1 — Confidence threshold (+3):** đã thêm confidence cho từng fact (`0.95` tên rõ, `0.9` location/nghề có cue mạnh, `0.85` style/đồ uống/món ăn/pet có tên, `0.75` interests/pet không tên) và trừ `0.25` khi câu có hedge (`chắc`, `có lẽ`, `hình như`, `có thể`, ...). Advanced chỉ ghi fact khi `confidence >= config.confidence_threshold`. Demo: `threshold=0.7 -> {'name': 'Lan Anh'}` (fact yếu `Cần Thơ` bị bỏ); `threshold=0.5 -> {'location': 'Cần Thơ'}`.
- **B2 — Memory decay (+3):** `AdvancedAgent.decay_window` (mặc định `0` = tắt để không ảnh hưởng core). Khi bật, fact không được nhắc lại sau `decay_window` lượt sẽ bị xóa khỏi hồ sơ; fact được nhắc lại reset tuổi. Demo: học `Huế`, sau 3 lượt không liên quan -> hồ sơ rỗng; test reinforcement cho thấy nhắc lại trong cửa sổ thì fact ở lại.
- **B3 — Live mode:** không thực hiện vì cần provider/API key thật và rủi ro lộ secret.
- **Log bonus:** `lab/results/bonus-tests.txt`, `bonus-confidence.txt`, `bonus-decay.txt`.
- **Tự chấm bắt buộc (tham khảo):** C1 5/5, C2 10/10, C3 15/15, C4 10/10, C5 15/15, C6 10/10, C7 10/10, C8 10/10, C9 5/5, C10 10/10 — tổng kỳ vọng `100/100`, còn chờ TA đọc code và vấn đáp.
- **Bonus tự chấm:** B1 `+3`, B2 `+3`, B3 `0` -> `6/10`.
- **Phần còn thiếu:** chưa làm B3 live mode; repo chưa đổi đúng mẫu `K5-L34-Track3-DAY18-...` (đang là `K5-L3B-Track3-Day18-...`).

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI:** dùng trợ lý Kilo Code để hỏi hướng thiết kế, gợi ý code và chẩn đoán lỗi extraction/compact. Toàn bộ kết quả được kiểm chứng bằng cách chạy test, benchmark và đọc lại log; tôi hiểu và giải thích được code đã nộp.
- **Nguồn tham khảo:** `README.md`, `docs/RULES.md`, `docs/CHECKPOINTS.md`, `docs/contracts.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md`, `docs/student_guide.md`, slide `lec/K5 - Day18 - Track 3 - Memory-systems-for-agents.md`, tài liệu Python về `pathlib`, `unicodedata`, `tempfile`, `dataclasses`.
- **Khó khăn:** xử lý tiếng Việt cho correction/nhiễu, giữ fact qua nhiều lần compact, và tránh đếm đôi token/prompt. Cách giải quyết: dùng scoring theo ngữ cảnh cho location/profession, kế thừa summary cũ khi nén, và cộng token theo counter của agent cho từng thread duy nhất.
