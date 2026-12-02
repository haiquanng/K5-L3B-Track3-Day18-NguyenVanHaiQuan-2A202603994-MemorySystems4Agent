# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Nguyễn Văn Hải Quân.
- MSSV: 2A202603994.
- Ngày lập báo cáo: 02/12/2026, GMT+7.
- Repository: https://github.com/haiquanng/K5-L3B-Track3-Day18-NguyenVanHaiQuan-2A202603994-MemorySystems4Agent
- Commit code đã chạy: `d917d3e1cdb524c5b09cab5d963320b7487b590c`.
- Môi trường thực thi: macOS 15.5, ARM64; Python 3.12.10; pytest 8.4.2, python-dotenv 1.0.1, tabulate 0.9.0 trong `.venv`.
- Phạm vi: CP1–CP5 offline. Không cần API key, GPU, SDK LLM hoặc dịch vụ bên ngoài. Không thực hiện bonus.

Các lệnh kiểm chứng được Codex thực thi trực tiếp trên checkout này. Log bên dưới là stdout/stderr được lưu từ tiến trình Python thành công, không phải số liệu từ template. Metadata lệnh, mã thoát, môi trường, commit và SHA-256 benchmark nằm trong [run-evidence.json](../../lab/results/run-evidence.json).

Từ root repository:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r lab/config/requirements.txt
.venv/bin/python lab/tools/check_frozen.py
.venv/bin/python lab/tools/test_lab.py --smoke -q
.venv/bin/python lab/tools/test_lab.py lab/tests/autograder -q
.venv/bin/python lab/tools/test_lab.py lab/tests/student -q
.venv/bin/python lab/tools/test_lab.py -q
.venv/bin/python lab/src/benchmark.py
.venv/bin/python lab/src/benchmark.py
.venv/bin/python -m pip check
```

Ngưỡng mặc định dùng trong hai bảng là `compact_threshold_tokens=600`, `compact_keep_messages=4`. Để tái hiện chính xác trên máy có cấu hình riêng, bỏ các override `COMPACT_THRESHOLD_TOKENS`/`COMPACT_KEEP_MESSAGES`. Các test luôn ép offline và dùng state tạm; benchmark khởi tạo agent mới và `TemporaryDirectory` riêng cho từng suite, không xóa thư mục runtime thật. Không sửa dữ liệu, dependency, helper, autograder, checker hoặc manifest.

## Thiết kế CP1–CP3

### Ba lớp memory và phạm vi truy xuất

Baseline giữ toàn bộ message user/assistant trên RAM, tách theo cặp `(user_id, thread_id)`. Khi trả lời, nó trích fact từ các message user trong đúng session; không đọc/ghi `User.md`. Một thread mới vì thế không biết tên đã dạy ở thread trước.

Advanced kết hợp ba lớp:

1. **Recent messages:** giữ nguyên nội dung và thứ tự phần lịch sử gần nhất trong RAM, theo từng user/thread.
2. **Persistent profile:** `UserProfileStore` ghi tám field tên, nơi ở, nghề, style, mối quan tâm, đồ uống, món ăn và thú cưng vào Markdown. Instance mới đọc lại file; không cần chia sẻ dict trong RAM. Upsert thay giá trị cùng field, tránh tích lũy cả nghề/nơi ở cũ lẫn mới.
3. **Compact summary:** khi tổng estimator của summary + messages vượt ngưỡng và có message cũ để nén, chuyển phần cũ thành summary, giữ tối đa `keep_messages` recent. Summary kế thừa field cũ, cập nhật từ các khẳng định mới; chỉ giữ tối đa sáu ghi chú, mỗi ghi chú tối đa 160 ký tự sau loại từ lặp. Counter chỉ tăng khi có phần messages bị chuyển sang summary.

`context()` trả bản sao message để code gọi không vô tình sửa state. Summary là memory theo session trong RAM, không phải memory bền vững; chỉ profile tồn tại sau restart. Profile mới nhất được ưu tiên hơn summary cũ khi trả lời, ngăn summary khôi phục fact đã bị correction ở phiên khác.

Hai agent dùng khóa JSON của cặp user/thread để tránh nhầm khi nhãn có ký tự phân cách. Nếu nhiều user dùng cùng nhãn thread công khai, history vẫn độc lập; các hàm counter vốn chỉ nhận `thread_id` sẽ cộng các session mang nhãn đó. Benchmark tạo nhãn riêng cho mỗi thread nên mỗi counter được cộng đúng một lần.

### Estimator, CRUD và đường dẫn

`estimate_tokens(text) = ceil(len(normalize_text(text))/4)`, trong đó helper chuẩn hóa NFC, gộp khoảng trắng và trim; chuỗi rỗng cho 0. Cả hai agent dùng cùng hàm cho từng thành phần context. Đây là phép ước lượng cố định theo ký tự, không phải tokenizer của provider.

Profile dùng các dòng `- field: value` theo thứ tự ổn định dưới tiêu đề `# User profile`. `read_text()` của user chưa có file trả chuỗi rỗng; `write_text()` tạo thư mục; `edit_text()` chỉ thay lần xuất hiện đầu, trả `False` khi không tìm thấy hoặc search rỗng; kích thước được đo bằng byte UTF-8 thực của file.

ID chứa slash/backslash, dấu hai chấm, ID rỗng, `.`/`..` hoặc vượt 120 byte UTF-8 bị từ chối. Thư mục thực tế là `profiles/u-<hex UTF-8 của user_id>/User.md`: mã hex chữ thường ánh xạ một-một, phân biệt `Alice`/`alice` ngay cả trên filesystem không phân biệt hoa thường. Trước khi truy cập, đường dẫn resolve phải nằm trong root; symlink trỏ ra ngoài bị từ chối. Đây là kiểm tra cho lab một tiến trình; chưa xử lý cuộc đua symlink do tác nhân khác thay đường dẫn đồng thời.

### Fact, correction và nhiễu

Extraction dùng mẫu khẳng định tiếng Việt tổng quát, không import dataset hoặc đọc `expected_contains`. Tên/nghề/địa danh không hard-code theo dữ liệu mẫu; test riêng dùng Khánh Vy, Hà Tĩnh, Rust, robotics, trà sen và mèo Mít.

Bộ trích xuất phân biệt chủ ngữ ngôi thứ nhất với sở hữu: `Bạn mình tên là An` và `Mẹ tôi sống ở Tokyo` không đổi hồ sơ user. Nó bỏ câu hỏi có hoặc không có dấu `?`, yêu cầu `nhắc lại`, câu giả định, dự định tương lai, phủ định và câu đùa. `Mình ở Hà Nội để họp` được nhận là chuyến đi, không thay nơi ở. `Mình chuyển sang sống ở Hà Tĩnh` cập nhật location, không thay profession. `Mình làm việc ở thư viện` không được hiểu là tên nghề.

Correction được xử lý trái sang phải theo mệnh đề. Với `Giờ mình đang ở Hà Tĩnh chứ không còn ở Cần Thơ nữa`, phần khẳng định mới được giữ, phần phủ định cũ bị bỏ. Summary và profile đều cập nhật theo cùng bộ trích xuất. Chỉ message user dạy fact; lời assistant không được dùng làm bằng chứng cho hồ sơ.

Offline response lấy các field mà câu hỏi yêu cầu từ context/profile thực tế, trả rõ “chưa có thông tin” khi thiếu. Agent chỉ mô phỏng recall hồ sơ, không sinh lập luận hoặc trả lời mọi loại câu hỏi như LLM. Nhớ preference `3 bullet` không có nghĩa mọi câu trả lời đã được định dạng thành ba bullet: benchmark này kiểm tra việc nhớ preference.

## Hai bảng benchmark CP4

Output nguyên văn từ [benchmark.txt](../../lab/results/benchmark.txt):

Standard benchmark
Conversations: 10; training turns: 101; recall questions: 14
| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 3333 | 14375 | 0.000 | 1.000 | 0 | 0 |
| Advanced | 3283 | 20822 | 1.000 | 5.000 | 259 | 0 |

Long-Context Stress benchmark
Conversations: 1; training turns: 16; recall questions: 3
| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 2691 | 22033 | 0.000 | 1.000 | 0 | 0 |
| Advanced | 2693 | 8962 | 1.000 | 5.000 | 234 | 17 |

[benchmark-repeat.txt](../../lab/results/benchmark-repeat.txt) giống lần đầu từng byte. Mỗi lần chạy lại tạo state sạch; không dùng hồ sơ đã học từ lần trước. Standard gồm 10 conversation, 101 lượt training và 14 lượt recall; Stress gồm 1 conversation, 16 lượt training và 3 lượt recall. Recall được hỏi ngay sau mỗi conversation, mỗi câu dùng thread mới riêng. Hồ sơ của cùng user được giữ giữa các conversation trong cùng suite.

### Công thức và phạm vi sáu chỉ số

- **Agent tokens only:** tổng `estimate_tokens(user) + estimate_tokens(assistant)` của mọi lượt training và recall, mỗi message một lần.
- **Prompt tokens processed:** cộng context thực sự truy cập trước khi sinh từng response. Baseline tính toàn bộ message lịch sử và user hiện tại. Advanced tính profile + summary + recent messages sau append user. User hiện tại đã nằm trong recent nên không cộng thêm lần nữa. Không có system prompt riêng trong mô phỏng. Lịch sử xuất hiện ở nhiều lượt được tính lại ở mỗi lượt đó.
- **Cross-session recall:** chuẩn hóa NFC và casefold rồi so khớp chuỗi con; đủ tất cả chuỗi kỳ vọng cho 1, có một phần cho 0.5, không có cho 0; expected rỗng cho 0. Lấy trung bình trên mọi câu recall. `expected_contains` chỉ đi vào hàm chấm sau response.
- **Response quality:** nếu response rỗng cho 0; còn lại `Q = 4 × recall_points + I(số từ ≤ 80)`, trong khoảng 0–5. Trung bình trên các câu recall. Vì vậy Baseline có thể đạt 1 nhờ câu ngắn dù không nhớ fact. Đây là điểm bao phủ chuỗi và độ ngắn, không phải đánh giá ngữ nghĩa hay độ trôi chảy.
- **Memory growth:** tổng kích thước profile sau suite trừ trước suite cho tất cả user; Baseline luôn 0. Suite sạch có kích thước ban đầu bằng 0. Đây là kích thước cuối, không phải tổng byte đã ghi qua nhiều lần upsert.
- **Compactions:** cộng counter ở tất cả training/recall threads; cả append user và append assistant đều có thể kích hoạt compact.

### Phân tích ngắn/dài và đối chứng compact

Standard: Advanced dùng 20.822 prompt token, cao hơn Baseline 14.375 khoảng **44,85%**. Các conversation ngắn chưa vượt ngưỡng nên không có compaction; Advanced vẫn phải mang hồ sơ vào từng prompt để nhớ qua phiên. Đổi lại, recall tăng từ 0 lên 1.000. Token hội thoại không phải prompt load: lịch sử được xử lý lại nhiều lần nhưng chỉ được tính một lần ở cột hội thoại.

Stress: Advanced dùng 8.962 so với Baseline 22.033 prompt token, giảm **59,32%**, với 17 compaction và recall 1.000. Token hội thoại 2.693 gần bằng Baseline 2.691; lợi ích chính đến từ lượng context phải truy cập lại. Ngưỡng compact là điều kiện kích hoạt, không bảo đảm một message rất dài hoặc recent luôn dưới 600 token.

Đối chứng cùng Advanced, chỉ đổi ngưỡng từ 600 thành 1.000.000; state riêng ở mỗi nhánh, giữ nguyên dataset và `keep_messages=4`. Kết quả và assertion được lưu tại [compact-control.txt](../../lab/results/compact-control.txt):

Stress control: identical agent, dataset, profiles, responses; only compact threshold changes.
| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | --- | --- | --- | --- | --- | --- |
| Advanced compact=600 | 2693 | 8962 | 1.000 | 5.000 | 234 | 17 |
| Advanced compact=1000000 | 2693 | 22720 | 1.000 | 5.000 | 234 | 0 |
Prompt reduction: 60.55%
Control assertions: PASS

Cùng token hội thoại, recall và kích thước profile, bật compact giảm **60,55%** prompt so với Advanced không compact. Có thể tái hiện bằng `dataclasses.replace(config, compact_threshold_tokens=...)`, tạo `TemporaryDirectory`, chạy `run_agent_benchmark()` trên Stress cho từng ngưỡng. Hai bảng benchmark chính vẫn dùng config mặc định.

Profile cuối Standard tăng 259 byte và Stress 234 byte. Schema giới hạn số field nên các lần correction thay nội dung thay vì nối lịch sử vô hạn, nhưng giá trị field vẫn có thể dài dần; chưa có quota hoặc decay. Đọc/ghi lại Markdown mỗi lượt có fact cũng tạo I/O; benchmark chưa đo latency, RAM hoặc write amplification.

## Test CP5, review và lỗi đã sửa

Kết quả cuối trên commit code nêu ở đầu:

| Nhóm | Kết quả | Bằng chứng |
| --- | --- | --- |
| File khóa | 39/39 khớp | [frozen.txt](../../lab/results/frozen.txt) |
| Hạ tầng | 20 pass | [pytest-smoke.txt](../../lab/results/pytest-smoke.txt) |
| Autograder | 27 pass | [pytest-core.txt](../../lab/results/pytest-core.txt) |
| Cá nhân | 50 pass, gồm các case tham số hóa | [pytest-student.txt](../../lab/results/pytest-student.txt) |
| Toàn bộ | 97 pass | [pytest-all.txt](../../lab/results/pytest-all.txt) |
| Dependency | Không có dependency lỗi | [dependencies.txt](../../lab/results/dependencies.txt) |

Bốn test được giao đã có assertion thật:

1. `test_user_markdown_read_write_edit`: kiểm tra file UTF-8, đọc lại qua store mới, edit một lần, chuỗi không tìm thấy, search rỗng, kích thước byte và tách user.
2. `test_compact_trigger`: ép nén nhiều lần, giữ chính xác hai recent messages, giữ tên Bảo Trân trong summary, summary ngắn hơn phần lịch sử cũ và thread khác không có counter.
3. `test_cross_session_recall`: Baseline nhớ cùng thread nhưng quên thread mới; Advanced tạo instance mới vẫn nhớ từ file và không lẫn user khác.
4. `test_compact_reduces_prompt_load_on_long_thread`: cùng 30 input dài, hai agent có cùng token hội thoại; Advanced có compact và xử lý prompt ít hơn.

Các test ngoài dataset bắt path traversal/symlink, ID khác case, Unicode NFD, địa danh ngoài helper, correction, câu hỏi không dấu hỏi, nhiễu/chủ ngữ người khác, profile chứa đủ tám field, hai user cùng nhãn thread, counter prompt chính xác, kế thừa summary, ghi chú summary không tự phình qua các lần nén, benchmark nhiều user/ID conversation trùng/rỗng, chạy main hai lần và giữ nguyên file runtime có sẵn.

Quá trình kiểm chứng đã phát hiện lỗi dù autograder xanh: yêu cầu “nhắc lại” bị lưu thành fact; nghề bị ghi thành “việc ở quán cà phê”; correction chứa cả khẳng định mới và phủ định cũ bị loại cả câu. Test hồi quy được chạy đỏ trước khi sửa bộ lọc, ranh giới mệnh đề và danh sách sở thích.

Một lượt review độc lập của agent Codex khác còn tái hiện việc hai ID khác case dùng chung file trên macOS, chuyển nơi ở ghi đè nghề, địa điểm đi họp thay nơi ở và thông tin người khác thay tên user. Các ca này được viết thành test thất bại, sau đó sửa ánh xạ thư mục, chủ ngữ và điều kiện extraction. Sau sửa, toàn suite 97 test pass. Không sửa autograder để làm xanh, không bỏ/skip test.

## Giới hạn và tự đánh giá

Regex hiện chỉ hỗ trợ một tập cách diễn đạt tiếng Việt; câu phức tạp, trích dẫn, phủ định lồng nhau hoặc correction chưa được nhận dạng vẫn có thể bị bỏ sót hoặc hiểu sai. Chỉ có phủ định mà không nêu giá trị thay thế chưa xóa field cũ. Một preference ngắn hơn có thể thay style dài đã lưu trước đó. Upsert chưa có provenance, version history, đồng bộ nhiều tiến trình hoặc ghi file nguyên tử; chỉ phù hợp lab offline một tiến trình.

Summary giữ chắc các field đã trích được, nhưng ghi chú chỉ là đoạn trích có mất mát, không phải tóm tắt ngữ nghĩa. Nó không bảo đảm giữ mọi con số/quan hệ/ý nghĩa của bốn tin tức trong Stress; chưa chứng minh trả lời follow-up bất kỳ từ các ghi chú đó. Recall 1.000 chỉ áp dụng các câu hỏi hồ sơ đang có, không chứng minh mọi thông tin dài đều được bảo toàn. So khớp chuỗi còn có thể thưởng cho câu trả lời chứa cả fact đúng và fact sai; vì vậy test correction kiểm tra riêng việc không xuất hiện giá trị cũ.

Mọi token là ước lượng theo ký tự. Điểm quality không do người chấm hoặc LLM judge tạo, không được diễn giải là chất lượng model thật hoặc số tiền API. Response offline chủ yếu là xác nhận và truy xuất field. Các kết quả không suy rộng sang Mem0, LangGraph hay provider live trong thư mục tham khảo.

Tự đối chiếu kỹ thuật theo rubric, chờ TA đánh giá code và khả năng giải thích:

| Tiêu chí | Điểm đề xuất | Bằng chứng chính |
| --- | --- | --- |
| C1 estimator | 5/5 | cp1, Unicode, counter dùng chung |
| C2 CRUD/path | 10/10 | CRUD/isolation/traversal/symlink/case |
| C3 compact | 15/15 | recent/summary/counter, đối chứng bật/tắt |
| C4 Baseline | 10/10 | cùng thread/thread mới, không có profile |
| C5 persistent recall | 15/15 | tạo lại instance, đọc file, đủ context |
| C6 correction/nhiễu/user | 10/10 | hồi quy kiểm tra fact mới và loại fact cũ |
| C7 metrics | 10/10 | sáu cột, công thức và giới hạn |
| C8 benchmark protocol | 10/10 | spy autograder, state tạm, hai lần giống byte |
| C9 test cá nhân | 5/5 | bốn test hoàn thiện và hồi quy ngoài dataset |
| C10 báo cáo/bằng chứng | 10/10 | báo cáo đổi tên, log thật và commit code |
| **Bắt buộc đề xuất** | **100/100** | Không suy điểm chỉ từ số test pass |
| **Bonus** | **0/10** | Không làm confidence threshold, decay hoặc live |

Điểm trên là tự đối chiếu phần kỹ thuật, không xác nhận điểm chính thức hoặc thay việc giải thích bài. Tên repo hiện có `L3B-Track3-Day18`, chưa khớp mẫu `L34-Track3-DAY18` trong đề; không tự đổi remote do hướng dẫn yêu cầu giữ remote/mã nguồn đề. Chưa nộp link trên LMS: bước đó phải do chủ tài khoản thực hiện theo thông báo lớp. Không có căn cứ trong repo để xác nhận deadline thực tế.

## AI, tài liệu tham khảo và khó khăn

**Khai báo AI:** OpenAI Codex đọc yêu cầu, đề xuất thiết kế, trực tiếp triển khai bốn module và test, sửa lỗi, chạy kiểm chứng/benchmark, tổng hợp báo cáo và thực hiện commit/push theo yêu cầu. Một agent Codex độc lập review code và đưa bốn lỗi tái hiện được. Đây là phần hỗ trợ triển khai đáng kể, không chỉ sửa chính tả. Không tuyên bố học viên đã tự viết toàn bộ code hoặc đã tự kiểm chứng/giải thích sau khi nhận hỗ trợ. Trước khi nộp, học viên cần đọc và giải thích được phạm vi memory, correction, counter và giới hạn; khai báo này phục vụ việc đánh giá theo quy định sử dụng AI của lớp.

Nguồn đã đọc: [README](../../README.md), [RULES](../../docs/RULES.md), [contracts](../../docs/contracts.md), [student guide](../../docs/student_guide.md), [CHECKPOINTS](../../docs/CHECKPOINTS.md), [exercises](../../docs/exercises.md), [RUBRIC](../../docs/RUBRIC.md), [SUBMISSION](../../docs/SUBMISSION.md), scaffold, helper và test cố định trong repo. Các ví dụ live chỉ được đọc để phân biệt phạm vi, không được dùng thay phần core. Không sao chép output kiểm chứng mẫu trong `docs/validation/` làm kết quả của bài.

Khó khăn chính là phân biệt recall với khẳng định, correction với phủ định và chủ ngữ thực của câu tiếng Việt. Quyết định ưu tiên là lưu field hiện tại, từ chối tình huống mơ hồ và bổ sung test quan sát được thay vì chỉ cố khớp chuỗi expected. Đối chứng bật/tắt compact được dùng để tách tác động của việc nén khỏi độ dài response. Mọi sửa đổi source nằm trong phạm vi file được phép; 39 file khóa giữ nguyên.
