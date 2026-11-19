# Barem v1.4 (từ v1.3; D9, D10 chốt 15/11/2026)

v1.4 chỉ đổi **phạm vi template thi đấu** (không chấm ở cả B1, B2, B3) và **cách đếm "một chỗ"** code chết. Không đổi tiêu chí, số mức, ngưỡng, trọng số hay điều kiện của các mức. Bản ghi chấm theo v1.3 (CAL-0-v2) giữ nguyên phiên bản v1.3.

Nguồn gốc (từ v1.3):
Soạn 06/11/2026 từ v1.2, kết quả CAL-A (v1.1) và CAL-B (v1.2), và phân tích 60 bài lệch. Mọi quy tắc nằm **trong từng tiêu chí, tại từng mức**. Không có danh sách quy tắc chung bên ngoài; quy tắc dùng cho nhiều tiêu chí được nhắc lại ở mỗi tiêu chí.

Bản trình bày 07/11/2026 chỉ viết lại câu chữ để đọc được ngay trên màn chấm: điều kiện của từng mức ghi đầy đủ bằng lời, không dùng mã câu hỏi (Q1…) hay ký hiệu (K, H, N). **Không đổi quy tắc, ngưỡng hay mức so với bản 06/11.**

**Không đổi:**
- 4 tiêu chí.
- 4 mức: 4 Vượt mức cần thiết · 3 Đạt (mốc chuẩn) · 2 Chưa đạt, vấn đề cục bộ · 1 Có vấn đề mang tính hệ thống.
- Trọng số B1 1,5 · B2 1 · B3 0,5 · B4 1.
- B4 = `NO_TEST_DATA`.
- B2 xét ý nghĩa của tên, B3 xét kiểu chữ của tên (từ v1.2).

**Cách chấm mỗi tiêu chí (giống nhau cho B1, B2, B3):**
1. Đọc Phạm vi.
2. Trả lời các câu hỏi kiểm tra theo thứ tự.
3. Đọc bảng mức **bắt đầu từ mức 3**.
4. Hạ mức khi có bằng chứng. Nâng lên mức 4 chỉ khi đủ mọi điều kiện của mức 4.
5. Nếu bài khớp nhiều mức, chọn **mức thấp nhất** khớp.

---

## Template thi đấu (áp dụng cho B1, B2, B3)

**Template thi đấu** là phần code **không phụ thuộc đề bài**, thường do thí sinh tự viết sẵn và dán vào mọi bài: lớp hoặc hàm đọc/ghi nhanh (`FastReader`, `InputReader`, `input = sys.stdin.readline`), macro rút gọn (`#define rep`), `typedef`/`using` rút gọn kiểu, hàm tiện ích chung (`gcd`, `lcm`, lũy thừa modulo, `chmin`, `chmax`).

**Phép thử:** thay phần đó bằng I/O chuẩn hoặc phép toán tương đương mà **thuật toán giải bài không đổi** → là template.

**Không phải template (tính là code người viết):**
- Hàm tiện ích đã bị sửa riêng cho đề (ví dụ `nextInt()` trừ 1 để đổi chỉ số, hàm đọc kiêm dựng đồ thị).
- Hàm tiện ích nằm lẫn giữa phần giải.
- `main`, `solve` và mọi hàm chứa thuật toán giải bài, dù tên quen thuộc.

**Cách xử lý:**
- Template **không được chấm ở cả B1, B2, B3**: không đếm dòng (B1), không xét tên (B2), không xét thụt lề, magic number, code chết, kiểu chữ (B3).
- Không gắn bằng chứng vào dòng template.
- Màn chấm đánh dấu vùng **nghi template**; người chấm **xác nhận** hoặc **giữ để chấm**. Vùng chưa xác nhận vẫn thuộc phạm vi chấm. Mỗi người chấm tự xác nhận, không dùng chung quyết định của người kia.
- Không chắc một đoạn có phải template hay không → giữ để chấm và ghi vào `questionsAsked`.

---

## B1. Cấu trúc & phân rã

### Phạm vi

**Chấm ở B1:**
- Code lặp lại, kể cả lặp giữa các hàm.
- Khối gộp nhiều trách nhiệm.
- Cách tách đơn vị: hàm, hoặc khối logic trong `main` có ranh giới rõ.

**Không chấm ở B1:**
- Dòng trống, "dính chùm", khoảng trắng, thụt lề → chấm ở B3.
- Tên → chấm ở B2.
- Đúng/sai, hiệu năng, độ phức tạp → không chấm.

**Lưu ý:**
- Bài không biên dịch được vẫn chấm. Bỏ qua lỗi cú pháp, kể cả tên không hợp lệ.
- Chấm theo ngôn ngữ và phiên bản thực tế của bài (gồm Python 2). Không trừ điểm vì người chấm không quen cú pháp.

### Định nghĩa

| Thuật ngữ | Nghĩa |
|---|---|
| **Dòng code** | Dòng có lệnh. **Không đếm:** dòng trống; dòng chỉ có `{`, `}`, `)`, `end`; `#include`/`import`/`using`/`package`; dòng chỉ có chú thích; **template thi đấu** (xem mục Template thi đấu) |
| **Đoạn lặp** | Hai hay nhiều đoạn code **giống nhau về cấu trúc**, chỉ khác hằng số, ký tự, chỉ số hoặc tên biến. Đoạn lặp phải có **≥ 2 dòng code**, hoặc chứa một rẽ nhánh hay vòng lặp. Ba lệnh đọc input riêng lẻ (`cin >> a; cin >> b; cin >> c;`) **không** là đoạn lặp |
| **Số lần lặp** | Đếm số bản của cùng một khuôn. Ví dụ: 4 vòng lặp giống nhau cho 4 chất bài S/H/C/D = **4 lần** |
| **Gộp hợp lý** | Gộp được thành một vòng lặp, một bảng tra, hoặc một hàm có tham số, mà code sau khi gộp không dài hơn và không khó đọc hơn. Hoán đổi số nguyên trong Java (phải chuyển sang mảng) là **khó gộp hợp lý** |
| **Đơn vị** | Một hàm tự viết, hoặc một khối liên tục trong `main` làm một việc nhận ra được bằng đọc lướt (đọc input / xử lý / in) |
| **Gộp nhiều trách nhiệm** | Một khối mà đọc, xử lý, in **đan xen nhau từng dòng**, không tách được thành các khối liên tục bằng đọc lướt |

### Câu hỏi kiểm tra — trả lời theo thứ tự

| # | Câu hỏi | Trả lời |
|---|---|---|
| Q1 | Bài có bao nhiêu dòng code? | Màn chấm tự đếm theo định nghĩa trên |
| Q2 | Có đoạn lặp (theo định nghĩa) không? Lặp bao nhiêu lần? Ghi dòng của từng bản | Không / 2 lần / ≥ 3 lần |
| Q3 | Nếu có đoạn lặp: trong ngôn ngữ này, có gộp hợp lý được không? | Có / Không (ghi lý do) |
| Q4 | Có khối "gộp nhiều trách nhiệm" (theo định nghĩa) không? | Có / Không |
| Q5 | Có bao nhiêu đơn vị tự viết? Có đơn vị nào được dùng lại (gọi ≥ 2 lần) hoặc nhận tham số không? | Số đơn vị; Có / Không |
| Q6 | **Phép thử dòng trống:** nếu thêm dòng trống giữa các khối, đánh giá của bạn có đổi không? | Nếu đổi → vấn đề thuộc B3, **không hạ B1** |

### Mức

**N/A (`NOT_APPLICABLE_BY_RUBRIC`)**
- **Chấm khi** đủ cả hai:
  - Bài có **không quá 15 dòng code** (theo định nghĩa "dòng code").
  - Bài **không có đoạn lặp** nào.
- **Không chấm khi:**
  - Bài ngắn (≤ 15 dòng code) nhưng có đoạn lặp → phải cho điểm.
  - Người chấm không chắc. N/A không có nghĩa "không chắc".
- **Bằng chứng:** không cần. Để trống ô mức.

**Mức 4**
- **Chấm khi** đủ cả bốn:
  - Bài có **ít nhất 2 đơn vị tự viết**.
  - Có **ít nhất 1 đơn vị được dùng lại** (gọi ≥ 2 lần) **hoặc nhận tham số**.
  - **Không có đoạn lặp** nào.
  - **Không có khối gộp nhiều trách nhiệm** nào.
- **Không chấm khi:**
  - Bài chỉ có `main` hoặc chỉ có một hàm.
  - Lý do chỉ là "không có lỗi". Không có lỗi là mức 3.
- **Bằng chứng:** không cần.

**Mức 3 — mốc mặc định**
- **Chấm khi** đủ cả ba:
  - **Không có đoạn lặp** nào.
  - **Không có khối gộp nhiều trách nhiệm** nào.
  - Mỗi đơn vị làm một việc.
- **Không hạ khỏi mức 3 chỉ vì:**
  - Bài không tách hàm, khi không có gì đáng tách.
  - Thiếu dòng trống, code "dính chùm" (dùng phép thử dòng trống → chuyển sang B3).
  - Code dài.
- **Bằng chứng:** không cần.

**Mức 2**
- **Chấm khi** có **một** trong các trường hợp:
  - (a) Có đoạn lặp **2 lần** và **gộp hợp lý được**.
  - (b) Có đoạn lặp (2 lần hoặc ≥ 3 lần) nhưng **không gộp hợp lý được** trong ngôn ngữ này. Trường hợp này **tối đa mức 2**, ghi lý do khó gộp.
  - (c) Tách đơn vị chưa nhất quán, và chỉ ra được chỗ đó.
- **Không chấm khi:** lý do chỉ là dòng trống hoặc khoảng trắng (→ B3).
- **Bằng chứng: bắt buộc.** Ghi dòng của từng bản lặp, hoặc chỗ tách chưa nhất quán.

**Mức 1**
- **Chấm khi** có **một** trong các trường hợp:
  - (a) Có đoạn lặp **≥ 3 lần** và **gộp hợp lý được**.
  - (b) Có **khối gộp nhiều trách nhiệm**: đọc, xử lý, in đan xen nhau từng dòng.
- **Không chấm khi:** lý do chỉ là dòng trống hoặc khoảng trắng (→ B3).
- **Bằng chứng: bắt buộc.**

**Ví dụ neo** (hai người thống nhất ở vòng tập; tên bài là `sourceSubmissionId`):

| Ví dụ | Bài | Điểm neo cần thống nhất |
|---|---|---|
| Lặp 4 lần theo chất bài, gộp được bằng mảng → mức 1 | s394841154, s521878602 (CAL-A) | Trước đây lệch 2/1 vì "cùng khuôn khác ký tự" |
| Lặp giữa hai hàm find/insert | s097003483, s851709614 (CAL-B) | Đếm 2 lần → mức 2 |
| Ba khối hoán đổi trong Java, khó gộp → tối đa mức 2 | s571323675 (CAL-0) | Đoạn lặp không gộp hợp lý được |
| Ba lệnh đọc riêng lẻ không phải đoạn lặp | s159244497, s412320163 (CAL-A) | Không hạ |
| Hạ sai vì "dính chùm" | s699155531 (CAL-B), s970580468 (CAL-A) | Phép thử dòng trống → B3 |
| N/A | s735640040 (CAL-0) | — |

---

## B2. Đặt tên & độ rõ

### Phạm vi

**Chấm ở B2:**
- Tên có cho biết vai trò không.
- Tên có gây hiểu nhầm không.
- Biểu thức có hiểu được trong một lần đọc không.

**Không chấm ở B2:**
- Tên nằm trong template thi đấu (xem mục Template thi đấu).
- Kiểu chữ của tên (camelCase, snake_case, PascalCase) → chấm ở B3.
- Cấu trúc, trùng lặp → chấm ở B1.
- Đúng/sai, hiệu năng → không chấm.

**Lưu ý:**
- **Luôn phải cho điểm.** N/A ở B2 là lỗi chấm.
- Bài không biên dịch được vẫn chấm. Bỏ qua lỗi cú pháp.
- **Bắt buộc mở đề** trước khi trừ điểm tên ngắn. Tên trùng ký hiệu của đề thì không bị trừ.
- Chữ trong chú thích bị lỗi mã hóa ("?" liên tiếp) → bỏ qua, ghi vào `questionsAsked`.

### Định nghĩa

| Thuật ngữ | Nghĩa |
|---|---|
| **Tên ở chỗ quan trọng** | Chỉ xét phần code người viết, không xét template. Tên của: dữ liệu đầu vào chính, kết quả, cấu trúc lưu trữ (mảng, danh sách, bảng băm), hàm tự viết, hằng tự định nghĩa, biến điều khiển luồng (cờ, biến dừng) |
| **Biến đếm** | Biến chỉ dùng làm chỉ số hoặc đếm vòng lặp trong phạm vi vòng lặp đó. `i`, `j`, `k` **kể cả lồng nhau** là hợp lệ. Biến tên `j` nhưng giữ giá trị input hoặc quyết định dừng thì **không** phải biến đếm |
| **Lấy từ đề** | Tên trùng ký hiệu đề dùng (`n`, `q`, `R`, `S`, `T`, `x`, `a`, `b`…) và dùng đúng vai trò đề nêu. Mở đề để kiểm — xem bảng tra ở cuối |
| **Không mang thông tin** | Người đọc **không đoán được vai trò** từ tên và ngữ cảnh, gồm: một chữ cái không phải biến đếm và không lấy từ đề; viết tắt không đoán được (`fc`, `sc`, `ddd`, `my`); tên chỉ nói kiểu dữ liệu (`arr`, `list`, `str`, `data`, `temp`, `tmp`, `L`); tên phiên âm hay ngôn ngữ khác mà không đoán được nghĩa |
| **Gây hiểu nhầm** | (a) Trùng tên hàm, lớp, kiểu hoặc gần trùng từ khóa có sẵn của ngôn ngữ (`max`, `min`, `list`, `str`, `sum` trong Python; `getchar` tự viết trong C; biến tên `Math`, `Enum` trong Java); (b) viết tắt trùng một nghĩa phổ biến khác (`ip` cho "là số nguyên tố"); (c) tên nói vai trò khác hẳn vai trò thật (`_temp` giữ toàn bộ dữ liệu chính) |
| **Biểu thức khó đọc** | Một dòng có ≥ 3 phép toán lồng nhau mà không đặt biến trung gian, hoặc dùng mẹo bit/toán mà không có tên hay chú thích giải thích |

### Câu hỏi kiểm tra — trả lời theo thứ tự

| # | Câu hỏi | Trả lời |
|---|---|---|
| Q1 | Liệt kê các tên ở chỗ quan trọng | Màn chấm gợi ý danh sách tên trích từ code; bỏ chọn tên không quan trọng |
| Q2 | Gắn nhãn từng tên: *biến đếm* / *lấy từ đề* / *rõ vai trò* / *không mang thông tin* / *gây hiểu nhầm* | Theo định nghĩa |
| Q3 | Có biểu thức khó đọc không? Ghi dòng | Có / Không |

### Mức

Các mức dưới đây đếm trên **danh sách tên ở chỗ quan trọng** (Q1).

**Mức 4**
- **Chấm khi** đủ cả bốn:
  - **Không có tên nào** *không mang thông tin*.
  - **Không có tên nào** *gây hiểu nhầm*.
  - **Không có biểu thức khó đọc** nào.
  - Có **ít nhất 1 tên nói được ý nghĩa nghiệp vụ**, không chỉ vai trò kỹ thuật (ví dụ `maxProfit`, `isPrime`, `missingCards`).
- **Không chấm khi:** mọi tên chỉ "hợp lệ" vì là biến đếm hoặc lấy từ đề → mức 3.
- **Bằng chứng:** không cần.

**Mức 3 — mốc mặc định**
- **Chấm khi** đủ cả ba:
  - **Không có tên nào** *không mang thông tin*.
  - **Không có tên nào** *gây hiểu nhầm*.
  - **Không có biểu thức khó đọc** nào.
- **Không hạ khỏi mức 3 chỉ vì:** tên ngắn thuộc nhãn *biến đếm* hoặc *lấy từ đề*.
- **Bằng chứng:** không cần.

**Mức 2**
- **Chấm khi** có **một** trong các trường hợp:
  - (a) Có tên *không mang thông tin*, nhưng **không quá một nửa** số tên ở chỗ quan trọng, và **không có tên gây hiểu nhầm**.
  - (b) Có **biểu thức khó đọc**.
- **Không chấm khi:** lý do là kiểu chữ sai quy ước (→ B3).
- **Bằng chứng: bắt buộc.** Ghi dòng khai báo hoặc dòng dùng các tên đó, hoặc dòng có biểu thức khó đọc.

**Mức 1**
- **Chấm khi** có **một** trong các trường hợp:
  - (a) **Hơn một nửa** số tên ở chỗ quan trọng là *không mang thông tin*.
  - (b) Có **ít nhất 1 tên gây hiểu nhầm**.
- **Không chấm khi:** lý do là kiểu chữ sai quy ước (→ B3).
- **Bằng chứng: bắt buộc.**

**Ví dụ neo:**

| Ví dụ | Bài | Điểm neo cần thống nhất |
|---|---|---|
| Tên lấy từ đề, không trừ | s951224613 (`n`, `R` của p02258), s743229286 (`n`, `x` của p02412) | Trước đây Hậu trừ |
| `i`, `j`, `k` lồng nhau hợp lệ | s743229286 | — |
| Gây hiểu nhầm | s793802691 (`ip`), s097003483 (`getchar`), s678888298 (`Enum`) | → mức 1 |
| Một tên không mang thông tin trong vài tên | s070683275 (`a`), s737733022 (`t`) | → mức 2 |
| Phần lớn tên không mang thông tin | s622263223 (`b`, `s`, `r` — kiểm `r` với đề) | → mức 1 nếu hơn một nửa, mức 2 nếu không quá một nửa |

---

## B3. Trình bày & tài liệu

### Phạm vi

**Chấm ở B3:**
- Thụt lề, dòng trống, khoảng trắng, vị trí ngoặc.
- Kiểu chữ của tên theo quy ước ngôn ngữ.
- Magic number.
- Code chết, code bị chú thích lại, chú thích.

**Không chấm ở B3:**
- Mọi dòng thuộc template thi đấu (xem mục Template thi đấu).
- Ý nghĩa của tên → chấm ở B2.
- Code lặp → chấm ở B1.
- Đúng/sai, hiệu năng → không chấm.

**Lưu ý:**
- **Luôn phải cho điểm.** N/A ở B3 là lỗi chấm.
- Bài không biên dịch được vẫn chấm. **Lỗi cú pháp** (kể cả tên lớp không hợp lệ làm bài không biên dịch) **không** tính vào B3.
- Chấm theo ngôn ngữ và phiên bản thực tế (gồm Python 2). Không trừ điểm vì người chấm không quen cú pháp.
- **"?" liên tiếp thay cho chữ không phải Latin** là lỗi mã hóa của dữ liệu → bỏ qua, ghi vào `questionsAsked`.

### Định nghĩa

| Thuật ngữ | Tính | Không tính |
|---|---|---|
| **Code chết** | Biến, hằng, `#define`, hàm khai báo mà không dùng; lệnh không bao giờ chạy tới (sau `return`, sau vòng lặp vô hạn không có `break`) | `#include`/`import` thừa; template thi đấu (xem mục Template thi đấu) dù không dùng hết |
| **Code bị chú thích lại** | Dòng code hợp lệ bị biến thành chú thích, kể cả `printf`/`print`/`System.out` debug | Chú thích bằng lời; chú thích TODO |
| **Một chỗ** | Một khối liên tục, hoặc một dòng rời. Hai đoạn chỉ cách nhau bởi dòng trống hoặc dòng chú thích bằng lời vẫn là **một chỗ** | Hai đoạn có dòng code đang chạy xen giữa thì là **hai chỗ** |
| **Magic number** | Hằng số ảnh hưởng logic chính, không có tên, **không suy ra được từ đề** | Hằng hoặc tên lệnh lấy từ đề; giới hạn, kích thước mảng, giá trị chặn suy ra từ ràng buộc đề; 0, 1, 2 (chỉ số, bước nhảy, khởi tạo, số nguyên tố đầu tiên); 26 (số chữ cái), 128/256 (bảng mã ký tự), 10 (cơ số) |
| **Đọc sai cấp khối** | Lệnh trông như ngoài `if`/vòng lặp nhưng thực ra ở trong, hoặc ngược lại; dấu đóng khối lệch khiến không biết khối nào kết thúc | Thụt lệch nhưng vẫn nhìn ra đúng cấp khối |
| **Không thụt lề** | Mọi dòng thân khối lồng nhau nằm cùng cột với dòng mở khối | — |

### Quy ước kiểu chữ theo ngôn ngữ

| Ngôn ngữ | Biến, hàm/method | Lớp | Hằng | Ghi chú |
|---|---|---|---|---|
| Java | camelCase | PascalCase | UPPER_SNAKE | Biến hoặc method viết flatcase (`sortnum`) hay PascalCase (`Math`) là sai quy ước |
| Python | snake_case | PascalCase | UPPER_SNAKE | `if`/`for` một dòng hợp lệ; tên một từ chữ thường đều hợp lệ |
| C/C++ | **Không bắt buộc kiểu nào** | — | `#define` thường UPPER | **Chỉ xét nhất quán trong tệp.** Không bắt camelCase hay snake_case |

### Câu hỏi kiểm tra — đánh dấu mọi mục gặp phải, ghi dòng cho từng mục

| Mục | Nhóm |
|---|---|
| M1. Không thụt lề (theo định nghĩa) ở **hầu hết** khối lồng nhau | Hệ thống |
| M2. Code chết hoặc code bị chú thích lại ở **≥ 2 chỗ** | Hệ thống |
| M3. Thụt lề sai ở một số chỗ làm **đọc sai cấp khối** | Cục bộ |
| M4. Code chết hoặc code bị chú thích lại ở **1 chỗ** | Cục bộ |
| M5. **≥ 2** magic number khác nhau ở chỗ quan trọng | Cục bộ |
| M6. Kiểu chữ của tên **không nhất quán** trong tệp, hoặc sai quy ước ngôn ngữ (bảng trên) | Cục bộ |
| M7. Thiếu dòng trống đến mức **khó nhận ra các khối** | Cục bộ |
| M8. Thụt lề lệch hoặc khác quy ước phổ biến nhưng nhất quán, **không** đọc sai cấp khối | Chỉ ngăn mức 4 |
| M9. Thiếu dòng trống nhẹ; khoảng trắng quanh toán tử không đều; ngoặc đặt sát; nhiều lệnh trên một dòng | Chỉ ngăn mức 4 |
| M10. Đúng 1 magic number | Chỉ ngăn mức 4 |
| M11. Chú thích thừa (TODO, lặp lại code) | Chỉ ngăn mức 4 |

### Mức

**Mức 4**
- **Chấm khi** đủ cả ba:
  - **Không gặp mục nào** trong danh sách M1–M11.
  - Kiểu chữ của tên nhất quán và đúng quy ước ngôn ngữ ở mọi chỗ.
  - Chú thích (nếu có) đặt đúng chỗ.
- **Lưu ý:** thiếu chú thích **không đủ** để lên mức 4, nhưng cũng không loại mức 4.
- **Bằng chứng:** không cần.

**Mức 3 — mốc mặc định**
- **Chấm khi** có **một** trong các trường hợp:
  - Chỉ gặp các mục nhẹ M8–M11: thụt lệch nhưng nhất quán và đọc đúng cấp khối; thiếu dòng trống nhẹ, khoảng trắng không đều, ngoặc đặt sát, nhiều lệnh trên một dòng; đúng 1 magic number; chú thích thừa.
  - Không gặp mục nào nhưng chưa đủ điều kiện mức 4.
- **Không hạ khỏi mức 3 chỉ vì:**
  - Thiếu chú thích.
  - Thụt lệch mà vẫn đọc đúng cấp khối.
  - Lỗi mã hóa ("?" liên tiếp).
- **Bằng chứng:** không cần.

**Mức 2**
- **Chấm khi** gặp **ít nhất một** vấn đề cục bộ (M3–M7) và **không có** vấn đề hệ thống:
  - M3: thụt lề sai ở một số chỗ làm đọc sai cấp khối.
  - M4: code chết hoặc code bị chú thích lại ở đúng 1 chỗ.
  - M5: từ 2 magic number khác nhau trở lên ở chỗ quan trọng.
  - M6: kiểu chữ của tên không nhất quán trong tệp, hoặc sai quy ước ngôn ngữ.
  - M7: thiếu dòng trống đến mức khó nhận ra các khối.
- **Không chấm khi:** lý do là tên không mang thông tin (→ B2) hoặc code lặp (→ B1).
- **Bằng chứng: bắt buộc.** Ghi dòng của từng mục.

**Mức 1**
- **Chấm khi** gặp **ít nhất một** vấn đề hệ thống:
  - M1: không thụt lề ở hầu hết các khối lồng nhau. "Không thụt lề nhưng vẫn đọc được" **vẫn là mức 1**.
  - M2: code chết hoặc code bị chú thích lại ở từ 2 chỗ trở lên.
- **Không chấm khi:** lý do là tên không mang thông tin (→ B2) hoặc code lặp (→ B1).
- **Bằng chứng: bắt buộc.**

**Ví dụ neo:**

| Ví dụ | Bài | Điểm neo cần thống nhất |
|---|---|---|
| M1 không thụt lề → mức 1 | s767321770, s950870413, s415731616 (CAL-B) | Trước đây lệch 2/1, 3/1 |
| M3 đọc sai cấp khối → mức 2 | s549543966, s875495182 (CAL-B) | — |
| M8 thụt lệch nhưng đọc đúng → mức 3 | s293943991 (CAL-B) | — |
| M2 code chết hoặc code bị chú thích lại ở ≥ 2 chỗ → mức 1 | s673451868 (CAL-A), cần kiểm lại số chỗ theo D10 | Trước đây lệch 4/1 |
| Không phải magic number | `j = 2` khi xét nguyên tố (s699155531); giới hạn theo đề (s820142468) | — |
| C++ không bắt camelCase | s243349107 (`binaryserch`) | Chỉ xét nhất quán |
| Lỗi mã hóa bỏ qua | s373603600, s521878602 (CAL-A) | — |
| M4 một khối code bị chú thích lại liên tục (kể cả cả một hàm) → 1 chỗ → mức 2 | — | D10 |

---

## Bảng tra ký hiệu đề (dùng cho B2) — **cần đối chiếu với `statements/` trước khi khóa**

| Đề | Tên (AOJ) | Ký hiệu trong đề [chưa xác minh] |
|---|---|---|
| p02257 | Prime Numbers | `N` |
| p02258 | Maximum Profit | `n`, `R`, `R_t`; R = dạng mảng của R_t trong code |
| p02268 | Search II (Binary Search) | `n`, `S`, `q`, `T`, `C` |
| p02269 | Dictionary | `n`, `str`, lệnh `insert`, `find` |
| p02393 | Sorting Three Numbers | Đề không đặt tên biến (three integers) |
| p02396 | Print Test Cases | `x`, `i` (Case i) |
| p02398 | How Many Divisors | `a`, `b`, `c` |
| p02401 | Simple Calculator | `a`, `op`, `b` |
| p02408 | Finding Missing Cards | `n`, `S`, `H`, `C`, `D` |
| p02412 | How many ways? | `n`, `x` |
| p02417 | Counting Characters | — |
| p02418 | Ring | `s`, `p` |
| Đề Codeforces (open-r1) | — | Màn chấm hiển thị đề; người chấm tra trực tiếp |

---

## Thay đổi so với v1.2

| # | Thay đổi | Lỗ hổng xử lý (CAL-A, CAL-B) |
|---|---|---|
| 1 | Bỏ danh sách quy tắc chung; quy tắc nằm trong Phạm vi, Định nghĩa, phần "Không chấm khi" của từng mức | Quy tắc đặt ngoài bị bỏ sót (cả hai người) |
| 2 | B1: định nghĩa dòng code, đoạn lặp (gồm cùng khuôn khác tham số, ngưỡng ≥ 2 dòng), số lần lặp, gộp hợp lý, đơn vị, gộp nhiều trách nhiệm | 1.3, 1.4, 1.5 |
| 3 | B1: N/A = ≤ 15 dòng code **và** không lặp (bỏ phán đoán "ranh giới đáng tách") | 1.2 (CAL-B 27/40) — **đổi nghĩa N/A, ghi trong báo cáo** |
| 4 | B1, B2, B3: điều kiện **đủ** cho mức 4 viết dương tính | 1.6, 2.6, 3.6 (Khôi dùng mức 4 nhiều hơn hẳn) |
| 5 | B1: phép thử dòng trống thành câu hỏi Q6 bắt buộc | 1.1 |
| 6 | B2: định nghĩa tên quan trọng, biến đếm (gồm lồng nhau), lấy từ đề (bắt buộc mở đề, bảng tra), không mang thông tin, gây hiểu nhầm, biểu thức khó đọc; ngưỡng theo tỷ lệ tên không mang thông tin | 2.1–2.5, 2.7 |
| 7 | B3: danh sách M1–M11 chia ba nhóm; định nghĩa code chết (trừ template), code bị chú thích lại, magic number (danh sách không tính), đọc sai cấp khối, không thụt lề | 3.1–3.3, 3.5 |
| 8 | B3: quy ước kiểu chữ theo ngôn ngữ; C/C++ chỉ xét nhất quán | 3.4 |
| 9 | Lỗi mã hóa, lỗi cú pháp, template thi đấu (open-r1) | 3.7, 3.8, nguồn dữ liệu mới |
| 10 | Bản trình bày 07/11: điều kiện mức viết bằng lời, không dùng mã câu hỏi hay ký hiệu; Phạm vi chia dòng | Người chấm phải tra lại Q2, Q3, K, H khi chấm |

## Các điểm đã chốt (Hậu, 06/11/2026)

| # | Điểm | Đã chốt | Phương án đã loại |
|---|---|---|---|
| D1 | N/A B1 | ≤ 15 dòng code (**không** tính dòng trống, dòng chỉ có ngoặc, include/import, chú thích, template) và không lặp | Giữ "không có ranh giới đáng tách": khó định nghĩa "ranh giới" |
| D2 | Ngưỡng B2 | K > N/2 → 1; 1 ≤ K ≤ N/2 → 2 (K = số tên không mang thông tin, N = số tên ở chỗ quan trọng) | ≥ 3 tên → 1 |
| D3 | Code chết | 1 chỗ → 2; ≥ 2 chỗ → 1 | Bất kỳ → 1 (v1.2) |
| D6 | Template thi đấu | Không đếm dòng ở B1, không tính code chết ở B3 (v1.3; v1.4 mở rộng ở D9) | Tính như code thường |
| D7 | Gây hiểu nhầm | → mức 1 | → mức 2 |
| D8 | Biểu thức khó đọc | Giữ trong B2 (→ mức 2) | Bỏ khỏi B2 |
| D5 | Số mức | Giữ 4 | Gộp 3 |

## Các điểm đã chốt cho v1.4 (Hậu, 14–15/11/2026)

| # | Điểm | Đã chốt | Phương án đã loại |
|---|---|---|---|
| D9 | Phạm vi template | Không chấm template ở cả B1, B2, B3; định nghĩa theo phép thử "không phụ thuộc đề"; người chấm tự xác nhận vùng template | B: chấm template như code thường. C: giữ D6 (chỉ B1, B3) |
| D10 | Một chỗ code chết | Dòng trống hoặc chú thích bằng lời xen giữa không tách chỗ; có dòng code đang chạy xen giữa thì tách | Đếm theo từng dòng hoặc từng đoạn liền kề tuyệt đối |

## Thay đổi so với v1.3

| # | Thay đổi | Lý do (CAL-0-v2) |
|---|---|---|
| 1 | Thêm mục Template thi đấu dùng chung; B1, B2, B3 dẫn chiếu tới mục này | Người chấm không phân biệt template với code người viết; bài Java có lớp đọc nhanh lệch 1/1/1 với 3/3/4 |
| 2 | B2 không xét tên trong template | Tên trong lớp đọc nhanh (`Scanner`, `nextInt`) bị chấm gây hiểu nhầm ở một người, không ở người kia |
| 3 | Định nghĩa "một chỗ" thêm trường hợp dòng trống, chú thích xen giữa | Lệch M2/M4 ở 2 bài |
