# tellprice-lab

Mô hình exact (phân số `Fraction`, không Monte Carlo, thư viện chuẩn
thuần) về câu hỏi: **khi một hãng biết cầu hơn đối thủ, giá của nó rò
thông tin — vậy dấu vết thông tin trong giá đối thủ có phải bằng chứng
thông đồng thuật toán không?**

Lấy cảm hứng từ abstract của *A Tell Is Not a Cartel: When Informative
Prices Look Like Algorithmic Collusion* (Rohan Pandey, Shree Murthy,
arXiv:2612.37828, nộp 22/12/2026). Lab này chỉ đọc abstract, **không tái
lập** thí nghiệm deep RL thời gian liên tục của tác giả (khẳng định của
tác giả: giá cạnh tranh truyền tối đa 1/5 dịch chuyển cầu, giá độc quyền
chung truyền ít nhất gấp đôi; bản sao zero-patience không thể thông đồng
vẫn cho thông tin trong giá hãng không biết 0,78 so 0,45 nats của bản
kiên nhẫn, thiệt hại khi xáo trộn tín hiệu tương tự, lợi nhuận dưới mức
cạnh tranh; đổi chỉ giá đối thủ nhìn thấy làm chỉ số thông đồng lệch
khoảng 0,02 trở xuống; lợi thế thông tin một phía rơi 0,29 xuống 0,04
trên seed mới). Mọi số dưới đây là của mô hình tự hình thức hoá trong
repo này.

## Mô hình

- Trạng thái cầu `θ ∈ {0, d}`, prior `μ` (mặc định 1/2). Giá trên lưới
  bước `h` (mặc định 1/4). Trọng số logit hữu tỉ theo xây dựng:
  `w_i = a·r^θ·s^k` tại bước giá `k` (`s < 1` là hệ số suy giảm mỗi
  bước, đóng vai `exp(-αh)`), lựa chọn ngoài trọng số `w0`. Thị phần
  `w_i/(w0+w1+w2)`, lợi nhuận `(p_i − c)·thị phần`. Mặc định
  `a=2, r=2, s=5/6, h=1/4, w0=1, c=0`.
- Bốn chế độ: `comp` (cả hai biết θ, Nash từng trạng thái, chuẩn hoá
  Nash giá thấp nhất), `mono` (tối đa lợi nhuận chung), `bayes` (đồng
  thời: hãng 1 biết θ, hãng 2 một giá duy nhất), `myopic` (lặp lại
  zero-patience: hãng 2 đáp ứng hậu nghiệm từ giá hãng 1 đã thấy, hãng 1
  đáp ứng giá hiện tại của hãng 2 mà bỏ qua hiệu ứng dạy đối thủ —
  **không thể thông đồng theo cấu trúc**), `signaling` (hãng 1 kiên nhẫn
  chọn chiến lược lường trước đáp ứng hậu nghiệm của hãng 2; census PBE
  chiến lược thuần, đáp ứng ngoài đường cân bằng là best-response dưới
  một niềm tin nào đó, chọn để răn đe lệch hướng).
- Chỉ số thông đồng `(π_chung − π_comp)/(π_mono − π_comp)` kỳ vọng theo
  prior. Thông tin đo bằng xác suất đoán đúng θ exact, kèm MI float
  (nats, chỗ duy nhất dùng log).

## Phát hiện chính (benchmark 10 bảng, ~14 giây)

- **Truyền giá (pass-through)**: dịch cầu `d=1/2/3`, giá cạnh tranh đi
  7/4→2, 7/4→9/4, 7/4→9/4 (PT 1/4, 1/2, 1/2) trong khi độc quyền chung
  đi 9/4→11/4, 9/4→13/4, 9/4→4 (PT 1/2, 1, 7/4): tỉ lệ mono/comp đúng
  2, 2, 7/2 — cùng chiều khẳng định abstract, ở lưới rời rạc này.
- **Myopic rò tối đa mà index = 0 exact**: cân bằng zero-patience tách
  biệt trùng đúng Nash cạnh tranh từng trạng thái, nên giá hãng không
  biết đoán đúng θ với xác suất 1 (MI = ln 2 ≈ 0,6931 nats, mức tối đa)
  trong khi chỉ số thông đồng đúng 0 và lợi nhuận bằng cạnh tranh.
  Xáo trộn tín hiệu vẫn làm hãng 2 thiệt thật (swap loss 0,0055/0,0236/
  0,0349 theo d=1/2/3; placebo về prior thiệt ít hơn 0,0009–0,0044) —
  cả hai dấu vết "có tín hiệu" của abstract đều xuất hiện ở đối chứng
  không-thể-thông-đồng.
- **Kiên nhẫn thì giấu, thiển cận thì rò**: ở d=1, mọi PBE của hãng kiên
  nhẫn đều pooling (MI của giá hãng 2 = 0) so myopic MI tối đa; d=2/3
  PBE gồm cả pooling lẫn separating. PBE separating d=2 có index
  0,4137–0,6883 nhưng hãng **không biết** ăn nhiều hơn hãng biết
  (π2 0,7319–0,7824 so π1 0,6351–0,6574): rò thông tin chuyển lợi nhuận
  sang đối thủ, không phải về kẻ ra tín hiệu.
- **Census kiểm định ngây thơ kết tội oan**: 72 thị trường (a, r, w0, c,
  d biến thiên, lưới h=1/2), 90 cân bằng myopic. Quy tắc "giá hãng 2 có
  thông tin ⇒ ra tín hiệu" kết tội 54/90; "index > 1/10", "pass-through
  hãng 1 > cạnh tranh", "lợi nhuận chung > cạnh tranh" mỗi quy tắc
  18/90 — tất cả oan theo cấu trúc. Index myopic trung bình 0,1200,
  tối đa 1,0000.
- **Index dương của myopic đến từ đa cân bằng Nash, không từ phối hợp**:
  khi Nash duy nhất ở cả hai trạng thái, index myopic = 0 exact ở mọi
  độ mịn lưới kiểm tra; index > 0 chỉ khi Nash đa trị và thị trường
  đáp xuống Nash giá cao (h=1, d=2: index 1,0000 — Nash giá cao trùng
  độc quyền chung; h=1/4, d=3: 0,2391). Lưới giá càng thô, "thông đồng
  giả" càng lớn.
- **Lợi thế thông tin một phía mong manh tới mức đổi dấu**: bayes d=2,
  prior 1/2: hãng biết ăn **ít hơn** hãng không biết (0,6368 so 0,6517,
  lợi thế −0,0149, index −0,1551); prior 1/4 hay 3/4 lợi thế lại dương
  (+0,0041/+0,0078), thêm chi phí c=1/2 cũng dương (+0,0094). Tín hiệu
  nhiễu ε≥1/5 giết tách biệt: hai loại tín hiệu pooling một giá, lợi
  thế đúng 0. Thông tin chia sẻ (comp, mỗi hãng 0,6561) thắng thông tin
  một phía cho chính hãng biết.
- **Đổi giá nhìn thấy, không đổi giao dịch**: giữ nguyên giao dịch
  myopic (index thật 0), nếu bộ kiểm định chỉ thấy giá hãng 2 bị thay
  bằng giá độc quyền thì index đọc ra 0,3934; thay bằng giá hoán đổi
  trạng thái thì −0,4187. Chỉ số đo trên giá quan sát được dao động
  ±0,4 trong khi thị trường không đổi gì.
- **Ngưỡng kiên nhẫn cho độc quyền thật**: grim-trigger δ* = 0,2669 /
  0,3964 / 0,4190 / 0,4080 theo θ=0/1/2/3 — thông đồng thật cần tương
  lai đủ nặng; dấu vết thông tin thì không cần chút kiên nhẫn nào.

## Chạy

```bash
python3 -m unittest discover -s tests   # 19 test
python3 benchmarks/run.py               # 10 bảng exact, ~14 giây
```

## Giới hạn

Chỉ đọc abstract; không tái lập deep RL/thời gian liên tục/số nats gốc.
Hai trạng thái cầu, giá lưới rời rạc, PBE chiến lược thuần với đáp ứng
ngoài đường cân bằng chọn để răn đe (không áp refinement kiểu
intuitive criterion), myopic là điểm cố định đáp ứng hậu nghiệm chứ
không phải quá trình học. MI là float; mọi đại lượng còn lại exact.

## English summary

Exact rational model of a discrete logit duopoly asking whether
informative prices imply algorithmic collusion. Zero-patience
(myopic) play leaks demand perfectly through the uninformed firm's
price (MI = ln 2) and loses profit under signal scrambling, yet its
collusion index is exactly 0 whenever the stage Nash is unique;
positive myopic indices come only from Nash multiplicity on coarse
price grids. Patient signalling equilibria pool (MI = 0) at small
demand shifts, and separating PBEs transfer profit to the uninformed
rival. The one-sided information advantage flips sign with the prior
and vanishes under signal noise. Inspired by arXiv:2612.37828
(abstract only; original RL experiments not reproduced).

## Giấy phép

MIT — xem `LICENSE`.
