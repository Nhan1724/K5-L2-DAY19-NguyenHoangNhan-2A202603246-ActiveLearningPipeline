# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (YOLO26 nano, trọng số COCO), dùng cho baseline và mọi vòng. Cấu hình train giống nhau ở cả ba vòng: 50 epoch, imgsz 640, batch 8, `freeze=23`, AdamW, lr0 0,001, seed 19.
- **Số ảnh test và số box theo từng lớp:** 30 ảnh từ ba đoạn ghi R04, R05, R06 (10 ảnh mỗi đoạn), tổng 105 box: `car` 84, `truck` 11, `pedestrian` 10. Có 3 ảnh được duyệt với 0 box. SHA-256 của test khớp ở mọi vòng (`4379b81a...`). Bộ test được chốt ở commit "Chot bo test" (`8b55336`), trước mọi kết quả baseline và train.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** tôi giữ nguyên danh sách do `python tools/al.py init --seed 42` gợi ý, không sửa tay. Thuật toán chọn xen kẽ giữa các đoạn ghi nên vòng 0 gồm 3 ảnh mỗi đoạn ở R01, R02, R03, R07, R08, R09 và 2 ảnh ở R10, hai ảnh cùng đoạn cách nhau ít nhất 3 giây. Tôi chọn cách này để tập train đầu có nhiều bối cảnh khác nhau thay vì dồn vào vài đoạn lớn. Hệ quả cần ghi nhận: ba đoạn nhỏ R02, R09, R10 chỉ chiếm 18/258 ảnh (khoảng 7%) trong pool nhưng chiếm 8/20 ảnh (40%) ở vòng 0. Nhãn vòng 0 gồm 33 `car`, 9 `truck`, 7 `pedestrian`, trong đó 4/20 ảnh có 0 box.
- **Quy ước tôi tự thêm khi gán nhãn:** tôi làm theo `docs/GUIDELINE.md`, không đặt thêm quy ước riêng. Các quy tắc đã áp dụng trong thực tế gồm: (1) bỏ mọi vật có box cao dưới 16 px; lần import test đầu tiên bị công cụ từ chối khoảng 55 box thấp hơn ngưỡng, tôi đã xóa các box đó rồi import lại; (2) không gán xe buýt, ví dụ `d19_084.jpg` có hai xe buýt và tôi không gán; (3) ảnh không có vật đạt tiêu chí được duyệt với 0 box, ví dụ `d19_057.jpg` và `d19_061.jpg` ở vòng 2.

## 2. Kết quả từng phase

Bảng sinh bởi `python tools/al.py summary` (`results/summary.md`), đo trên cùng bộ test 30 ảnh:

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.641 | 0.806 | 0.752 | 0.778 | 0.832 | 0.296 | 0.794 |
| round0 | 20 | 0.621 | 0.826 | 0.724 | 0.772 | 0.822 | 0.420 | 0.620 |
| round1 | 35 | 0.643 | 0.833 | 0.762 | 0.796 | 0.841 | 0.422 | 0.665 |
| round2 | 50 | 0.621 | 0.804 | 0.781 | 0.792 | 0.841 | 0.331 | 0.692 |

Số TP / FP / FN theo lớp (lấy từ `metrics.json` của từng phase, số box test: car 84, truck 11, pedestrian 10):

| Model | car TP/FP/FN | truck TP/FP/FN | pedestrian TP/FP/FN |
|---|---|---|---|
| baseline | 66 / 9 / 18 | 6 / 9 / 5 | 7 / 1 / 3 |
| round0 | 71 / 14 / 13 | 3 / 2 / 8 | 2 / 0 / 8 |
| round1 | 72 / 15 / 12 | 4 / 1 / 7 | 4 / 0 / 6 |
| round2 | 72 / 18 / 12 | 4 / 1 / 7 | 6 / 1 / 4 |

Nhận xét ngắn: mAP50 gần như đi ngang, từ 0,641 (baseline) xuống 0,621 (round0), lên 0,643 (round1) rồi xuống 0,621 (round2). Điểm tốt nhất là round1, nhưng chênh lệch giữa các phase chỉ khoảng 0,02. Recall tăng đều ở ba vòng cuối (0,724 → 0,762 → 0,781) còn precision giảm ở round2 (0,833 → 0,804) vì `car` có thêm FP (15 → 18).

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 49 / 14 / 2 / 8 / 6 | `d19_025` (độ bất định 0,934), `d19_271` (0,872), `d19_085` (0,871), `d19_086` (0,867). `d19_025` chụp ngược sáng, có pickup và một xe chở thiết bị đứng cạnh nhau nên dễ lẫn `car`/`truck`/rơ-moóc. `d19_085` là ngã tư đông, nhiều xe nhỏ ở xa và một người cạnh cột đèn nên nhiều box có độ tin cậy gần 0,5. |
| round2 | 15 / 15 | 29 / 1 / 0 / 5 / 7 | `d19_207` (0,847), `d19_263` (0,661), `d19_230` (0,614). `d19_207` chụp lúc hoàng hôn, xe rất nhỏ và xa. `d19_057` và `d19_061` được chọn với 0 box gợi ý (điểm 0,5 cho ảnh không có box); đây là cảnh đường vắng chỉ có xe rất nhỏ ở xa, tôi duyệt cả hai với 0 box. |

Ghi chú về việc soát nhãn gợi ý:

- Vòng 1: nhãn gợi ý có 64 `car`, 6 `truck`, 1 `pedestrian`; sau khi soát còn 63 `car`, 7 `truck`, 3 `pedestrian`. Phần thêm 8 box chủ yếu là vật model bỏ sót, nên số người đi bộ tăng từ 1 lên 3.
- Vòng 2: nhãn gợi ý có 34 `car`, 2 `pedestrian`, 1 `truck`; sau khi soát còn 30 `car`, 5 `pedestrian` và 0 `truck`. Số người đi bộ tăng từ 2 lên 5 và 7 box bị xóa. Vì vậy tập train vòng 2 không có thêm mẫu `truck` nào.
- Cả hai vòng đều duyệt đủ danh sách model chọn (15/15), không dùng `--partial`.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (AP50 theo lớp, round2 so với baseline): `car` 0,841 so với 0,832 (+0,009), `truck` 0,331 so với 0,296 (+0,035), `pedestrian` 0,692 so với 0,794 (-0,102); mAP50 là 0,621 so với 0,641 (-0,020). Model sau 50 ảnh train chưa vượt baseline về mAP50, nhưng khác baseline ở chỗ đã học đúng quy ước gán nhãn của bài (ví dụ không coi xe buýt là xe cần gán): FP của `truck` giảm từ 9 xuống 1 và F1 tăng từ 0,778 lên 0,792.

- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao:** `truck` cải thiện nhiều nhất so với baseline (đỉnh 0,422 ở round1, +0,126), vì baseline COCO nhầm nhiều (9 FP trên 11 box) và việc fine-tune theo quy ước của bài loại được phần lớn FP đó. Tuy vậy `truck` giảm lại ở round2 (0,422 → 0,331) vì tập train vòng 2 có 0 box `truck` (tổng `truck` trong train chỉ là 16 box: 9 + 7 + 0). Lớp kém nhất là `pedestrian` so với baseline (-0,102): baseline COCO vốn đã có lớp `person` mạnh, còn tập train của tôi chỉ có 15 box người (7 + 3 + 5) và tôi đóng băng phần lớn mạng (`freeze=23`), nên model chưa kịp học thêm. Với 10 box người trong test, mỗi box bỏ sót làm recall giảm 10%, nên chênh lệch này cũng có thể chỉ là nhiễu mẫu nhỏ. `car` gần như không đổi vì đã có đủ dữ liệu (126 box train) và baseline cũng tốt sẵn.

- **Lỗi theo ID ảnh** (tra từ `results/round2/test_predictions.csv`, đối chiếu với `labels/test.xml`):
  - *Bỏ sót, `d19_266.jpg`:* model không phát hiện hai người đi bộ (cao khoảng 45 px và 22 px) trong cụm người và xe đỗ sát nhau ở cuối đường, và còn dự đoán một xe là `pedestrian` với độ tin cậy 0,50. Giả thuyết: vật nhỏ, dính nhau và bị che một phần, trong khi tập train chỉ có 15 box người nên model chưa phân biệt được người với xe ở kích thước nhỏ.
  - *Bỏ sót nhưng do nhãn test, `d19_220.jpg`:* box test của xe pickup rộng 192 px vì bao luôn cả rơ-moóc phía sau, còn model chỉ dự đoán riêng pickup (độ tin cậy 0,90) nên IoU dưới 0,5 và bị tính vừa là bỏ sót vừa là nhận nhầm. Theo GUIDELINE, xe kéo rơ-moóc chỉ được gán box cho xe kéo, nên đây là lỗi nhãn test của tôi chứ không phải lỗi của model. Tôi phát hiện sau khi đã có kết quả nên giữ nguyên test đã chốt và ghi lại ở đây.
  - *Nhận nhầm, `d19_084.jpg`:* hai xe buýt bị dự đoán là `car` (độ tin cậy 0,52 và 0,51, box cao 115 px và 161 px). Theo GUIDELINE xe buýt bị bỏ nên đây là FP. Giả thuyết: tập train không có mẫu xe buýt làm ví dụ âm, và hình khối xe buýt lớn trông giống xe con khi nhìn từ phía sau.
  - *Nhận nhầm lớp, `d19_272.jpg`:* ba box `truck` trong test được dự đoán đúng vị trí nhưng sai lớp thành `car` (độ tin cậy 0,84, 0,62, 0,50; IoU từ 0,70 đến 0,92). Cùng kiểu lỗi ở `d19_070`, `d19_214`, `d19_280`. Giả thuyết: `truck` có rất ít mẫu train nên model nghiêng về lớp `car` đông hơn; ở round2 có 6 trong 7 FN của `truck` là kiểu nhầm lớp này (box đúng chỗ nhưng nhãn sai), nghĩa là vấn đề nằm ở phân loại chứ không phải ở khả năng tìm thấy xe.

- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0:** vòng 0 (danh sách `init`) trải đều theo đoạn ghi nhưng chọn ngẫu nhiên trong từng đoạn, nên có 4/20 ảnh không có box và trung bình khoảng 2,5 box mỗi ảnh. Vòng 1 do model chọn thì không có ảnh trống và trung bình khoảng 4,9 box mỗi ảnh, tức là nghiêng hẳn về cảnh đông xe và nhiều vật nhỏ, ngược sáng hoặc có người. Về phân bố đoạn ghi, model chọn dồn vào R07, R08, R03 (11/15 ảnh ở vòng 1; 10/15 ảnh ở vòng 2 chỉ từ R08 và R03) và không chọn ảnh R02. Độ bất định cao nhất cũng giảm dần qua các vòng (0,934 ở vòng 0, 0,847 ở vòng 1, 0,627 ở vòng 2), tức là model ngày càng chắc hơn về phần còn lại của pool. Ở vòng 2, model còn chọn hai ảnh 0 box (`d19_057`, `d19_061`) vì quy tắc cho ảnh không có box điểm 0,5.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào:** test chỉ có 11 box `truck` và 10 box `pedestrian`, nên một box đúng hay sai làm AP50 và recall của lớp đó đổi rất nhiều (mỗi box khoảng 9–10% recall). Chênh lệch mAP50 giữa các phase chỉ khoảng 0,02, tương đương một hai box, nên tôi không kết luận được vòng nào thật sự tốt hơn vòng nào, chỉ có thể nói xu hướng quan sát được. Tôi chỉ chạy một seed (19) và không có khoảng tin cậy. Test lấy từ ba đoạn ghi (R04 đến R06) không có trong pool nên điểm đo còn phản ánh cả sự khác biệt giữa các đoạn ghi. Ngoài ra không có nhóm đối chứng chọn ảnh ngẫu nhiên với cùng số ảnh, nên kết quả không chứng minh được active learning tốt hơn chọn ngẫu nhiên. Cuối cùng, một box test (`d19_220`, bao cả rơ-moóc) có thể làm AP50 `car` thấp hơn thực tế, và tôi không được sửa vì test đã khóa.

- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ:** tôi dừng sau vòng 2 (50 ảnh train: 20 + 15 + 15) vì vòng 3 là tự chọn và không cộng điểm, và tôi ưu tiên hoàn thiện báo cáo. Nếu có thêm hai giờ, tôi sẽ: 
(1) thử vòng 3 trên danh sách 15 ảnh model đã chọn (8 ảnh trong đó thuộc đoạn R01, đoạn mà hai vòng trước ít được chọn); 
(2) bổ sung ảnh có `truck` vì vòng 2 không thêm mẫu `truck` nào và `truck` là lớp giảm nhiều nhất; (3) chạy đối chứng chọn 15 ảnh ngẫu nhiên mỗi vòng với cùng cấu hình và nhiều seed để so sánh công bằng với active learning.
