HƯỚNG DẪN DEMO CHƯƠNG TRÌNH KHI CHẤM ĐỒ ÁN

Thời lượng đề xuất: khoảng 4 phút 40 giây, gồm cả thao tác và lời nói. Các mốc dưới đây là thời gian tích lũy từ lúc bắt đầu. Bạn nên tập trước một lượt vì tốc độ thao tác ảnh hưởng đến thời lượng.

Các chức năng cần mở trong phần demo chính:

1. Bảng số liệu Held-Out Test: chứng minh kết quả so sánh giữa các mô hình.
2. So sánh chuỗi lịch sử & Dự báo: minh họa kết quả bằng biểu đồ.
3. Mô phỏng & Suy luận từ mô hình đã lưu: chạy dự báo trực tiếp và đối chiếu thực tế. Đây là phần nên dành nhiều thời gian nhất.
5. Nghiên cứu cắt bỏ đặc trưng (Ablation): giải thích vai trò của dữ liệu đầu vào.
6. Phương pháp luận & Giới hạn: trình bày ngắn cách đánh giá và phạm vi ứng dụng.

Tab 4 và phần mở rộng P10–P90 có thể để dành khi giảng viên hỏi. Không cần mở lần lượt toàn bộ sáu tab trong phần trình bày chính.

CHUẨN BỊ TRƯỚC KHI BẮT ĐẦU

1. Giữ trang http://127.0.0.1:8501 đang mở, phóng to cửa sổ trình duyệt cho dễ quan sát.
2. Kiểm tra đầu trang đã hiện XGBoost và các chỉ số MAE, RMSE. Nếu giao diện báo lỗi kết nối, cần kiểm tra API trước khi demo.
3. Mở thử tab “2. So sánh chuỗi lịch sử & Dự báo”. Trong ô “Chọn các mô hình muốn so sánh trên đồ thị:”, chỉ giữ XGBoost và Persistence. Đặt “Số ngày hiển thị liên tiếp:” là 7 và “Điểm bắt đầu quan sát (giờ):” là 0. Tạm tắt dải bất định nếu đang bật để biểu đồ dễ đọc.
4. Mở thử tab “3. Mô phỏng & Suy luận từ mô hình đã lưu”. Đặt vị trí giờ mục tiêu là 240, số giờ lịch sử hiển thị là 24, mô hình suy luận là XGBoost. Bỏ chọn ô “Tiết lộ giá trị thực tế đo đạc tại giờ s (Reveal Ground Truth)”.
5. Quay về đầu trang và tab 1 để bắt đầu. Không cần chạy lại huấn luyện hoặc mở mã nguồn trong phần demo chính.

BƯỚC 1. GIỚI THIỆU TẠI ĐẦU TRANG — 0:00 ĐẾN 0:25

Thao tác:

Giữ màn hình ở phần tiêu đề và các chỉ số tổng quan.

Lời nói gợi ý:

“Em xin trình bày chương trình dự báo công suất tiêu thụ điện trung bình trong một giờ tiếp theo. Chương trình sử dụng dữ liệu lịch sử của một hộ gia đình tại Pháp từ kho UCI. Phiên bản đang demo chạy lại dữ liệu lịch sử để kiểm tra mô hình, chưa kết nối công tơ điện thời gian thực.”

BƯỚC 2. MỞ TAB 1 ĐỂ TRÌNH BÀY KẾT QUẢ — 0:25 ĐẾN 1:05

Thao tác:

1. Chọn “1. Bảng số liệu Held-Out Test”.
2. Chỉ vào dòng XGBoost trong bảng so sánh bảy mô hình.
3. Chỉ vào MAE, RMSE và số mẫu đánh giá. Có thể cuộn nhẹ xuống biểu đồ cột, không cần đọc từng dòng trong bảng.

Các số liệu cần nhớ:

- XGBoost: MAE 0,3242 kW; RMSE 0,4666 kW.
- Số mẫu đánh giá chung: 4.900 giờ.
- MAE giảm khoảng 16,70% so với Persistence và 36,42% so với Seasonal Naive.

Lời nói gợi ý:

“Em so sánh bảy mô hình trên cùng 4.900 giờ kiểm tra. XGBoost được chọn trước dựa trên MAE thấp nhất ở tập Validation. Trên tập Test, mô hình đạt MAE khoảng 0,324 kilowatt, giảm khoảng 16,7% so với cách lấy giá trị giờ trước làm dự báo. MAE càng thấp thì sai số tuyệt đối trung bình càng nhỏ.”

Điểm cần phân biệt: 16,7% là mức giảm MAE so với phương pháp cơ sở, không phải độ chính xác của mô hình. Cũng không chuyển MAE thành một tỷ lệ phần trăm chính xác.

BƯỚC 3. MỞ TAB 2 ĐỂ XEM ĐƯỜNG DỰ BÁO — 1:05 ĐẾN 1:45

Thao tác:

1. Chọn “2. So sánh chuỗi lịch sử & Dự báo”.
2. Kiểm tra đang chọn XGBoost và Persistence, khoảng hiển thị 7 ngày, điểm bắt đầu 0.
3. Cuộn đến đồ thị. Di chuột tại một thời điểm để hiện các giá trị thực tế và dự báo.
4. Chỉ vào một đoạn dự báo bám sát thực tế và một đỉnh tải có sai lệch. Không cần thay đổi nhiều khoảng thời gian trong lúc trình bày.

Lời nói gợi ý:

“Đường màu đỏ là công suất thực tế; các đường còn lại là dự báo. Em hiển thị XGBoost cùng phương pháp cơ sở để so sánh. Có những đoạn mô hình bám sát diễn biến tiêu thụ điện, nhưng ở các đỉnh tăng đột ngột vẫn có sai lệch. Chất lượng tổng thể được đánh giá bằng các chỉ số ở tab trước, không kết luận chỉ từ một đoạn biểu đồ.”

BƯỚC 4. MỞ TAB 3 VÀ CHẠY SUY LUẬN TRỰC TIẾP — 1:45 ĐẾN 3:30

Đây là phần demo trọng tâm. Bạn cần thực sự bấm nút chạy mô hình để giảng viên thấy chương trình hoạt động.

Thao tác lần lượt:

1. Chọn “3. Mô phỏng & Suy luận từ mô hình đã lưu”.
2. Ở ô “Chọn vị trí giờ mục tiêu s trong tập Test (0 đến 4899):”, nhập 240 và nhấn Enter nếu cần để áp dụng.
3. Kiểm tra giờ mục tiêu hiện là 2010-05-05 18:00:00. Đây là vị trí hàng dữ liệu, không phải số giờ muốn dự báo tiếp.
4. Giữ “Số giờ lịch sử hiển thị:” là 24. Chỉ vào đường lịch sử và mốc phát dự báo.
5. Cuộn xuống bảng dự báo của các mô hình. Ban đầu giữ ô tiết lộ thực tế ở trạng thái chưa chọn.

Lời nói ở đoạn này:

“Em chọn thời điểm 18 giờ ngày 5 tháng 5 năm 2010. Mô hình chỉ sử dụng thông tin trước 18 giờ để dự báo công suất trung bình trong khoảng 18 đến 19 giờ. Đồ thị đang hiển thị 24 giờ lịch sử để quan sát; việc đổi thanh trượt này chỉ thay đổi phần lịch sử hiển thị.”

6. Tích “Tiết lộ giá trị thực tế đo đạc tại giờ s (Reveal Ground Truth)” để hiện thực tế và bảng sai số.
7. Với gói dữ liệu hiện tại, thực tế xấp xỉ 0,7686 kW; dự báo XGBoost xấp xỉ 0,8855 kW; sai số tuyệt đối khoảng 0,1169 kW.

Lời nói:

“Khi mở giá trị thực tế để đối chiếu, tại giờ này XGBoost dự báo khoảng 0,8855 kilowatt, còn thực tế khoảng 0,7686 kilowatt. Sai số tuyệt đối của riêng giờ này khoảng 0,1169 kilowatt, khác với MAE là trung bình trên toàn bộ tập kiểm tra.”

8. Cuộn tiếp xuống mục “3. Dự báo trực tiếp qua FastAPI”.
9. Trong ô “Chọn mô hình để chạy suy luận trực tiếp:”, chọn XGBoost.
10. Bấm “Thực thi suy luận trực tiếp (Live Predict)”.
11. Chờ kết quả và chỉ vào dòng “Dự báo FastAPI”, độ lệch so với dự báo đã lưu và thông báo xanh “XÁC MINH THÀNH CÔNG”. Giá trị có thể khác rất nhỏ ở các chữ số cuối do làm tròn.

Lời nói:

“Nút này gửi yêu cầu từ Streamlit sang FastAPI. Backend tạo đặc trưng từ dữ liệu quá khứ và chạy mô hình đã huấn luyện, sau đó trả dự báo. Kết quả được đối chiếu với bảng đã lưu để kiểm tra sự nhất quán khi triển khai.”

12. Nếu còn thời gian trong bước này, đổi vị trí giờ mục tiêu sang 241, nhấn Enter rồi bấm Live Predict lại. Giờ mục tiêu chuyển sang 19:00; XGBoost dự báo khoảng 1,4108 kW và thực tế khoảng 1,3298 kW. Có thể bỏ thao tác này nếu sắp hết thời gian.

Lưu ý khi thao tác: Streamlit có thể chạy lại trang khi đổi lựa chọn. Kết quả của lần bấm nút trước có thể biến mất; sau khi đổi giờ hoặc mô hình, bấm Live Predict lại để hiện kết quả mới.

BƯỚC 5. MỞ TAB 5 ĐỂ GIẢI THÍCH ĐẶC TRƯNG — 3:30 ĐẾN 4:05

Thao tác:

1. Chọn “5. Nghiên cứu cắt bỏ đặc trưng (Ablation)”.
2. So sánh hai dòng “1. Chỉ Lịch (Calendar Only)” và “4. Toàn bộ đặc trưng (Full Features)”.
3. Chỉ vào MAE: chỉ dùng lịch khoảng 0,5046 kW; đầy đủ đặc trưng khoảng 0,3706 kW.

Lời nói gợi ý:

“Em kiểm tra vai trò của các nhóm đầu vào bằng thí nghiệm cắt bỏ đặc trưng trên tập Validation. Khi chỉ dùng thông tin lịch, MAE khoảng 0,505 kilowatt; khi dùng đầy đủ lịch và lịch sử tiêu thụ, MAE giảm còn khoảng 0,371. Kết quả cho thấy lịch sử tiêu thụ đóng vai trò quan trọng trong bài toán này.”

Lưu ý: số liệu ở tab này là trên Validation, nên không so trực tiếp với MAE 0,3242 của tập Test để kết luận mô hình tốt lên hay kém đi.

BƯỚC 6. MỞ TAB 6 VÀ KẾT THÚC — 4:05 ĐẾN 4:40

Thao tác:

1. Chọn “6. Phương pháp luận & Giới hạn”.
2. Chỉ nhanh vào phần phân chia thời gian, rồi phần giới hạn ứng dụng. Không đọc toàn bộ nội dung trên trang.

Lời nói gợi ý:

“Dữ liệu được chia theo thời gian thành 70% huấn luyện, 15% lựa chọn mô hình và 15% kiểm tra. Các đặc trưng tiêu thụ chỉ lấy từ quá khứ để tránh rò rỉ dữ liệu. Giới hạn hiện tại là dữ liệu chỉ thuộc một hộ gia đình và mỗi lần dự báo một giờ tiếp theo. Hướng phát triển là đánh giá trên nhiều hộ và cải thiện dự báo ở các giờ phụ tải cao. Em xin kết thúc phần demo.”

PHẦN MỞ RỘNG: KHOẢNG BẤT ĐỊNH P10–P90

Phần này nằm ngoài lịch demo chính ở trên. Nếu muốn giới thiệu ML-03 trong thời lượng dưới 5 phút, dùng khoảng 30–40 giây cho phần này thay bước Ablation và bỏ thao tác đổi sang giờ 241.

Cách demo bằng biểu đồ:

1. Mở tab “2. So sánh chuỗi lịch sử & Dự báo”.
2. Bật “Hiển thị Dải Bất định Phân vị P10 – P90 (ML-03)”.
3. Chỉ vào dải bóng mờ và đường P50.

Lời nói gợi ý:

“Ngoài một giá trị dự báo, chương trình còn ước lượng khoảng từ phân vị P10 đến P90 để biểu diễn độ bất định. Khoảng này có mức bao phủ danh định 80%. Trên dữ liệu kiểm tra, độ phủ tổng thể khoảng 90,49%, nhưng ở nhóm phụ tải cao chỉ khoảng 38,05%, nên vẫn có hạn chế rõ rệt tại các giờ đỉnh tải. P50 là dự báo trung vị, có thể khác với dự báo điểm XGBoost.”

Nếu giảng viên yêu cầu chạy trực tiếp khoảng dự báo:

1. Mở tab 3 và chọn một giờ mục tiêu.
2. Cuộn xuống “4. Dự báo khoảng bất định trực tiếp (Khoảng P10–P90)”.
3. Bấm “Thực thi suy luận khoảng trực tiếp (Live Interval Predict)”.
4. Chỉ vào dự báo điểm, P10, P50, P90 và thông báo đối chiếu kết quả.

Nếu không thấy chức năng P10–P90, kiểm tra thanh bên có dòng “Đã nạp gói thí nghiệm ML-03 (Khoảng bất định P10–P90)” hay không. Phần mở rộng chỉ hiện khi backend cung cấp gói thí nghiệm; phần dự báo điểm vẫn là trọng tâm của demo.

CÁC CHỨC NĂNG ĐỂ DÀNH KHI GIẢNG VIÊN HỎI

- Tab “4. Phân tích sai số theo giờ”: dùng khi được hỏi mô hình sai nhiều ở thời điểm nào. Mở biểu đồ và đọc đúng giờ có MAE thấp nhất, cao nhất theo phần thống kê bên dưới; không cần ghi nhớ trước.
- Tab 1, phần phụ tải cao: dùng khi được hỏi mô hình có dự báo tốt lúc dùng nhiều điện không. Giải thích nhóm phụ tải cao được xác định theo ngưỡng từ tập huấn luyện.
- Tab 1, phần ML-03: dùng khi được hỏi vì sao không thay mô hình điểm bằng ứng viên mở rộng. Ứng viên chưa đáp ứng điều kiện xác nhận về sai số phụ tải cao trên Validation nên giữ XGBoost ban đầu.
- Trang http://127.0.0.1:8000/docs: chỉ cần mở khi được hỏi về các endpoint hoặc kiến trúc API. Phần Live Predict trong tab 3 đã đủ để minh họa luồng giao diện gọi backend.
- Nguồn dữ liệu: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption. Có thể mở sẵn ở tab trình duyệt khác nếu cần chứng minh nguồn dữ liệu.

XỬ LÝ NHANH NẾU DEMO BỊ GIÁN ĐOẠN

- Nếu giao diện báo backend đổi phiên bản hoặc dữ liệu không đồng bộ: bấm “Làm mới dữ liệu API” ở thanh bên, chờ nạp xong và chọn lại giờ/mô hình.
- Nếu Live Predict báo không kết nối được: kiểm tra http://127.0.0.1:8000/health. Nếu không truy cập được thì API cần được khởi động lại; trang giao diện đang mở không có nghĩa backend vẫn hoạt động.
- Nếu không thấy nút Live Predict: cuộn tiếp trong tab 3 xuống mục “3. Dự báo trực tiếp qua FastAPI”; nút nằm dưới bảng dự báo và ô tiết lộ thực tế.
- Nếu thời gian bị rút ngắn: ưu tiên tab 1 → tab 2 → tab 3, kết thúc bằng một câu về giới hạn. Bỏ Ablation và phần mở rộng trước.

CÁC ĐIỂM CẦN NÓI CHÍNH XÁC

- Chương trình dự báo công suất trung bình theo kW; điện năng dùng kWh.
- XGBoost được chọn trên Validation trước khi đánh giá Test. Các lần chạy lại chỉ phục vụ kiểm chứng kỹ thuật; không cần khẳng định chưa từng chạy lại tập Test.
- Live Predict là chạy suy luận từ mô hình đã lưu trên bối cảnh lịch sử; không phải đang đo điện trực tiếp từ công tơ.
- Việc ẩn hoặc hiện thực tế chỉ thay đổi giao diện đối chiếu. Tính đúng đắn nằm ở cách xây dựng đầu vào không sử dụng tiêu thụ của giờ mục tiêu và tương lai.
- Không khẳng định XGBoost tốt nhất ở mọi giờ từ một ví dụ. Kết luận tổng thể dựa trên bảng đánh giá chung.
- Khoảng P10–P90 không bảo đảm bao phủ 80% ở từng giờ hoặc mọi nhóm phụ tải; cần phân biệt danh định và thực nghiệm.

THỨ TỰ GHI NHỚ NHANH

Đầu trang → Tab 1: kết quả → Tab 2: biểu đồ → Tab 3: giờ 240, tiết lộ thực tế, chọn XGBoost, bấm Live Predict → Tab 5: vai trò đặc trưng → Tab 6: giới hạn và kết thúc.
