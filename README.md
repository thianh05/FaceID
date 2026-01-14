Mô tả chi tiết:
- Tích hợp MTCNN để phát hiện và căn chỉnh khuôn mặt từ luồng video.
- Sử dụng mô hình InceptionResnetV1 (FaceNet) pretrained trên vggface2 để trích xuất đặc trưng (embedding).
- Cài đặt thuật toán so sánh Cosine Similarity với ngưỡng (Threshold) là 0.7.
- Xử lý chuyển đổi hệ màu BGR (OpenCV) sang RGB (PIL) để tương thích model.
- Thêm xử lý ngoại lệ (try-catch) cho các trường hợp khuôn mặt ở rìa ảnh.
- Refactor code: Chuyển chú thích sang tiếng Anh và chuẩn hóa cấu trúc class.

Thư viện sử dụng: facenet-pytorch, torch, opencv-python.
Folder Data : 1 picture named sample.png => test
