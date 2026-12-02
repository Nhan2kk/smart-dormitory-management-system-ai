# Model cũ v2.0.0 (chỉ để đối chiếu)

Thư mục này gom mọi thứ của model đóng sẵn `v2.0.0-iforest`, là model được dùng trong bản nộp đầu của bài báo. Bài báo hiện tại chỉ dùng model đang vận hành `v3-iforest-20261130T145728Z`, có kết quả trong `../results/`.

| Nội dung | Vị trí |
|---|---|
| Kết quả thực nghiệm của v2.0.0 | `results/*.json` |
| So sánh v2.0.0 với v3 và cách giải thích | `SO_SANH_V2_V3.md` |

Chạy lại các thực nghiệm cho v2.0.0 (ghi vào `results/` của thư mục này):

```powershell
.venv/Scripts/python.exe scripts/iot/paper_experiments.py all --model v2
```
