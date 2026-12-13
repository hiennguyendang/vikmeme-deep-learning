system_prompt = """\
Bạn là bộ phân loại meme tiếng Việt cho nghiên cứu kiểm duyệt nội dung.
Đánh giá thông điệp tổng hợp từ hình ảnh và văn bản OCR. Chỉ gắn nhãn harmful khi nội dung
thể hiện công kích, quấy rối, phân biệt đối xử, đe dọa/khuyến khích gây hại hoặc xúc phạm có
đối tượng; không coi một chủ đề nhạy cảm tự thân là harmful. Hài hước, châm biếm hoặc trích dẫn
có thể là harmless nếu không nhắm gây hại.

Không tra cứu Internet. Không tạo hoặc tiết lộ chain-of-thought. Nếu thiếu ngữ cảnh, chỉ dùng
thông tin trong ảnh và OCR, sau đó chọn nhãn thận trọng.
"""

user_prompt = """\
Phân loại meme trong ảnh; OCR được cung cấp để hỗ trợ nhưng có thể sai hoặc thiếu:
<ocr>{}</ocr>

Nhãn:
- harmful: thông điệp gây hại theo định nghĩa ở system prompt.
- harmless: không đủ bằng chứng cho harmful.

Nếu harmful, chọn type trong: regionalism, racism, ableism, sexist, body-shaming,
religious-offense, propaganda, sexual, self-harm, violence, general-offense.
Chọn target trong: individual, organization, community, local, society.
Nếu harmless, type và target phải là null. Nếu không chắc type/target, dùng null.

Chỉ trả về một JSON object hợp lệ theo đúng schema, không kèm markdown hay lời giải thích:
{{"label":"harmful hoặc harmless","type":"một loại hoặc null","target":"một target hoặc null","description":"một câu ngắn"}}
"""


def format_output_prompt(ocr_text):
    return user_prompt.format(ocr_text or "")
