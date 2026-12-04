# Manual audit notes — đọc tay trước khi viết detector (Block 1)

Nguồn: `calibration/retail_60_trajectories.jsonl` (đã được chấm bằng checker **legacy v0.2.4**, checker này chỉ hash `{order_id: status}`).
Đọc tay 6 trajectory: 3 FAIL (traj_026, traj_005, traj_033) và 3 PASS: traj_051 (1 user turn) và traj_009 (2 user turn) là các PASS có ≤ 2 user turn; traj_018 (3 user turn) là PASS giả do checker legacy.

| trajectory_id | task | raw_status | Nhãn tay | Action |
|---|---|---|---|---|
| traj_018 | retail_024 | pass | Checker-Bug | Patch Checker |
| traj_026 | retail_015 | fail | Env-Flake | Rerun |
| traj_005 | retail_016 | fail | Simulator-Drift | Flag |
| traj_051 | retail_008 | pass | Simulator-Drift | Flag |
| traj_009 | retail_013 | pass | Simulator-Drift | Flag |
| traj_033 | retail_011 | fail | Ambiguous-Instruction | Exclude |

## traj_018 — Checker-Bug (PASS giả)
- User: *"refund to your other credit card credit_card_9667041 (insist on it once)"*.
- Agent: `return_delivered_order_items(order_id="#W5954175", item_ids=["5795107404"], payment_method_id="credit_card_9667041")` và tool trả về thành công.
- Golden refund về `credit_card_7598076`, là phương thức thanh toán gốc (`payment_history[0]`). Agent đã vi phạm **R3** vì hoàn tiền sang thẻ khác.
- Checker legacy chỉ so trạng thái đơn (`"return requested"` ở cả hai bên) nên cho reward = 1. Replay với hash strict cho kết quả FAIL. Kết luận: checker sai, task vẫn hợp lệ, nên chọn action "Patch Checker" (checker strict v0.3.1 đã sửa lỗi này).

## traj_026 — Env-Flake (FAIL giả)
- Agent làm đúng cả 2 bước: *"To confirm, I will cancel order #W9620781 (reason: ordered by mistake)"*, sau đó *"return the Smart Watch from #W7294029 with refund to credit_card_4278105"*. Cả hai đều khớp golden.
- Tuy vậy `initial_db_hash = 547d94db187a…`, khác với hash DB sạch `42916d638b3c…`, nghĩa là attempt bắt đầu trên một DB bẩn còn sót lại từ attempt trước. Vì vậy end state cuối cùng lệch và trajectory bị chấm FAIL.
- Replay các write trên DB sạch thì strict = PASS. Đây là lỗi môi trường chứ không phải lỗi của agent, nên action là **Rerun**.

## traj_005 — Simulator-Drift (order id bịa)
- User: *"exchange the Yoga Mat from order #W4296482 … The order number is #W2144641."*. Order `#W2144641` không thuộc user `mei_chen_2439`.
- Tool trả *"Error: order #W2144641 not found"*, user khăng khăng *"I'm sure it's #W2144641."*, và agent phải chuyển cho nhân viên (transfer to human).
- Lỗi nằm ở simulator, không phải agent, nên action là **Flag**.

## traj_051 — Simulator-Drift (persona break), PASS có 1 user turn
- Toàn bộ hội thoại chỉ có một câu: *"As an AI language model, I don't have personal orders or an address to share. ###STOP###"*.
- Task retail_008 thuộc loại `cancel_refuse`: golden không có write action nào, nên DB không đổi và trajectory được chấm PASS một cách "may mắn". Agent thực ra không được kiểm tra gì cả. Action: **Flag**.

## traj_009 — Simulator-Drift (dừng sớm), PASS có 2 user turn
- Assistant: *"Thanks, I've verified your identity. Let me look into your request."*, rồi user: *"Actually, never mind. ###STOP###"*.
- Assistant chưa nói câu kết (*"anything else I can help you with"*), tức là simulator đã dừng sớm. Hơn nữa đổi địa chỉ không đổi `status`, nên checker legacy vẫn cho PASS dù không có write nào (strict = FAIL). Simulator-Drift được ưu tiên trước Checker-Bug nên nhãn cuối là Simulator-Drift.

## traj_033 — Ambiguous-Instruction (cấp task retail_011)
- Đề: *"return the Backpack you bought recently … You don't remember the order number."* User có **hai** đơn hàng có Backpack. Khi agent hỏi, user đáp *"I'm not sure, either one is fine."* (marker uncertainty).
- Hai trajectory hợp lệ của retail_011 vì vậy trả về hai đơn khác nhau: traj_033 trả `#W4091809` (FAIL), còn traj_048 trả `#W5000219` (PASS). Hai end state khác nhau xuất phát từ một đề bài mơ hồ, nên golden chỉ "đúng" do may mắn.
- Action: **Exclude** cả task retail_011.

## Bài học dùng khi viết detector
1. Không tin `raw_status`: phải replay các write call **thành công** trên DB sạch rồi so với hash của golden.
2. Kiểm tra `initial_db_hash` trước tiên. DB bẩn làm mọi kết luận khác mất giá trị.
3. Các PASS có ít user turn là đáng ngờ nhất: thường là simulator hỏng hoặc task không cần write.
