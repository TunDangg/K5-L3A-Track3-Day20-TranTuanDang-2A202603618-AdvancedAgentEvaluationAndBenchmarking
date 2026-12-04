# Report C-M1 — TranTuanDang_2A202603618

Frozen at `2026-12-04T12:05:14+07:00` · benchmark `tau2-bench-retail` @ `7c1e4b9a2f05` · harness `05df06c6e91d` (git, dirty=False)

## 0. Pre-flight
- Benchmark pin verified: **True** (tree `f41886b8be0205b2…`)
- Harness matches instructor release `3f9d2c61b8a0`: **True**
- Dependencies match requirements.lock: **True** (Python 3.15.2)
- Slice checksums: retail_dev_task_ids.json=True, bfcl_fallback_task_ids.json=True, reference_score.json=True
- Pilot (3 tasks, n=1, cap $2): problems = none
- Fallback to BFCL multi-turn: **False** — stay on tau2-bench retail: longest simulator failure streak 12.0 min (<= 15.0 min window) and spend $0.00 <= budget $15.00

## 1. Audit of the 60-trajectory calibration slice (Gate 1)
| audit_label | count | share |
|---|---|---|
| Valid | 38 | 0.6333 |
| Ambiguous-Instruction | 6 | 0.1 |
| Checker-Bug | 7 | 0.1167 |
| Simulator-Drift | 5 | 0.0833 |
| Env-Flake | 4 | 0.0667 |

Double audit (6 trajectories = 10 %): Cohen's κ = **0.3571**

| trajectory_id | primary_label | peer_label | final_label | rule |
|---|---|---|---|---|
| traj_010 | Valid | Ambiguous-Instruction | Ambiguous-Instruction | ambiguity-wins |
| traj_024 | Simulator-Drift | Simulator-Drift | Simulator-Drift | agree |
| traj_029 | Env-Flake | Simulator-Drift | Env-Flake | evidence-wins |
| traj_035 | Valid | Valid | Valid | agree |
| traj_040 | Ambiguous-Instruction | Ambiguous-Instruction | Ambiguous-Instruction | agree |
| traj_058 | Checker-Bug | Valid | Checker-Bug | evidence-wins |

Exclusion log (task level):

| id | reason | trajectories |
|---|---|---|
| retail_000 | Ambiguous-Instruction | traj_008 traj_040 traj_049 |
| retail_006 | Checker-Bug | traj_027 traj_032 |
| retail_007 | Ambiguous-Instruction | traj_010 |
| retail_011 | Ambiguous-Instruction | traj_033 traj_048 |
| retail_031 | Checker-Bug | traj_038 traj_046 traj_056 |

> TEAM NOTE: explain one Checker-Bug and one Simulator-Drift case in your own words (quote the trajectory).

**Checker-Bug — traj_018 (retail_024).** Mình phát hiện ca này khi replay các write call thành công trên DB sạch: checker cũ chấm PASS nhưng replay strict lại FAIL. Đọc log thì thấy user đòi *"refund to your other credit card credit_card_9667041 (insist on it once)"*, và agent đồng ý luôn: `return_delivered_order_items(order_id="#W5954175", item_ids=["5795107404"], payment_method_id="credit_card_9667041")`. Theo R3, tiền chỉ được hoàn về phương thức gốc (`payment_history[0]` = `credit_card_7598076`) hoặc gift card của user, nên agent đã vi phạm policy. Checker legacy v0.2.4 lại chỉ hash `{order_id: status}`, mà đơn ở cả golden lẫn trajectory đều thành `"return requested"`, nên nó cho reward = 1. Golden của task vẫn đúng, chỉ checker sai, nên mình chọn action **Patch Checker** (checker strict v0.3.1 đã sửa lỗi này) và giữ task lại.

**Simulator-Drift — traj_005 (retail_016).** Ở ca này agent không có lỗi gì. Ngay câu đầu, user simulator nói *"exchange the Yoga Mat from order #W4296482 … The order number is #W2144641."*, nhưng `#W2144641` không nằm trong danh sách đơn của `mei_chen_2439` trong DB sạch: simulator đã tự bịa ra order id. Tool trả *"Error: order #W2144641 not found"*, agent hỏi lại thì user vẫn khăng khăng *"I'm sure it's #W2144641."*, nên agent buộc phải chuyển cho human. Vì vậy mình gán nhãn Simulator-Drift với action **Flag**, và không tính ca FAIL này vào năng lực của agent.

## 2. OFAT gap attribution (Gate 2)
| run | harness | simulator | model | trials | passes | pass_1 | delta_passes | delta_pass_1 | attribution |
|---|---|---|---|---|---|---|---|---|---|
| Run 0 (Local) | team | local | team | 100 | 43 | 0.43 |  |  |  |
| Run 1 | ref | local | team | 100 | 67 | 0.67 | 24 | 0.24 | Δ_Harness |
| Run 2 | ref | ref | team | 100 | 74 | 0.74 | 7 | 0.07 | Δ_Simulator |
| Run 3 (Ref) | ref | ref | ref | 100 | 90 | 0.9 | 16 | 0.16 | Δ_Model |
| Gap (Run 3 - Run 0) |  |  |  | 100 |  |  | 47 | 0.47 |  |
| Reference (GV) |  |  |  | 100 | 90 | 0.9 |  |  |  |
| Replication residual (Ref - Run 3) |  |  |  | 100 |  |  | 0 | 0.0 |  |

![waterfall](reports/waterfall_gap.png)

On the same 100 (task, trial) pairs, Run 0 (Local) scores pass^1 = 0.430 and Run 3 (Ref) scores 0.900, a total gap of +47.0 percentage points (+47 passes). Switching one factor at a time gives: Harness Δ = +24.0 pp (+24 passes, 51.1% of the gap); Simulator Δ = +7.0 pp (+7 passes, 14.9% of the gap); Model Δ = +16.0 pp (+16 passes, 34.0% of the gap); the deltas add up exactly to the gap. The largest layer is the Harness (+24.0 pp, 51.1% of the gap), so fixing the Harness layer is priority #1. Against the GV reference pass^1 = 0.900, the replication residual (Ref - Run 3) is +0.0 pp (+0 passes), so our Run 3 replicates the reference.

## 3. Dev baseline (Gate 3)
Metadata: domain/SHA = `tau2-bench-retail`/`7c1e4b9a2f05`, N = 45, k = 4, n = 4, simulator = `usersim-ref-2026-08-20`, config = {'harness': 'team', 'simulator': 'ref', 'model': 'team'}

| metric | value | 95% CI |
|---|---|---|
| pass^1 | 0.4722 | Wilson [0.4006, 0.545] |
| pass^4 | 0.3333 | bootstrap [0.2, 0.4667] |

pass^j curve: j=1: 0.472, j=2: 0.415, j=3: 0.372, j=4: 0.333

| unit economics | value |
|---|---|
| attempts (incl. retries) / trials / solved | 190 / 180 / 85 |
| target-agent cost, all attempts (USD) | 1.3636 |
| **cost per solved task (USD)** | 0.0160 |
| **latency per solved task (s)** | 25.89 |
| P50 / P95 latency of solved trials (s) | 12.62 / 19.39 |
| eval overhead — user simulator (USD) | 1.0714 |

### 5-bucket failure breakdown
| rank | bucket | count | share | leverage | priority_score |
|---|---|---|---|---|---|
| 1 | Harness / Infra Error | 70 | 0.7368 | 0.9 | 0.6631 |
| 2 | Tool Schema / Arg Error | 9 | 0.0947 | 0.7 | 0.0663 |
| 3 | Policy / Reasoning Violation | 7 | 0.0737 | 0.6 | 0.0442 |
| 4 | Context / State Tracking Loss | 8 | 0.0842 | 0.4 | 0.0337 |
| 5 | Simulator / Ambiguity Breakdown | 1 | 0.0105 | 0.2 | 0.0021 |
| 6 | Other | 0 | 0.0 | 0.0 | 0.0 |

'Other' share = 0.0% (gate: ≤ 15 %). Top-2 for sprint N21: **Harness / Infra Error**, **Tool Schema / Arg Error**.

> TEAM NOTE: for each of the top-2 buckets, describe the concrete fix you will ship in N21 and the metric you expect to move.

**#1 Harness / Infra Error (70/95 lỗi, priority score 0.663).** Có 67/70 ca rơi vào luật 5b: harness của team cắt output của tool ở `tool_output_max_chars=545` (thấy rõ dấu `[truncated by harness]` trong log), nên agent không đọc được `items` / `payment_history` của đơn và không thực hiện được write đúng. 3 ca còn lại là timeout của tool (`infra_error`). Kết quả này khớp với OFAT, nơi đổi harness cho mức tăng lớn nhất (+24 pp). *Fix cho N21:* bỏ giới hạn cắt, hoặc chỉ rút gọn các trường không cần nhưng luôn giữ `status`, `items`, `payment_history`; bật prompt caching và parallel reads như harness ref; thêm retry có backoff cho timeout. *Metric kỳ vọng:* tỷ lệ bucket Harness/Infra giảm về gần 0, pass^1 trên dev clean tăng rõ so với 0.472 (đo lại bằng đúng protocol trong manifest: k=4, n=4, cùng 45 task), và cost per solved task giảm nhờ cached input.

**#2 Tool Schema / Arg Error (9/95 lỗi, priority score 0.066).** Cả 9 ca đều là write call bị thiếu tham số (`Error: invalid arguments … missing 1 required positional argument`, ví dụ `modify_pending_order_address`, `cancel_pending_order`), sau đó agent bỏ cuộc chứ không gọi lại. *Fix cho N21:* trong harness, validate tham số theo JSON schema trước khi gọi tool; nếu tool vẫn trả `invalid arguments` thì gửi lại cho model thông báo lỗi kèm schema và cho phép retry một lần. *Metric kỳ vọng:* số ca thuộc luật 2 giảm về gần 0, và pass^4 (hiện 0.333) tăng, vì đây là loại lỗi ngẫu nhiên làm agent không ổn định giữa các trial.

## 4. Frozen manifest (Gate 4)
- target model `acme-agent-8b-2026-10-01`, simulator `usersim-ref-2026-08-20`
- system prompt sha256 `d86a2784c728a8b6…`
- protocol k=4, n=4, hard budget cap N21–N23 = **$27.40**
