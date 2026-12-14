# c2_index_qw

The original contract is kernel-lib `b06542787993d48eab2c50700f06ae6680a7eaf6`.
Logical owner `r` binds physical Device `device_ids[r % 4]`, Core `r // 4`.
The full source cases and comparison rules remain in `application.py` and `golden.py`.

| Field | Owner-local shape | Encoding | Logical owners |
| ----- | ----------------- | -------- | -------------- |
| QR | 8 x 1280 | E4M3 + 8 x 40 E8M0 scales | 0..63 |
| Q weights | 1280 x 64 | K-major E4M3 + 64 x 40 scales | 0..63 |
| X | 8 x 64 | BF16 | 0..79 |
| W weights | 64 x 32 | K-major BF16 | 0..79 |
| Rotated Q | 8 x 64 | FP32 | 0..63 |
| W partial / ordered SUM80 | 8 x 32 | FP32 | 0..79 / row owners 64..71 |
| scan_q | 1 x 2176 | 32 records of 64 code + 4 scale bytes | all 120 |
| scan_weights | 1 x 32 | BF16 | all 120 |

All local fields lie inside a 229376-byte application-SRAM arena. The source-common
Host deployment publishes an explicit ordered Endpoint table recording actual source
Device/Core/address/extent. Same-Device consumers read that SRAM directly; only
foreign consumers read common publication storage. W contributions remain rank-ordered
0..79; Q owners 0..63 and W reducers 64..71 run concurrently after W publication.

Native phase 65 publishes 80 partial W shards. Phase 165 consumes these
and completes all 64 Q and eight W owners. Each Device's phase 68 depends
on the entire phase 165 group before any of the 120 readers consumes Q/W.
See [task completion](../common/tensor-shapes.md#task-completion).

With key preparation enabled, phases 68, 168 and 268 produce four 68-byte records. The same Run finishes every split and combined cache replica write.
