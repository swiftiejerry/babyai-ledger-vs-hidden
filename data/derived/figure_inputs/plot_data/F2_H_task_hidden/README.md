# H 子图数据包

- 问题：在两臂都修复 ledger 时，额外恢复 task-hidden 的配对增量是多少？
- 对比：`H = 11 − 10`。两臂均修复 ledger，只有 11 恢复 task-hidden `T*`。
- 行：C1、C3、C4 各一行；每行 `paired_opportunities=1000`。样本单位是配对机会，不是 episode 或 controller。
- 作图列：`estimate_pp`、`lower_pp`、`upper_pp`；显示值可四舍五入到一位小数。比例原值也保留在相邻列。
- 区间：冻结的配对 Clopper–Pearson 差值界限，单侧 `α=0.05/26`；不是普通 95% CI。不要从 a/b 或成功数重算区间。
- 配对计数：`discordant_treated_only=a`，`discordant_comparator_only=b`；`estimate=(a-b)/n`。它们可供质量核对，不应被画成独立样本误差线。
- 来源：逐字段来源在 `field_sources.json`；权威统计量来自 C1/C3/C4 的正式 `RECALCULATED_SUMMARY.json`，正式完成状态见对应 `FINAL_RECEIPT.json`。
- 结果边界：C1/C4=`NO_MEANINGFUL_INCREMENT`，C3=`JOINT_WORSE`。这支持“没有稳定增量”，不支持“task-hidden 普遍有害”。
- 范围：本文件夹只含 H。C2=`INCOMPLETE (428/1000)`、C0 效果=`UNKNOWN`，均被排除而不是零值。
- 完整性含义：CSV 包含画这张汇总点—区间图所需的全部有效 controller 值；它不复制数 GB 的逐步 episode traces。不要声称本目录包含全部原始实验数据。
