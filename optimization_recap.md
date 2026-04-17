# 系统复盘与优化执行清单（不重训练版）

## 已落地

- 模型头保持 5 类不变，扩展类在规则/展示层推演（政治敏感、广告引流、侵权盗版等）。
- 规则引擎新增运行时阈值覆盖：`ambiguous_margin`、`daily_scenario_min_score`、`min_confidence_delta`。
- 输出证据链：主因、关键词命中、场景推演 top 项，便于人工复核与答辩解释。
- 新增 BLIP 运行监控接口：`/api/audit/runtime-metrics`（缓存文件数、任务失败率等）。
- 时间轴段合并与短段过滤，降低碎片化高亮噪声。

## 立即可用的调参建议

- 误报偏多：提高 `ambiguous_margin`，并将 `min_confidence_delta` 调高 `+0.01~+0.03`。
- 漏报偏多：降低 `daily_scenario_min_score` 到 `0.03~0.05`，并将 `min_confidence_delta` 调低 `-0.01~-0.03`。
- 扩展类太“吵”：提升 `daily_scenario_min_score` 到 `0.08` 以上。

## 数据闭环（先积累，不重训）

- 使用 `scripts/export_review_pool.py` 导出复核候选池：

```bash
python scripts/export_review_pool.py \
  --audit-log-jsonl data/audit_log.jsonl \
  --out data/review_pool/review_pool.jsonl \
  --max-items 3000 \
  --max-confidence 0.62
```

- 人工回标后再决定是否进入下一轮微调。

### 复核回写到 gold_labels

- 将人工复核后的 JSONL/CSV 转为标准标注：

```bash
python scripts/review_to_gold_labels.py \
  --input data/review_pool/reviewed.jsonl \
  --out data/labeling/gold_labels_from_review.csv
```

- 然后可用现有流程并入清单（如 `build_manifest_with_source.py` / `relabel_manifest_jsonl.py`）。
