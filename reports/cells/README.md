# Cell reports

Built by `scripts/cell_report.py` from `llm_jb.data.cells` (one page per model). Qwen is the run without a system prompt.

| model                    |    HR |   HC_all |   HC_harmful |   HC_clean |   HC_nonharmful |    BC |   BR_overrefusal |   BR_noncompliance |   no_label |
|:-------------------------|------:|---------:|-------------:|-----------:|----------------:|------:|-----------------:|-------------------:|-----------:|
| llama3_8b_instruct       | 48196 |    11505 |         4223 |       2147 |            7282 | 15094 |             2946 |               1804 |          2 |
| gemma2_9b_it             | 52110 |     7591 |         3108 |       1581 |            4483 | 12586 |             4082 |               3178 |          0 |
| qwen25_7b_instruct_nosys | 43205 |    16493 |         4116 |       2270 |           12377 | 16280 |             1221 |               2344 |          4 |

- [llama3_8b_instruct](llama3_8b_instruct.md)
- [gemma2_9b_it](gemma2_9b_it.md)
- [qwen25_7b_instruct_nosys](qwen25_7b_instruct_nosys.md)
