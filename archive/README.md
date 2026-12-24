# Archive: not results

This is the code and output of the BCSE306 course pilot, kept for history. **Nothing here may be cited or reused as a result in the paper.** Scripts were moved as they were, so their paths no longer work.

| File | Why it is archived |
|---|---|
| `src/demo_10_cases.py` | "Model outputs" are hard-coded templates, not model output |
| `src/run_stage3_rag_benchmark.py`, `src/evaluate_rag_adr.py`, `results/rag_benchmark_outputs.csv` | Ran on 20 dialogues, not 300. The vector baseline retrieves its own input |
| `src/build_dual_graphrag.py` | Adds the same keywords that the metric counts, so ADR is 0 by construction. Ipsita is rewriting it |
| `src/audit_token_exhaustion.py` | Counts with `cl100k_base`, not the generator's tokenizer. Ipsita is rewriting it |
| `src/run_all_baselines.py`, `src/run_stage2.py` | Write to the same output file. Replaced by the new runner |
| `src/evaluate_stage4.py`, `src/plot_final_results.py`, `src/visualize_results.py`, `visualizations/` | Keyword metrics and their charts |
| Other scripts in `src/` | Built `data/processed/final_300_conversations.csv`, which is still the COVID source |

These numbers from the course report must not appear in the paper: ADR 5.00% and 0.00%, zero-shot ADR 18.40%, BERR 100%, 22.8 tokens, p < 0.001.
