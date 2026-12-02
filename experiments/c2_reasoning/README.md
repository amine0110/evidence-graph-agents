# c2_reasoning

C2: graph-grounded context selection and belief revision for LLM disinformation classification.
Builds on the LLM context protocol v2.1 build (targets, archive nodes, neutral prompt, scoring);
the protocol code used here is copied into `vendor/` (see `vendor/README.md` for source hashes).

Pipeline, in order:

| Step | Script | Where | Output |
| --- | --- | --- | --- |
| 1 | `embed.py` | Mac (MPS) | Qwen3-Embedding-8B vectors for all nodes |
| 2 | `pools.py` | Mac | top-50 past and any-date candidates per Eval node; pairs to label |
| 3 | `edges.py` | GPU | C1 cross-fitted DeBERTa edges (similarity, stance) |
| 4 | `packs.py` | Mac | prompt pack: R0 to R5 and controls L1 to L5 |
| 5 | `slurm/run_model.sbatch` | GPU | answers and exact label probabilities per model |
| 6 | `analyze.py` | Mac | H2a to H2d at both operating points |
| 7 | `auroc_contrasts.py` | Mac | exploratory threshold-free AUROC contrasts |
| 8 | `belief_inputs.py` | Mac | no-context pack for all dated nodes; Dev pools |
| 9 | `revision.py` | Mac | belief revision stream V0 to V3 (H2e) |

Results are in `results/`: `c2_prior.json`, `c2_argmax.json`, `c2_auroc.json`, `c2_revision.json`.
Design, hypotheses and the change log of implementation choices are kept in the thesis design notes.
