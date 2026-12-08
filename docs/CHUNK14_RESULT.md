# CHUNK 14 RESULT — gated v5, s3900 → s4200

## Outcome: RERUN DONE — s4200 produced (Version #2, 2026-12-05 05:08 EST)

- **Lean rerun notebook Version #2 (scriptVersionId 378351786), Save & Run All, T4 x2, Successful, 555.7 s (9m16s), Output 6.18 GB.** Notebook: https://www.kaggle.com/code/zhanyingjia/omega-project-gated-d1024-chunk14-rerun
- Timeline: submitted ~2026-12-05 00:30 EST by the assistant (user's tap "你帮我提交第 14 块"); queued ~4.5 h; started ~04:59 EST; finished ~05:08 EST. Quota at submit: 30 h remaining (reset Fri 2026-12-04 19:00 EST). Import auto-created Version 1 failed at cell 0 ("s3900 dataset NOT attached") before the dataset was attached — expected guard, no training; Version #2 is the submitted run.
- Cell 0 gates passed: workspace 20 GB free, s3900 mount present (980M), 2× Tesla T4; clone HEAD 953612aef8595aef43829cce2aa22c7124607693 correct; chunk14_drills 16 rows; pytest diagnostic 2 failed / 7 passed (non-blocking by design). torch 2.11.0+cu130, CUDA 13.0.
- **Start verified clean: log line 108 printed "s3900 sha256 OK (true s3900)"** — sha256 1bf3078d1230a32f526f17e366c91b405836fc6f943b0cc98fbd5592a5b1ff55, size 1,026,643,885 bytes, both matching expectation.
- **Training: 300 steps, 137.5 s (0.46 s/step), final loss 3.1995** (last_loss 3.1995222568511963), below the 3.2748 line. Loss trace: step 1: 1.6977, step 150: 2.5439, step 240: 3.3253, step 270: 2.8890.
- **s4200 checkpoint sha256: 0f4e8f6321e17134bd69c147762eff7d3667f9998d66cccc3d3174d804cc1fdc.** Final disk 4.9G used / 16G free.

## Scores (log verbatim) vs acceptance checklist

s3900 baseline: probe 15/17, loop 10/12, loss 3.2748.

- Probe **TOTAL 13/17** (Q0 11/14, Q1 0/1, Q2 1/1, Q3 1/1); Q0 probe 6/7, Q0 register 5/7. Misses: Q0 register 取经路 (mentioned 流沙河), Q0 probe 天宫 (水帘洞), Q0 register 天宫 (高老庄), Q1 probe 取经路 (missing 沙僧、白龙马).
- Causal: Q0 follow-move **7/7**; arrival narrative no-contradiction **5/5**.
- Loop **TOTAL 8/12** (Q0 2/3, Q1 3/3, Q2 0/3, Q3 3/3).
- Q3 stepwise diag: total **16/32**; day 16/16, night 0/16; 取经路 8/16, 高老庄 8/16 — daytime prior persists.

Acceptance read (reporting lines, not gates — gates cancelled 2026-10-31):
- Q2 probe 1/1: PASS. Loop Q2 ≥2/3: FAIL (0/3). Loop total ≥10/12: FAIL (8/12). Q0 probe/register 7/7: FAIL (6/7, 5/7). Causal 7/7 + arrival 5/5: PASS. Loss < 3.2748: PASS (3.1995). Q3: record-only (day 16/16, night 0/16).
- **The Q2 fix did not land in the loop: loop Q2 is still 0/3, and Q0/register regressed vs s3900.** The draft preview numbers (loss 3.1995, probe 13/17, loop 8/12) turned out to match the real run almost exactly — they were a preview of the same recipe, now confirmed as the result.
- **Product stays s5100** (loop 8/12, swap needs 12/12).

## Output files — all six verified present in Version #2 Output

generalist3_d1024_s4200.pt, generalist3_d1024_s4200_last.pt, train_s4200.log, loop_s4200.jsonl, diag_q3_s4200.jsonl, DIAG_Q0_S4200.log (plus s3900 copies and the omega-project folder). Final inventory cell (step 9) confirmed all six at the working root.

## Fixed dataset built

- `zhanyingjia/gated-d1024-s4200` ("gated d1024 s4200 checkpoint", Private), Version 1, contains generalist3_d1024_s4200.pt (1.03 GB), verified on the dataset page https://www.kaggle.com/datasets/zhanyingjia/gated-d1024-s4200 (updated 05:08:30 EST). Notebook `kaggle datasets create` returned exit=0 ("Upload successful: generalist3_d1024_s4200.pt (979MB)"); a later in-notebook `kaggle datasets files` check hit 403, but the dataset page itself confirms the file exists. ds_stage deleted as designed (recovered 1 GB).

## Still open after this run

- Notebook backup: Drive ("Omega 笔记本备份", file 12mKziVGtRqcjKjY4PJrhzvWXL2siZWyU) holds the exact notebook that was uploaded (byte-identical, md5 verified). The executed copy with cell outputs lives on Kaggle Version #2; downloading it to Drive is a small follow-up, not yet done.
- This doc's push to omega-project waits for a live user turn (pushes need the user's tap).
- Next chunk direction undecided: loop Q2 0/3 + Q0/register regression is the open diagnosis.

## Outcome: SUBMITTED RUN FAILED — no s4200 produced (Version 22, 2026-12-01 — superseded by the rerun above)

- **Version 22 (scriptVersionId 376705791), Save & Run All, T4 x2, 2531.5 s → Failed.**
- Failure cell: chunk-14 step 2 (copy s3900.pt into the work dir and verify size + sha256).
- Error verbatim: `OSError: [Errno 28] No space left on device`,
  `cp: error copying './generalist3_d1024_s3900.pt' to 'omega-project/generalist3_d1024_s3900.pt'`,
  then `PapermillExecutionError` — the cell was killed.
- Log evidence: **"s4200" appears 0 times** in the Version 22 log; "sha256 OK" appears
  only for s3000/s3300/s3600; **"s3900 sha256 OK (true s3900)" was never printed** —
  chunk-14 training never started.
- Output check (Version 22 Output page): files exist only up to s3900
  (`generalist3_d1024_s3900.pt`, `generalist3_d1024_s3900_last.pt`, `train_s3900.log`,
  `loop_s3900.jsonl`, `diag_q3_s3900.jsonl`, `DIAG_Q0_S3900.log`, plus the s1200–s3600
  checkpoints and logs). **Absent:** `generalist3_d1024_s4200.pt`,
  `generalist3_d1024_s4200_last.pt`, `train_s4200.log`, `loop_s4200.jsonl`,
  `diag_q3_s4200.jsonl`, `DIAG_Q0_S4200.log`. Output 20.94 GB — all pre-chunk-14 reruns.

## Root cause: the full-pipeline notebook regenerates ~20 GB in a 20 GB workspace

- Every submission re-runs ALL cells, so chunks 4–13 re-train from scratch and
  regenerate ~20 GB of checkpoints. The Version 22 log already showed
  `Filesystem Size 20G Used 12G` at 867 s; by chunk 14 there was no room left
  for the 1 GB s3900 copy.
- This is a notebook-structure failure, not a training failure and not a data failure:
  the chunk-14 design, data (16 records + collapsed read_drills, HEAD 953612ae,
  tests 12/12) and the s3900 start point were all verified good (see below).

## s3900 start point — verified good

- Fixed dataset `zhanyingjia/gated-d1024-s3900` (Version 1, Private):
  `generalist3_d1024_s3900.pt`, **1,026,643,885 bytes**,
  sha256 `1bf3078d1230a32f526f17e366c91b405836fc6f943b0cc98fbd5592a5b1ff55`.
- s3900 train log last_loss **3.274827480316162** (matches chunk 13's reported 3.2748).
- s3900 baseline scores (chunk 13): probe TOTAL 15/17, loop 10/12, Q3 diag total 7/32.

## GPU quota — exhausted, rerun must wait

- Weekly quota 30 h fully used; the draft session was cancelled on quota and a restart
  reports "Maximum weekly GPU quota of 30.00 hours reached". **Reset Friday 2026-12-04 19:00 EST.**
- No rerun is possible before then — do not re-submit the same notebook.

## Fix applied: lean rerun notebook (chunk 14 only)

- New file `omega-project-gated-d1024-chunk14-rerun.ipynb` (13 cells, 16,525 B,
  md5 `55088a430f4920bf14eadcc540ca6541`).
- Local copy: `~/workspace/notebooks-backup/omega-project-gated-d1024-chunk14-rerun.ipynb`.
- Drive copy (new file, "Omega 笔记本备份" folder — the existing V21 notebook file was NOT overwritten):
  https://drive.google.com/file/d/12mKziVGtRqcjKjY4PJrhzvWXL2siZWyU/view?usp=drivesdk
  (file id `12mKziVGtRqcjKjY4PJrhzvWXL2siZWyU`; uploaded md5 + size verified identical to local).
- What it does: disk-budget gate (≥5 GB free or fail loudly) → dataset-mount check →
  fresh clone + HEAD verify (`953612aef8595aef43829cce2aa22c7124607693`) + chunk-14 wiring →
  pytest diagnostic (**non-blocking**, V20 lesson) → torch cu130 install →
  pinned-start s3900 (sha256 + size, prints "s3900 sha256 OK (true s3900)") →
  train 300 steps s3900→s4200 (batch 8, seq 128, cosine, save_every 10, seed 7, lr 3e-4,
  `--d_model 1024 --n_blocks 4 --n_heads 16 --n_kv_heads 8`) →
  eval q_probe + causal_probe + loop + diag_q3_steps → summarize + copy to working root →
  stage + create fixed dataset `zhanyingjia/gated-d1024-s4200` → final output inventory.
- What it does NOT do: no re-run of chunks 4–13, no `kaggle kernels output` fetch.
  Peak working-disk use ≈ 7.4 GB of the 20 GB (s3900 ×2 + s4200 ×2 + ds_stage ×1 + logs).
- Local verification (46 checks, all passed): nbformat valid; every code cell passes
  `bash -n`; all 3 Python heredocs compile; exactly one train.py call with the exact
  recipe; no old-chunk checkpoint names; set -e in all gating cells, absent in the
  pytest-diagnostic and dataset-create cells; summarize greps set -e-safe (`|| true`).
- **UI step before Save & Run All:** attach dataset `zhanyingjia/gated-d1024-s3900`
  in the notebook's Input panel (step 0 fails loudly if it is missing); accelerator T4 x2.

## DRAFT-ONLY preview numbers — NOT the chunk-14 result

The pre-submit **draft** session (same config, s3900→s4200, 300 steps) did produce an s4200.
These numbers are a preview only — the submitted Version 22 produced nothing, so they
must NOT be quoted as chunk 14's result:

- last_loss **3.1995222568511963** (s3900: 3.2748)
- Probe TOTAL **13/17** (s3900: 15/17): Q0 probe 6/7, register 5/7; Q1 0/1, Q2 1/1, Q3 1/1
- Causal **12/12** (err all 0)
- Loop **8/12** (s3900: 10/12): Q0 2/3, Q1 3/3, Q2 **0/3**, Q3 3/3
- Q3 stepwise diag: day 16/16, night 0/16, total 16/32 (取经路 8/16, 高老庄 8/16);
  s3900 baseline total 7/32
- Read with caution: the draft's loop Q2 0/3 and probe Q0/register 7/7→6/7, 5/7 would mean
  the Q2 fix did not land and Q0/register regressed — but a draft session is not the
  submitted run. The rerun's numbers settle it.

## Acceptance: NOT EVALUABLE (no s4200)

No acceptance line can be scored — there is no submitted s4200. **Product stays s5100.**

## Rerun plan (after quota reset, Fri 2026-12-04 19:00 EST) — DONE 2026-12-05 05:08 EST

1. ~~Upload the lean notebook to Kaggle as a new notebook (or replace the main notebook's cells with it); attach `zhanyingjia/gated-d1024-s3900` in Input; T4 x2.~~ Done — new notebook, dataset attached, Version #2.
2. ~~Save & Run All; verify the Output tab item-by-item before stopping:~~ Done — all six files verified present in Version #2 Output.
3. ~~Back up the run notebook to Drive ("Omega 笔记本备份"), then update this doc with the rerun's loss + scores and the acceptance read.~~ Doc updated (this file, top section). Drive holds the exact uploaded notebook (file 12mKziVGtRqcjKjY4PJrhzvWXL2siZWyU); downloading the executed copy with cell outputs is a small follow-up, not yet done. Pushing this doc to omega-project waits for a live user turn.
