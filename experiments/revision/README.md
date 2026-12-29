# Sequence openings, binary grids and answer changes

This directory contains the additional experiments for Tables 3–5 and Appendices M and N. The archived inputs in [measure49](measure49/) have 24 [SHA-256 checksums](manifest49.csv). The new data contain aggregate statistics, per-example numerical measurements, token hashes and item IDs. Text prompts and model weights are separate dependencies.

## Verify the reported results on CPU

From the repository root, use Python 3.12 with NumPy and run

```bash
python experiments/revision/audit49.py
```

The audit verifies all raw files, rebuilds the summaries and compares them with [generated49](generated49/). It also checks the archived predictions in stages 38, 40, 41 and 42. To verify all stages use `python reproduce.py --full`. Do not use `python -O`, which disables assertions.

## What changes in each test?

| Test | Held fixed | Intervention and unit | Main outputs |
| --- | --- | --- | --- |
| Calibration | Eight WikiText-2 validation segments of 512 tokens, 256 label bits per head | Native start symbol in place of token zero, one or four exact keys | [Calibration profiles](generated49/cal49.csv), per-head maps in `*_layout49.csv` |
| Attention | 24 WikiText-2 test segments | Compare joint reconstruction before and after restoring the first 4 or 64 keys. Refit separately for four. Aggregate over readers and layers within a segment. | [Joint KL](generated49/attn49.csv), [layer profiles](generated49/layers49.csv) |
| Stored prompt | Every token after position zero, including all 128 scored targets | Cross calibration start and evaluation start at 512. Test matched starts at 512 and 8,064. One paired unit is a prompt. | [Table 4](generated49/opening49.tex), [matched contrasts](generated49/effects49.csv), [interactions](generated49/interactions49.csv), [crossed starts](generated49/cross49.tex) |
| Rolling Exam | Same text history for all 447 targets in each of 128 packs | Insert BOS before the first word and shift block boundaries by one token. Decode each method's own history. | [Results](generated49/rolling49.tex), [interactions](generated49/rolling_interactions49.csv), [rounding check](generated49/rounding49.csv) |
| Binary grid | Identical Exam targets, two bits per channel on average | Replace one-bit means with extrema, then reoptimize the map under the new grid. | [Effects](generated49/binarytests49.csv), [donor shares](generated49/binary49.tex) |
| MMLU-Pro | 560 new questions shared by both models, 40 per subject, the same prompt within each model | Two demonstrations, native BOS, 512 compressed tokens and 1–64 live tokens. Score A–J under twelve codecs. | [Answers](generated49/task49.csv), [McNemar tests](generated49/accuracy49.csv), [answer loss](generated49/letterloss49.csv), [switches](generated49/margins49.tex) |

`ll` is Meta-Llama-3-8B and `mis` is Mistral-7B-Instruct-v0.3. `bos=1` uses the checkpoint's beginning-of-sequence token. `train` is the start used in calibration. `fitkeep` counts the exact keys during calibration and `keep` counts the exact keys during evaluation. A uniform map has no calibration start. `rest` hashes the tokens after position zero. The rolling experiment hashes only the targets. `Mass` denotes Paired, `Raw` denotes MSE, `First` denotes First K and `BF` denotes BF16. Raw losses and KL are in nats. NLL savings use baseline minus Paired, while accuracy effects use Paired minus baseline. Test families are identified by the output file and `family_n`.

The key-only overlay restores positions 1–3 after quantization. It costs 768 bytes per layer and KV head for every compressed method in that row. It leaves the original labels in storage. Comparisons condition on the same number of protected keys. The 64-key intervention edits attention logits for diagnosis only.

## External codecs and the budget

[Table 3](generated49/matched49.tex) appends the original MixKVQ results to the shared-value comparison from stage 42. At a prefix length of 512, `MK` retains one four-bit key channel to accommodate the 40-byte value stream. Full MixKVQ retains 15 and uses its own values. In the additional 560-question experiment, `AK` uses AATC keys with shared values. `MXV` keeps all 15 MixKVQ four-bit channels and uses shared values at **83.97 bytes** per token per head. It is an above-budget control. The other fixed-budget codecs target at most 80 bytes. The 280-question zero-shot set supplies demonstration candidates. Its questions are excluded from the 560 test IDs.

## Fresh GPU runs

Start from a separate copy of `experiments/` prepared for stages 38–42. Follow [the stage protocols](../README.md) and [the checkpoint guide](../../docs/reproduction.md#fresh-gpu-measurements). Use local checkpoints, WikiText-2, GSM8K and MMLU-Pro. Set `MATH32` and `DEFECT_ROOT` as in the earlier drivers. Stage the per-model constants, DEFECT fits, original maps, the question index and the pinned external modules. Stage 41's `fit41.py` creates the local ChanMix profiles, AATC transforms and bit allocations. Use only locally generated fits.

From the repository root, with both absolute model paths available, run

```bash
bash experiments/revision/run_gpu.sh ll "$LLAMA_DIR" "$MISTRAL_DIR"
bash experiments/revision/run_gpu.sh mis "$MISTRAL_DIR" "$LLAMA_DIR"
```

The second model directory supplies the other tokenizer for eligibility checks. Outputs go to `experiments/measure49/`. The archived measurements stay in `experiments/revision/measure49/`. To compare a fresh run against the original predictions, use

```bash
python experiments/revision/audit49.py --raw experiments/measure49
```

The fresh-run mode omits the archived file hashes and writes to `build/revision-fresh/`. The original prediction checks remain strict. Batch size, attention backends, GPU and library versions can change floating-point rounding. Stored-prompt tests use batch four at 512 and batch one at 8,064. The Exam control replays both the historical midpoint grid and the integer-label decoder.
