# Does Better Attention Mean Better Predictions?

This directory contains measurements for the five-checkpoint study of KV-cache error propagation. The complete release is self-contained for CPU analysis. No model, dataset download, credentials or GPU are needed for the numerical audit.

## Verify the released tables and figures

From this directory, with Python 3.12 and NumPy 2.x installed, run

```bash
python verify50.py
```

The verifier checks input hashes, solves the three within-head objectives independently, rebuilds the budget-pooling maps, reruns the paired tests and compares the numerical results and LaTeX rows in a temporary directory. It regenerates both figures from the prompt-level records. Randomization uses 100,000 sign draws and seed 502026, or enumeration with up to 20 units. Answer comparisons use exact two-sided McNemar tests. Family sizes and adjusted probabilities are in [paired50.csv](generated50/paired50.csv) and [letters50.csv](generated50/letters50.csv).

To regenerate directly in a working copy, run

```bash
python plots50.py
```

## Find a result

| Paper measurement | Raw files in measure50 | Analysis or figure |
| --- | --- | --- |
| Clipping and four protected tokens | *_grid512_50.csv, *_layers50.csv | clipdata.tex, readoutdata.tex, inversion50.tex |
| Repair interventions | *_grid512_50.csv | repairdata.tex |
| Held-out layer changes | *_intervene50.csv | transferkl.tex, transferloss.tex, policykl.tex |
| Original sign reversal | prefix37.csv, *_jointpanel.csv, q25_audit*.csv | legacydata.tex, previous50.csv |
| Width assignment and pooling | *_plan50.npz, *_maps50.csv | verify50.py, pooldata.tex |
| Matched short and long prompts | *_grid512_50.csv, *_long8064_50.csv | mapdata.tex, fidShort.tex, fidLong.tex, wins50.tex |
| Rolling likelihood | *_exam50.csv | examdata.tex, sameExam.tex |
| Complete encoders and substitutions | *_codec512_50.csv, *_codec8064_50.csv | fullShort.tex, fullLong.tex, swapShort.tex, swapLong.tex |
| Matched external calibration | *_freshmaps50.csv, *_fresh512_50.csv | refitShortloss.tex, refitShortkl.tex |
| Step-by-step GSM8K, RULER | mini_gsm50.csv, mini_extended8192_50.csv, mini_uuid8192_50.csv | switchdata.tex, extension50.csv |
| Calibration overhead | *_profile50.csv | bench.tex |
| Legacy calibration and systems checks | *_choice49.csv, *_512_*suffix49.csv, *_bench43.csv, *_runtime43.csv, uuid39.csv | allchoice50.tex, cross49.tex, speed46.tex, runtime50.tex |

The suffixes mini, q25, q38, mis and ll denote Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct, Qwen3-8B, Mistral-7B-Instruct-v0.3 and Meta-Llama-3-8B. BF is BF16. Gain0 and Gain4 denote full grids with zero or four restored opening pairs. Clip admits the additional radius. Repair4 restores extrema and Shift4 shifts that mask by 13. In the crossover, PMV uses Paired keys and MixKVQ values. MKV uses MixKVQ keys and the common Hadamard values. AK and CK use AATC and ChanMix keys with common values. The unmodified historical measurements keep their original labels. In the opening and timing controls Mass denotes Paired, First denotes Fixed and Raw denotes MSE.

The raw columns loss and kl are in nats per token. The paired table uses method minus reference. Most differences are multiplied by 1,000. Native key and projected errors are raw squared errors or relative squared errors. Accuracy differences are percentage points. Text tests aggregate equally over prompts. Each method sees identical tokens within a checkpoint and condition. The matched and rolling protocols use different prediction sets. Do not combine lengths into a larger sample.

## Recompute on GPUs

Use a separate checkout of the full code repository. For the standalone supplement, place this directory at experiments/revision50. See the repository's experiments/README.md for the checkpoint paths and the original dependencies for stages 18, 25, 37, 39 and 41. The reference GPU harness uses PyTorch, Triton, Transformers, tokenizers, NumPy, SciPy, scikit-learn, PyYAML, safetensors and PyArrow. The checkpoint weights, benchmark texts, model-dependent fits and third-party source checkouts require their respective licenses and are separate inputs. Use only trusted local calibration artifacts.

Stage the test and validation WikiText parquet files, GSM8K test parquet, MMLU-Pro pool and pro10_sample.csv in experiments/. Use the repository's fetch39.py and get41.py in that directory for the pinned upstream modules. Provide DEFECT_ROOT with the upstream optimizer and kernels. Build the original pair codebooks, constants and fitted external transforms as described for fit18.py, origin25.py and fit41.py. The frozen external comparison reuses the original fits. refit50.py creates separate matched-opening ChanMix and AATC artifacts and never replaces them.

From the repository root, supply a local checkpoint directory for each tag. For example,

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/revision50/run_gpu.sh ll "$LLAMA_DIR"
```

Run once per tag on a compatible CUDA device. Requests for the same checkpoint should share one staged working directory. The launcher creates experiments/measure50/ outside the archived inputs. The plan, profiles and GPU results are separate from the historical CSVs. Copy fresh measurements over corresponding files only in a separate analysis copy and run plots50.py there. verify50.py is for the published hashes. A different precision backend can change greedy paths. The original continuation check requires an exact match to the truncated output digest before extending the prefix. Temporary reconstructed token IDs stay in the working directory and are excluded from the release.

The within-head study uses eight formatted WikiText validation segments of 512 tokens. All rerun likelihood scores use the model's own start token or chat opening. The historical opening substitution, answer-choice and systems controls retain their original protocol. The objective in the cross-head ablation is quadratic. The full allocation uses the exponential score. Only the two complete MixKVQ and Paired formats participate in the capped comparison. The off-budget crossovers are diagnostic.
