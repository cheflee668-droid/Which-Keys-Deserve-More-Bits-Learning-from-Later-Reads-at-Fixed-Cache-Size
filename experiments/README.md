# Tracing Errors in Quantized KV Caches

See [revision50](revision50/) for the current five-model study, exact CPU checks and the GPU driver. For example, run python revision50/verify50.py from this directory.

## Earlier reproduction stages

Which Keys Deserve More Bits? Learning from Later Reads at Fixed Cache Size

### Previous release

The main text follows the clipping intervention, the fixed map, the matched study of key encoders, the head budget experiment, answers and system cost. The checkpoint list is in Appendix A. Use tests43.csv for the 1,023 paired comparisons. The preceding 841 comparisons retain their original family corrections. The 182 additions cover 84 comparisons per context length and fourteen MMLU-Pro contrasts. Each row reports its own comparator and method. A positive difference favors the method. Column holm_all adjusts all 1,023 tests as a sensitivity analysis. The tests overlap in prompts and purpose. The manuscript identifies each family separately.

### Important timing correction

Use performance43.csv and the raw timings in measure43 for all full-model speed claims. Earlier packed decoding measurements from stages 39 and 42 and any tables based on them are superseded. The old benchmark supplied token IDs as a dtype template for rotary coefficients. Current runs use BF16 tensors, check the rotary coefficients and compare packed attention to dense reconstruction. Older timing artifacts remain in the historical verification chain only. The CPU checker replays those archived summaries so previous files can be audited. Do not combine the superseded measurements with the new ones. The original quality evaluations already used floating-point rotary coefficients. Each of 740 common-prompt examples reproduces the earlier BF16, First K and Paired NLL and output KL exactly. The two original Paired answer runs also reproduce all 560 correctness indicators.

### Reading the new results

- measure43 contains six calibration files ending in curves43.npz. Array costs is indexed by context (16 short or one continuous), score (squared residual, quadratic read cost, flat quadratic), layer, KV head, channel, and width from one through five. The same token hash and an independent formula check are included. Run dp43.plans on costs to recover the maps. Curves are sufficient to rerun both dynamic programs. curves43.csv describes budgets. The top layer uses zero-based indexing in CSV and one-based ordinals in the appendix.
- The twelve score43.csv files give 128 short and 20 long suffix losses per model per policy. The prefix consumes 512 or 8,064 tokens. We score 128 next-token targets. The original exponential Paired map uses eight calibration segments. Head2 is a separate quadratic fit on sixteen segments. Fixed2 is First K. Head, Layer and Pool move bits within a head, within a layer and across all heads. Raw and Flat are reconstruction and uniform-position objectives. Long keeps the 8,192 tokens and 112 query indices but allows cross-segment attention. Scores include 2, 3 and 4 mean key label bits. With values and metadata the rates are 5, 6 and 7 bits per pair. scores43.csv reports NLL and forward output KL in nats and question accuracy as a fraction. New paired test rows report differences in millinats or percentage points.
- The two choice43.csv files use the original 280 questions per model. Compare the ten answer logits. Mass is Paired. The scope trials do not measure free-form generation. The independent GSM8K and RULER generation experiments are in measure42 and measure39.
- bench43 and allcodec time packed, single-device, 64-token decoding after an 8,128-token prefill. The paired method here is the fixed-head layout. The two runtime43 files use one dense decoder with a measured prompt transformation. Pool is timed only on this path. The common buffer removes differences between read kernels. It does not demonstrate packed serving speed. Prompt and model are resident, with one warmup and five trials per setting. The Mistral implementation retains only the tensors needed by each conversion to fit on the device. Absolute times depend on machine load. The archived hashes are diagnostic.
- The results package contains the CSV summaries in its root. The program package has the matching reference files in published43. Run python verify.py from a fresh extraction of the program package with Python and NumPy. It validates the manifest, regenerates the earlier evidence, solves the allocation problem again and verifies the numerical tables and tests. The verification needs no weights or GPU.
- For GPU runs, use a separate working copy with local models and the dependencies from the historical stages, including the public codec packages, calibration maps, data and model-specific constants. Run bash run43.sh TAG CHECKPOINT. The q32 checkpoint uses Qwen/Qwen3-32B at revision 9216db5781bf21249d130ec9da846c4624c16137 and needs sufficient host memory for layer streaming. It needs no historical Paired map. Keep the earlier archives intact. For a clean GPU rerun move the archived measure43 directory outside the working copy first. Timing and bitwise equality may vary across hardware or software versions. No weights or credentials are distributed.

## Historical protocols

The numbered stages below describe the original analyses. Their paper table numbers apply to older drafts. The corrected timing instructions above take precedence.

## Stage 42. Matched codecs and answer generation

The prior tests42.csv gives the first 841 comparisons. The 629 earlier tests retain their family adjustments. The pooled Holm correction has been recomputed for all 841. Positive savings favor the method column. In the Qwen value swap family that column is BF16. The signed differences in the swap table are compressed minus BF16. The method column for the remaining new tests is Paired. NLL and forward output KL are in nats per target, differences are in millinats, and accuracy differences are in percentage points. SD uses n minus one. Families for the new NLL and output KL tests contain 35 and 50 contrasts per length. The value swaps have 16 contrasts. The two new retrieval families have eight tests each and math has ten. Measurements reuse prompts across contrasts.

- Table 3 uses measure42/*_common42.csv and *_long42.csv. First, Raw, Flat, Weighted and Paired share the value stream and key representation. Raw optimizes the reconstruction curve. Weighted is Quadratic. CK, MK and AK denote ChanMix keys, adapted MixKVQ keys and AATC keys with the same value stream. The unmodified key allocations on their original value streams have their full names. MK uses the released selection and quantization with a different bit split, plus a lossless packer. See Appendix I. bridge42.csv contains the three signed contributions for every codec, model, length and metric. scores42.csv includes both sources individually. KL always uses the entire vocabulary when the metric in this file is kl.
- Appendix J uses auditrows42.csv for the mask and stream checks, sites42.csv for layer substitutions and direction42.csv for the error reversal. Layer numbers in code start at zero. In the three raw local files, the generic New prefix marks the independent intervention code path. Filename and SHA-256 determine the sample. local uses the original short prompts, localnew uses the disjoint short sample, and locallong uses the original long prompts. Only26 and Flip26 replace the BF16 values at layer index 26 by the decoded values and by the reflected values. Clean26 restores native values there in MixKVQ. Swap26 puts the same affine values into Paired at that layer. Neither the layer scan nor the sign reversal changes any primary map. These are descriptive interventions.
- Appendix K uses *_gsm42.csv, ll_extend42.csv, *_ruler42.csv, *_peak42.csv and *_bench42.csv. Mass denotes Paired. Short method names refer to the maps above. GSM stores output digests and numeric predictions. RULER stores generated strings and reference answers. The quality runs reconstruct tensors. The packed timing runs use physical buffers and resident weights. Timing units are seconds, aggregate tokens per second and allocated bytes. An infeasible BF16 batch has no timing record.

## Verification and replay

Run python verify.py in a clean extraction of the Experiments archive. Verification is offline and requires the Python dependencies described below. The CPU pass checks row identities and budgets, pairs the original losses and independent new passes, scores the retained RULER strings, verifies length checks, computes paired tests and reproduces the numerical tables. It does not regenerate GPU predictions. The published42 directory holds reference outputs and generated42 receives the new pass. The Results archive contains the raw data and summaries without the program sources.

For a GPU rerun use a working copy with the earlier model inputs, local datasets, verified external modules, maps and fitted transforms staged as described below for stages 39 through 41. Preserve the original archive for comparison. Use bash run42.sh TAG CHECKPOINT with each of mini, q25, q38, ll and mis. Expose two CUDA devices for the Mistral run and put the larger free device first. Its split generation driver needs two devices, while throughput tests run on one device. Stage the verified RULER source files under public39. Use a fresh measure42 folder for a new run. The 8K timing pass stages native and packed prompts in host memory. GPU kernels and timings depend on hardware and library versions. The strict equality tests across runs require the same software stack and hardware. No model weights are included.

## Stage 41. Position weighting and the common prompt comparison

The preceding tests41.csv reports the earlier 629 paired tests. The first 494 retain their within-family corrections. The pooled correction is recomputed over all 629, including both source and mixture questions. Positive savings mean the method column has a lower loss than the baseline column for the new rows. All losses use natural logarithms. Absolute NLL is in nats per target. Paired differences use millinats per target. Sample SD and variance use n minus one. Source-specific tests use 30 contrasts per length, equal-mixture tests use 15 per length, single-layer and complement tests use ten per domain and the extra story controls use 15. Twenty and ten prompt tests enumerate all signs. Other new tests use 100,000 random sign vectors with the seed specified in audit41.py. The inference unit is a prompt or pack. Different comparisons on the same texts are dependent.

### Reading the data

- measure41 has 35 raw CSVs for five checkpoints. In the Experiments archive the summaries are under published41. In the Results archive they are in the top directory. Run python verify.py in a clean extraction of Experiments. This CPU check verifies file hashes and regenerates prior and new tables from the records. It needs the dependencies listed below and no downloads or checkpoints. For this stage alone after verification use python audit41.py.
- The suffix data use matched41 for T=512, long41 for T=8064, tuned41 for the higher-rate long MixKVQ and a duplicate BF16 check. The joined BF16 entries must agree exactly, including the full token SHA-256. Short and long packs start at offsets 81920 and 123000 in WikiText-2 test or the GSM8K worked-solution stream. Each pack uses T+129 tokens. The last 128 labels follow the first live query. This experiment reads a fixed BF16 prefill. It is separate from the rolling 8K experiment and its grouped targets. No speed comparisons between these three upstream implementations were made.
- See compact41.tex for Table 3, comparison41.tex and effects41.tex for the source-level tables. In scores41.csv the 8064 mixture uses MixKVQ (long budget), while per-source results also include the configuration with the original split. ChanMix denotes FP16 metadata. f8status records the first nonfinite group as layer, batch start, K count, V count, maximum absolute K and V. A failed FP8 run has no loss rows for that configuration. The primary comparison uses ChanMix FP16 for every model. budget41.csv reports total sealed bytes per request including scales, padding and per-prompt channel maps. The live suffix, static parameters and workspace are separate.
- maps41 stores the ChanMix widths and permutation and both AATC latent width maps. Codec profiles use the same eight WikiText validation segments as Paired. MixKVQ uses queries of the compressed prompt only. The released code paths are pinned below. We use a common layer-streaming wrapper, the released numerical routines and rate-specific configurations. AATC uses our reversible bit-plane serialization around the released quantizer. ChanMix gets per-layer range profiles with zero extra high-precision heads. The MixKVQ reader uses its reference reconstruction path. See Appendix H for details.
- sites41 stores 24 native pack means per source and layer. In layers41.csv and positions41.csv, joint KL differences and their components are in millinats per read. Probability masses are multiplied by 1000. Gaps and prices are raw calibration costs. Relative is a fraction. Layers start at zero. forecast41.py takes only the earlier grids from measure38 and measure40. focus41 stores the full, uniform, top quarter and complement interventions on Stories. one41 uses the first 128 rows per method for Exam, the next 96 for Math and the final 96 for Stories. The verifier pairs the earlier outcomes by source ID. The binary names Mass and Flat denote Paired and the uniform objective.

### GPU replay

Use a separate working copy with the earlier checkpoint and corpus inputs including the DEFECT fits, model constants, pro10_sample.csv, Tiny1600.txt.gz or data/TinyStories-valid.txt, the MATH32 file and the worked-solution parquet. Follow the stage 38 and 40 setup for DEFECT_ROOT and MATH32. The hardware runs used layer streaming and RTX 3090 GPUs. The upstream numerical imports also use Triton and scikit-learn. Run bash run41.sh TAG MODEL_DIRECTORY for each of mini, q25, ll, q38 and mis. The runner requires the earlier measure38 layout and measure40 cost files. Run the CPU verifier first in a clean extraction to preserve the original records. Replaying model kernels can change low order digits across platforms.

The driver calls get41.py to fetch and hash the eleven source modules in pins41.json. To work offline stage the same verified files in official41 and skip that command. No project weights or third-party source archives are bundled.

- [ChanMix](https://github.com/cxiliao/ChanMix/tree/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6) uses load_channel_bit, update_cache_triton_v1 and get_cache_triton_v1.
- [MixKVQ](https://github.com/ZeroNLP/MixKVQ/tree/f9c08bcb9bbcc295d11a33ed30716f9a3bd0d603) uses MixKVQManager.ingest_prefill and its compact cache reconstruction.
- [AATC](https://github.com/HannahLaus/aatc-kv-cache-transform-coding/tree/70e406a81566647f51ee1a89018b3609c4873135) uses from_linear_whiten, the distortion statistics and integer allocation routines and the per-dimension quantizer and dequantizer.

## Stage 40. Loss and position controls

The earlier tests40.csv reports the preceding 494 paired tests. Stage 39 covers the earlier 364 tests. The new 130 compare the objectives in Section 4 and Appendix F. Column method identifies the reference. For the new rows, saving is baseline minus reference, in millinats per token for NLL and per reader for KL. The two raw means, SDs and variances of absolute losses in scores40.csv are in nats. The SD and variance of a difference use its reported units. Each Holm adjustment in holm is within a family. The sensitivity column holm_all pools all 494 p-values. Earlier files ending in 39 preserve the historical analysis. The precision map called Mass in raw files is Paired in the paper. Weighted means Quadratic. Exact means exact single-channel KL. Flat and Shift modify calibration weights only. Fisher centers before summing over readers.

| Question | Numerical input | Source of observations |
|---|---|---|
| Which widths change? | widths40.tex, maps40.csv | measure38 layouts and measure40 costs by head |
| How well is each whole head preserved? | jointrows40.tex, joint40.csv, jointapprox40.csv | measure40 joint records |
| What happens during decoding? | effects40.tex, scores40.csv, tests40.csv | measure40 paired with measure38 short panels and measure38/39 8K windows |

### Data and verification

The Experiments archive contains code and records. Run python verify.py from its extracted root for a CPU-only rebuild. The script checks the manifest, previous stages, numerical identities, dynamic programs, budgets, dataset pairings and reported results. The new observations are the 25 CSVs under measure40. The generated summaries are under published40. To rerun just this stage, first run the full verification once to regenerate generated39, then run python audit40.py. The Results archive is a data-only alternative with the same raw observations and top-level summaries.

### Replaying on a GPU

Follow the earlier checkpoint and input setup. Use a separate working copy. Set MATH32 and DEFECT_ROOT as in run38.sh. Supply the corresponding local model directory, the exact WikiText-2 validation and test parquet files, pro10_sample.csv, the examination pool and the 8K continuation inputs referenced by mread37.py. Use bash run40.sh TAG MODEL_DIRECTORY for each of mini, q25, ll, q38 and mis. This reruns the stage even when the delivered raw files already exist. It requires the earlier measure38 channel layouts. For an additional check, re-run run38.sh and run39.sh in a fresh study directory following the notes below. suite40.py is the resumable driver used to schedule the same jobs. It skips files already present. Its default order is fit, exam, math and tail. For the attention test invoke python suite40.py TAG=MODEL_DIRECTORY joint.

The original cost and width calculation is repeated on the same calibration tokens. score40.py requires exact agreement with the original Mass and Weighted maps before writing the new maps. In the compact cost CSVs a row encodes one head and rule. The bits field starts with w and contains 128 digits. The cost array has shape 128 by 3 in ascending width order. The earlier Weighted records omit a global factor of one half, restored in audit40.py. The earlier and new maps are compared on identical targets. All readers use native attention over the full visible prefix. Only positions preceding the active block can have nonzero logit error. Shift rolls the weights by 13 sealed tokens. The first token retains its probability and has zero residual in the unmodified distribution. jointapprox40.csv compares joint second moments with joint variance on the Paired map. The target for this calculation uses the same combined linear RoPE displacement as the two proxies. MAE is computed over segment averages in nats. The whole-head table additionally includes final rotary rounding. The native-state validation uses 24 WikiText-2 test segments separate from calibration. Its unit is one segment, never an individual query or layer.

## Stage 39. Earlier decoder comparisons

The main text ends on page 8. Source stems below link the typeset numbers to their generators. Earlier stage notes document the experimental sequence. Use tests40.csv for the expanded comparisons and corrections.

| Location | Data files |
|---|---|
| Main text | sinks37, primarydata39, longmainrows39 |
| Appendix A | endpoint24, models27, boundary30, pro28 |
| Appendix B | screen28, empirical36, impact30, binary30, fixed30, four37 |
| Appendix C | absolute39, diff38, mathpanel38, same38, shape38, ranking38, extdata39, external39 |
| Appendix D | switch37, trace32 |
| Appendix E | dense36, grade37, budget37, direct39, long39, longdiff39, calibration39, span39, rulerdata39, writesdata38, timing39 |

## Reproduction

Use a clean directory for the Experiments archive. Run python verify.py for the full CPU audit. It checks hashes, rebuilds earlier assignments and runs audit39.py. This comparison uses the released raw outputs instead of executing untrusted downloaded code. No model or public repository is required to verify the numbers. The table inputs live under published39. Raw outcomes from the extension live under measure39. The Results archive includes observations and machine-readable summaries. For the current analyses look for these files.

- tests39.csv gives paired differences, sign counts, sample variance, two-sided tests and the Holm corrections. NLL differences use millinats per target, baseline minus Paired. Task differences use percentage points, Paired minus baseline. The RULER variable-tracking unit is the fraction found in a prompt. The interaction uses the change from the last 8K to a 32K input predicting exactly the same ending. The calibration comparison uses the original map as the reference. In the family column, Exam cache, Exam allocation and Math retain the original correction scopes for Table 15. New codec checks form two further families. The Choice, Color and Long families have been recomputed for the full set of models.
- scores39.csv contains absolute scores with sample deviation and variance. recovery39.csv gives the unrounded numerator and denominator for First K gap recovery. domain39.csv separates the two original 8K sources. calibration39.csv summarizes the equal-size refits. letterforms39.csv audits answer-token spacing on the base Llama checkpoint. timing39.csv reports the joint comparison with HQQ and KIVI. The earlier timingpilot39.csv is a run without HQQ.
- The identifier audit in uuid39.csv checks generated outputs against the original hashed prompt. The sources of external components are recorded with file hashes in fetch39.py. The GPU replay uses the original pretrained checkpoints, previous precision maps, datasets and DEFECT artifacts described below. Install PyYAML, tqdm and tokenizers alongside the original runtime. In a separate working copy, use bash run39.sh TAG MODEL_PATH after preparing the prior assets. Use the same tags as run38.sh. This runner fetches the upstream code and verifies its digest before import. GPU timing and loader order vary by machine. Use a fresh measure39 directory for new runs because span and generation jobs resume from their prior outputs. The driver replays both prompt sizes serially. In the reported run the shorter matched suffix jobs were also scheduled independently with matched39.py.
- Public benchmark text is generated from source. RULER uses the two named tasks at 8192 and 32768 limits on mini. Files contain prompt hashes, lengths, synthetic targets and completions. The generator adapter removes imports for unused essay and word-list modes and supplies tokenizer and JSONL adapters. It keeps the task generators, task configurations, answer prefixes and metrics. The two 32K shards use the same example order and disjoint indices.
- For GPU inputs, lengths, prompt formats, score units and replication conditions, see the manuscript and the experiment-stage notes below. A separate running copy is recommended because model execution writes data files that are fingerprinted in the original archive.

## Stage 38. Replaying the frozen maps

For CPU reproduction unpack the Experiments archive in an empty directory and run python verify.py there. Run the entire verifier at least once before calling audit38.py directly, since the latter uses earlier generated controls. Its output goes to generated38. The Results archive includes the same raw observations and all new CSV summaries. The Figures archive regenerates the eight figures from these data. The raw files contain no weights.

- tests38.csv uses millinats for baseline NLL minus Paired and percentage points for Paired accuracy minus baseline. Positive favors Paired. Means and standard deviations of each method in the same file are in nats or fractional accuracy. All variance columns use the sample denominator. Each row reports the experimental unit count, family, family size, two-sided p and Holm-adjusted p. The holm_all column additionally combines every Paired test across tasks, including exploratory controls. scores38.csv includes the absolute scores. Use the task and family names to distinguish the two calibration samples.
- Mass is Paired. Weighted is Quadratic. Raw is MSE allocation. Rank sorts by calibration MSE at two bits using the number of promotions in Raw. Matched sorts by the same MSE using the Paired counts. MSE is Min-MSE exception selection. First and sinkK refer to First K. Odds is Keys. D64 is the global 5.5-bit allocation per rotary pair with 64-scalar value groups. D32fixed keeps the 5-bit allocation per rotary pair but replaces the value path. The same suffix denotes the alternative calibration. Do not pool its scores with the original calibration.
- maps38.csv and gap38.csv give assignment checks and the retrospective Energy excess under the quadratic score. Each layer and head has its own 128 entries. A width of three always has a width-one partner. The CPU check recomputes the optimum from all three costs. The GPU check compares decoded keys in a separate physical codec.
- systems38.csv gives record bytes, peak incremental allocation, retained probe bytes and physical map bytes at batch one. speeds38.csv reports full greedy decode throughput on the small model and a numerical reader check. Timing depends on other GPU work and the implementation.
- On GPU first reproduce the calibration files and datasets in the earlier stages, including run37.sh, the reference DEFECT fits and pro10_sample.csv. Set MATH32 and DEFECT_ROOT as below. Run bash run38.sh TAG MODEL_PATH with each of mini, q25, ll, q38 and mis using the same Python environment. The driver regenerates this stage only. Run in a fresh copy for GPU replay, since it creates new timing files and the verifier checks the archived hashes. The retrieval unit is a prefix, not a suffix. The long continuation test uses a different stream with no inserted facts. The two GSM continuations check the original decoded prefix hash before extending the limit.

## Reproducing the evidence

Unzip Experiments and run python verify.py in that directory on CPU. It checks the manifest, regenerates the tables from individual observations, and compares them with the published files. The Results archive is a data-only companion. The Figures archive gives the plot sources. No checkpoint weights are included.

- generated37/tests37.csv reports left minus right, multiplied by multiplier. A positive value means higher loss for the left method for NLL and KL, more correct answers for points. Absolute NLL uses nats per token. Differences use millinats per token. KL uses millinats per read. Task differences are percentage points. For scores in the paper, read the subtraction in each caption. In prefix change, gap means Gain+ minus Gain at the given number of protected positions. In lag change, saving means the conditional KL of Min-MSE minus that of Keys at the given block distance. SD and variance use the sample denominator. The tests use paired units and Holm correction within family.
- prefix37.csv holds unprotected and protected decoder results for all six encodings. sensitivity37.csv holds native-state diagnostics on the same segments and protected MSE. The reader-shift check uses the native files in measure37. In raw files Plus means Gain+, Min or MSE means Min-MSE, Odds means Keys, and sinkK or First means First K. For the two adaptive methods First K is used for the first block. An extra protected prefix is a diagnostic intervention with its own byte charge. It is not a fixed-rate codec.
- scores37.csv combines the four original model runs with the Mistral extension. acc37.csv evaluates independent ten-choice prompts. anchor37.csv compares separate and paid prefix records. retrieval37.csv evaluates one generated token per question with compressed prefill. transitions37.csv gives the two directions of answer changes. matched37.csv compares native and compressed histories for the same ticket prefixes. No task is scored by treating teacher-forced NLL as answer accuracy.
- For a fresh GPU run first follow the original input staging, checkpoint, validation-mean and codebook instructions below. Set MATH32 and DEFECT_ROOT as for run36.sh. Run bash run36.sh TAG /path/to/checkpoint for mini, q25, ll and q38. Run bash run37.sh TAG /path/to/checkpoint for mini, old, q25, mis, ll, q38 and q14. The additional panels, tasks and controls are selected automatically. Use a separate work directory for new observations and clear any earlier partial experiment outputs before starting a new configuration. The bundled observations come from shared RTX 3090 cards. Floating point results may depend on the batch and GPU environment.
- The 48 new raw files in measure37 contain per-layer, per-window or per-task observations. Decoder controls use batches of two and the matched KL experiment uses three sequences per batch. New task data use 280 MMLU-Pro questions per model and 24 prefixes with 16 reads per prefix. The timing study on two Qwen2.5 models remains a separate packed-kernel experiment.
- In measure36, lag suffixes 1, 8, 32 and 96 are in blocks. Unsuffixed columns are full causal KL. generated36 includes per-method means and variances, head and split ablations, fixed-value controls, the empirical CDF audit and measured memory. The earlier effects files use baseline minus writer. These are distinct from tests37.csv.

## Adaptive extreme protection at write time

The stage 32 folder, measure32, contains 43 CSV files. Identifiers mini, q25, ll and q38 refer to Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct, Llama 3-8B and Qwen3-8B. The shorter panels and Appendix C use these observations and matching reference rows in the previous stage. A positive difference is a saving for the method subtracted. NLL differences on the four text panels are millinats per target. The prediction task on question text measures next-token likelihood. The long ticket task explicitly tests answer accuracy.

- Odds is Keys, our causal exception rule. Rank is K-error with the same exception count. MSE is the independent direct comparison Min-MSE. GainRank ranks by observed error saving at the matched count and is an additional control in quota32. Joint uses both Keys and adaptive values. vRank is V-error, with Keys and value tokens ranked by original MSE. vOnly is Values. sinkK and sinkKV are fixed First K and First KV. F is Full. D64 uses the DEFECT codebooks. ref is the native reference.
- The model files with text3221, story3221, math3221 and exam3221 contain the Original, Stories, Math and Exam observations respectively. Files with a V add adaptive values. Exam has all methods in one file. The analysis pairs by example, checks for duplicate IDs and keeps the original text parents together. See pairs32, controlled32 and effects32 for direction, uncertainty and tests. Math informed development. Exam excludes the earlier question sample. The family for Joint has 20 comparisons per panel. The family isolating key changes has 16 per panel.
- future32 compares the conditioning probes with actual later queries on fixed keys. needle32 and joint32 use shared prefill and 12 prefix clusters per checkpoint. ticket32 and movetest32 summarize these outcomes. write32 isolates packing. run1_time32 and run4_time32 record greedy decoder measurements. timing32 compares methods within each timed round. absolute32 reports aggregate tokens per second. transfer32 counts positive layer means at the next block, with a leave-one-layer-out check. D64 has a packing measurement only in this stage. The payload counts cover sealed blocks. Expanded numerical evaluation and unsealed workspace use additional memory.

## Replaying this stage

For analysis of the recorded observations, run python verify.py in the unpacked Experiments folder. It checks the manifest before regenerating all stages, including audit32.py. A single BLAS thread is sufficient. This needs no GPU or external data.

For new GPU measurements, stage the files and checkpoints described in the earlier sections in a separate writable copy. Prepare the four original DEFECT fits, the calibration constants, the TinyStories source and pro10_sample.csv from the earlier benchmark. Set DEFECT_ROOT to the pinned repository and MATH32 to the absolute path of the HuggingFaceH4/MATH-500 test.jsonl file at revision 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be, SHA-256 35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132. Use the same WikiText-2 and MMLU-Pro data as the preceding experiments. Run for each model in turn, for example

    bash run32.sh q25 "$MODEL_DIR"

The scripts write new CSVs alongside the code. Do not mix partial runs or different software stacks. Copy exactly the 43 files matching the names in measure32 into a fresh observation directory. With earlier analyses available in the generated directories, run

    python audit32.py . /path/to/replayed-observations /path/to/new-analysis

The packet tests are python pack32.py and python vpack32.py in the GPU environment. bench32.py compares sampled packed reads with direct attention on explicitly decoded tensors. The driver runs the numerical experiment and the packed inference measurement separately. Relative timings vary with GPU load. The entries below describe the earlier phases, retaining their file names. Current table and figure numbers are in the LaTeX archive.

## Additional experiments and primary comparisons

The previous raw folder measure31 has 25 CSV files. Model IDs mini, old, q25, mis, ll, q38 and q14 follow the order of the paper. All loss units in raw observations are nats. Difference tables convert NLL to millinats per token except retrieval, where changes in answer and continuation NLL remain in nats. Absolute accuracy uses counts. Native-activation statistics and full causal decoder runs have separate denominators.

- sweep3121_text contains 22 methods on 24 short segments per checkpoint. B, I and O move both pairs of levels, the inner pair, and the outer pair. V varies value endpoints around zero. A suffix 79 denotes the analytic radius, all other suffixes are percentages. NF is the four Gaussian quantiles in Appendix B. F is Full and also V95. V100 is the value reference. The four repeated anchors are checked against the earlier same-grid measurements. Figure 6 uses sensitivity31 and curve31. Test files report signs, mean differences, paired SDs and percentile intervals.
- count31 checks the original selected reconstruction and counts groups choosing the smaller radius on native states. counts31 reports the rate and the decoder penalty by model. leave_one_out31 drops one model at a time. The decoder losses originate in paired30. The selection rates do not describe evolving decoder states.
- confirm3121_text contains 13 conditions on 128 separate TinyStories documents per checkpoint. M denotes value contraction about the midpoint. The story test family has 44 contrasts. The story index refers to a tokenizer-specific selection from the same input text.
- rate3121_text contains 20 conditions for two checkpoints. Full and Inner for the reference two-bit cases come from stage 30. The mixed treatments use exactly 256 label bits per token per 128-channel key head plus endpoint bytes. Dense treatments use additional bytes. Sink and sparse interventions emulate formats. None of these comparisons provides a timing measurement.
- needle31 contains six readers on 12 prefixes with eight suffix queries per prefix and checkpoint. correct uses the vocabulary argmax. pred and answer are color indices. greedy is the vocabulary ID. NLL for the 63 continuation targets is copied to each row for a prefix, then reduced once per prefix. Each split contributes six clusters. This is a custom ticket lookup task, not a RULER score. The same logits can have ties with distinct vocabulary and palette tie breaking.
- q38_def18 and q38_def21_18_kv8_text add the Qwen3-8B fitted allocation and decoder comparison. D64 uses the 5.5-bit key-pair allocation. The other models reuse matching records from earlier stages. The earlier decoder comparison and native contraction counts remain available as controls. The PRO-KV control applies request centering in the common codec. DEFECT uses the reference fitting and packing code inside the common evaluation.

The experiments archive includes all earlier stages because the tests compare against earlier observations. Historical filenames and identifiers are preserved. The table numbers and labels in the current article are authoritative.

## Endpoint experiments

The preceding observation folder measure30 holds 38 CSVs. The seven checkpoints in paper order are mini, old, q25, mis, ll, q38 and q14. Method names are local to each recording script. All models use the same two source datasets. The 84 comparisons describe seven paired panels sharing text, not 84 independent draws.

- paired3021_text records short decoder runs. post64 and pre64 use FP16 extrema after and before rotation. both64 also uses FP16 extrema for values. The first four checkpoints reuse unrestricted Gain and Gain+ from best_0 and fit_0 in stage 29. For the other three, full and clip measure those two methods. repair, only, shift and first are diagnostic substitutions. front and next select whole groups.
- probe30 and odds30 compute layer-by-window results on native activations. Both record attention KL for Gain and Gain+. We check agreement on repeated measurements. Binary KL uses every visible key in the denominator. The top-logit swap is diagnostic.
- levels3021_text uses fixed grids. uniform is Full, contract is Both, inside is Inner and outside is Outer. These names are independent of the adaptive full and clip pair. prec3021_text tests FP16 extrema at g=64 and g=32. Only the former has a 20-byte key budget.
- long30 and longgrid30 test the initial and additional continuations (suffixes 0 and 1). task3021 tests isolated MMLU-Pro questions and streams. clock30 is a second round-trip timing run. The timing runs have different device loads. Compare within runs.
- See paired30.csv for per-window decoder NLL, tests30.csv for short contrasts, native30.csv and means30.csv for mechanism, precision30.csv for FP16 checks, continuations30.csv for all 26 windows, answers30.csv and streams30.csv for MMLU-Pro, and timing30.csv for GPU measurements. Contrasts marked first and second use first minus second in stage 30. NLL contrasts are in millinats per token and isolated hit differences are proportions.

## GPU replay for the added conditions

Run in a separate copy after staging the data, local checkpoints, input constants and DEFECT checkout as described below. In particular prepare the TinyStories input, WikiText-2, worked text and stage 25 constants, and fit the codebooks for q25 and mis. The driver fits q38. Example for one checkpoint with the model directory in MODEL_DIR and DEFECT_ROOT set to the checked-out repository.

    bash run31.sh q25 "$MODEL_DIR"

Run once per model ID. For the recorded Qwen3-14B sweep, three independent method batches of 10, 6 and 6 were joined by method in the order above. The driver runs the same batches sequentially. The decoder data batch is four. Replays resume from locally generated methods, so use a fresh copy for an independent run. For numerical verification of a new run keep the original archive intact, generate prior stages first, collect the replay observations under a separate directory, and run the following in the extracted experiment root.

    python audit31.py . /path/to/replayed-observations /path/to/new-analysis

The check enforces exact method coverage and matched pairs as well as tolerances against the archived anchor runs. Hardware and software changes can produce floating point drift. The reference verifier below uses only the published observations.

## CPU verification

Extract the complete Experiments archive into a fresh directory. From its root run these commands with Python 3.11 or later.

    python -m pip install -r requirements.txt
    python verify.py

This checks the SHA-256 manifest and rebuilds all ten analysis stages from recorded observations. The final stage runs audit32.py with measure32 and earlier derived data. The verifier compares generated32 to published32. The CPU analysis uses no GPU, model weights or external data.

## GPU replay for the endpoint study

Use a separate working copy after preparing the earlier data. Set local model paths as described below. Use one invocation per checkpoint. All scripts use their source directory for new outputs and prepared inputs. The supplied CPU records remain in subfolders.

    bash run_endpoints30.sh mini /path/to/Qwen2.5-1.5B-Instruct
    bash run_endpoints30.sh old /path/to/Qwen2-7B-Instruct
    bash run_endpoints30.sh q25 /path/to/Qwen2.5-7B-Instruct
    bash run_endpoints30.sh mis /path/to/Mistral-7B-Instruct-v0.3
    bash run_endpoints30.sh ll /path/to/Meta-Llama-3-8B
    bash run_endpoints30.sh q38 /path/to/Qwen3-8B
    bash run_endpoints30.sh q14 /path/to/Qwen3-14B

The supplied script collects the individual GPU commands for independent replay. Device and load can affect timing and floating point results. For a fresh analysis use the same 38 filenames in a different directory. Build the earlier baseline results first, then run this command.

    python audit30.py . /path/to/new_measurements new_analysis


## Adaptive writing

The key writer switches origins at block closure. All adaptive methods produce the same ten-byte record for 32 entries. Count the packed payload separately from shared vectors, request means, calibrated centers and working memory. The DEFECT control denoted D64 uses the published fitting and assignment code with its matched 5.5-bit pair allocation. The request control implements the PRO-KV first-chunk mean in the common encoder. Request-64 is its causal 64-token adaptation. The comparison covers the operations, without claiming to benchmark either external serving stack.

The paper uses these score names.

- Rank uses mse_k, the mean squared error at the first origin. Gain uses gain_k, the actual MSE improvement. End uses end_k, the reduction in endpoint error.
- Assign uses risk_k, the predicted reduction in excess assignment loss. Read uses joint_k, the predicted reduction in squared error on the actual grid. The suffix k gives the count per 256 groups. Open variants use best_0, edfree_0, free_0 and jfree_0 for Gain, End, Assign and Read respectively.
- In the radius study fixed_0 always contracts the second grid. shrink_0 and fit_0 mean open Read+ and open Gain+. sorted_32, shrink_32 and fit_32 are Rank+, Read+ and Gain+.
- Unshifted keys are pre. The second origin alone is all, meaning the projection bias on the Qwen models and a shared validation mean on Mistral. The names req and pro designate the request mean. D64 appears as def64.

## Files for the adaptive comparison

- short29, pairs29 and static29 record window NLL, paired contrasts and shared centers. Positive savings are reference minus policy in millinats per token. Each parent window averages two independent resets. scope_summary29 and metric_wins29 compare native assignment, MSE, attention KL and decoder loss. Count means before rounding. The Qwen2.5-1.5B difference for Read versus Rank at eight switches is 0.002788 millinats per token.
- width29 and width_pairs29 cover the radius experiment. The width study compares open Gain with open Gain+ at the same origins.
- prefix29, prefix_pairs29, replication29 and continuation_tests29 cover initial and disjoint replication panels. For the continuation comparison use the three panels of continuation_tests29. Look up the 26 paired windows rather than averaging the two panel means.
- stream29, isolated29, stream_tests29 and answer_tests29 carry the MMLU-Pro results. Savings of individual answers are proportions. Positive means more correct. Timing units in timings29 are microseconds per 64-token block. The fixed-format speed test uses different hardware work per timing and is reported separately.
- The 30 files in measure29 include repeated measurements, per-layer native diagnostics, decoder records, allocation checks and timing rounds. The earlier q25_local29 panel overlaps q25_scope29. Only scope enters the main native comparison. Filenames ending 2921 use the common evaluation engine from stage 21.

## Reading the results

The number suffixes on filenames identify experimental phases. They do not identify the order of tables. Earlier phases contain extra controls outside the revised paper. In particular, the original locker retrieval probe is separate from BABILong.

- Figure 1a follows all 112 KV heads of Qwen2.5-7B. Each trajectory uses long16, base and center in added/q25_center24.csv, excluding calibration (wiki). For each head sum the losses over 12 held-out segments, divide by 12 times 62 positions times 7 query heads and convert to millinats. The highlighted head is layer 28, KV head 2 (one-based). Panels b and c use the same Mean intervention. Figure 2 is a scalar example, Figure 3 uses the collision repairs and Figure 4 uses repairs25.csv.
- For head and layer data see per_head28, per_layer28, by_model28. One-based IDs in the derived data match the manuscript. Source indices start at zero. For the four aligned partitions and one offset partition, source column M96 and derived mass96 denote the width-64 partition shifted by 32, not a 96-token width. They use padding at both ends. For group and head rankings use attribution28, screen_pairs28 and calibration28. Threshold, Endpoint and Collapse are predict (risk on calibration), round (end on calibration) and collide (collision on calibration).
- The paired comparisons in continuation28, request_stream28 and babi_extended28 use different prefixes. The 64-token method is called pro64 or Request-64. The long-prefix PRO-KV control estimates its mean on up to 8,192 prompt tokens. Read pro as the first-chunk mean applied inside the common encoder. Use retrieval_pairs28 for paired switches. The expanded BABILong panel contains each shared item once per method and length. Earlier records are a subset.
- Use mini_packed28_1_8192.csv and mini_packed28_4_8192.csv for the decoder benchmark. The current implementation builds rotary coefficients in BF16. The speed25 trial passed integer token IDs to the rotary routine and is superseded. No speed25 timing enters this manuscript. The operator-only fast24 timing answers a different question.
- See profiles25.csv for activation diagnostics and loss25.csv and short24.csv for NLL by window. For the task comparison use streams25.csv, task25.csv, retrieval25.csv, streamtests25.csv, intervals25.csv and answertests25.csv. The new answer_partition26.csv groups isolated questions by correctness under Pre-bias and D64. Contributions sum to the difference in answer NLL. The file option_streams26.csv contains the per-stream ten-option loss. These conditional scores use different denominators from the all-token decoder loss.
- Raw corresponds to raw or tr. Mean is mu, center in origin25, or hom in the earlier decoder. The adaptive Center control is called adaptive or center in the earlier phase. Always condition on the source file, model, unit and write. Pre-M, Pre-bias, Bias and Rot-M correspond to preC, preB, bias and rot. Step, R-step, Int and Exp correspond to step, cstep, int and mx. D64, MSE and Fit correspond to def64, mse16 and fit16 for downstream data.
- Use paired differences in nats times 1,000 for millinats. Short windows are indexed 0 to 11, with two independent state resets averaged per window. Positive savings mean lower candidate loss. Count discordant predictions for accuracy. Two-sided tests and Holm families are defined in the appendix. The two BABILong lengths reuse indices. Neither lengths nor attention rows are independent additional replicates.



## GPU replay of the adaptive experiment

Use a separate working copy with a CUDA environment and the data described below. Use the frozen DEFECT checkout and the earlier calibration for q25 and mis. For mini and old the new script fits the D64 maps. Copy local models into separate directories or point to existing ones. Run each command once after preparing the earlier phases. The script checks for the constant files and collects missing calibration constants. It leaves observations in the script directory, separate from the archived measure29. The GPU commands are collected in run_adaptive29.sh.

    export DEFECT_ROOT=/path/to/DEFECT
    bash run_adaptive29.sh mini /path/to/Qwen2.5-1.5B-Instruct
    bash run_adaptive29.sh old /path/to/Qwen2-7B-Instruct
    bash run_adaptive29.sh q25 /path/to/Qwen2.5-7B-Instruct
    bash run_adaptive29.sh mis /path/to/Mistral-7B-Instruct-v0.3

The constants, benchmark text, MMLU-Pro questions and DEFECT maps use the same preparation as the earlier experiments below. Native controls for q25 and mis and initial prefix controls are read from the earlier phases. For a separate replay use a new folder with the same filenames as measure29. After the earlier stages have run, use the following command with the path to that folder. Published hashes apply only to the original observations. Device timing and floating point results can vary.

    python audit29.py . /path/to/new_measurements new_analysis

## Earlier checkpoint controls

To run the extra forward passes in a fresh directory, use the input preparation instructions below. Reuse the calibrated constants for ll, mis and q38, or create them with origin25.py in collect mode first. For each checkpoint supply its local path. For Qwen3-14B use a clean result directory with no earlier compare25 file.

    python zero27.py "ll=$ll"
    python zero27.py "mis=$mis"
    python zero27.py "q38=$q38"
    python origin25.py "q14=$q14" both preC bias preB step cstep int mx

Stage the resulting three zero2721_text CSV files and the two q14 CSV files (mechanism25 and compare2521_text) in followup. Run complete27.py after the other four stages. The published experiment package includes all five inputs.

## Replay of the fixed-code and matched-origin experiments

All observations required for CPU verification are included in measure28 and the preceding data folders. Use the input preparation instructions below for an independent GPU run. Set the checkpoint variables to local model directories. In addition to the earlier Qwen, Llama and Mistral weights, opt points to facebook/opt-125m with tokenizer files and pytorch_model.bin. Never substitute a different tokenizer for the position-matched OPT runs. Run from the extracted archive root. Keep separate GPU outputs from the reference archive.

First stage the input data, calibrated constants (origin25.py collect mode) and fitted DEFECT maps as in the earlier replay instructions. Run panels28.py once per id in mini, old, q25, mis, ll, q38 and q14. Run validation28.py for mini, old and q25. Run matched28.py with text and long for mini, old, q25 and mis. The examples below assume a shell with id and modeldir set for each desired checkpoint. Use a fresh data folder for each independent replay.

    python panels28.py "$id=$modeldir"
    python validation28.py "$id=$modeldir"
    python matched28.py "$id=$modeldir" text long
    python opt28.py "opt=$opt"
    STREAMS=64 python matched28.py "q25=$q25" stream pro10
    python babi28.py "q25=$q25" 8 32 pro
    python babi28.py "q25=$q25" 16 32 pro
    SKIP28=16 python babi28.py "q25=$q25" 16 32 preB
    SKIP28=16 python dlong28.py "q25=$q25" 16 32
    CAP=.42 python packed28.py "mini=$mini"

The last two 16K runs produce the additional indices. The first 16 per task for Pre-bias and D64 come from the earlier evaluation. The 8K and 16K splits reuse the same index order. The direct implementation of the PRO-KV operation reads pre-rotation keys. It does not use a separate release kernel. Timing order is seeded. The absolute times depend on system load.

After CPU verification, to analyze a separate replay, copy the 34 newly produced CSVs to an independent copy of measure28, preserve the earlier generated25 and generated27 folders and run python audit28.py in that copy of the archive. Existing verification fingerprints refer only to the supplied observations.

## GPU replay for the earlier offset experiments

Use a separate working copy. Model directories are local Hugging Face format. The original four models require run_gpu.sh once each, as described below. That step supplies calibrated maps and DEFECT allocations used in subsequent commands. The three additional directories use Qwen/Qwen2.5-1.5B-Instruct (mini), Qwen/Qwen2-7B-Instruct (old) and Qwen/Qwen3-8B (q38). Use local paths and the same bench/ inputs. No credentials or checkpoints are distributed.

From the public RMT-team/babilong dataset at https://huggingface.co/datasets/RMT-team/babilong place the four JSON arrays with 100 cases each in BABI_ROOT, named qa2_8k.json, qa3_8k.json, qa2_16k.json and qa3_16k.json. Use the source SHA-256 column in retrieval25.csv to check file versions. The digest column covers the tokenized prompt. Instructions, response prefixes, order and restricted and unrestricted scoring rules are in babi25.py. D64 uses the same generation of prompts and its original, frozen key codebooks.

    export BABI_ROOT=/path/to/babilong12
    export DEFECT_ROOT=/path/to/DEFECT
    bash run25.sh mis /path/to/Mistral-7B-Instruct-v0.3
    bash run25.sh ll /path/to/Meta-Llama-3-8B
    bash run25.sh mini /path/to/Qwen2.5-1.5B-Instruct
    bash run25.sh old /path/to/Qwen2-7B-Instruct
    bash run25.sh q38 /path/to/Qwen3-8B
    bash run25.sh q25 /path/to/Qwen2.5-7B-Instruct
    python audit21.py . new21
    python audit24.py . . new21 new24
    python audit25.py . new24 . . new25
    python compose26.py . new25 new26 .

The Qwen3-14B control reuses phase 24. The new phase uses six checkpoints for local interventions. Process completed policies in one directory once only. The replay scripts can resume by skipping methods or files that are already present. Change the output directory before changing inputs. Stages use host staging and local scratch space. GPU timing on a shared RTX 3090 is a measurement of the given implementation, and will vary with load and software. The CPU verification compares timings to recorded wall times, without trying to reproduce those times on other devices.


## Earlier phases and additional diagnostics


The verification command above rebuilds both parts. The second analysis alone uses the following inputs and a fresh output directory.

    python audit24.py added results published generated24

The added/ directory holds the full observations. Entries in published24/ include the new summary CSVs, the plotted coordinates and additional numerical tables. A few detailed breakdowns from both analyses are retained only in the archive. Running audit24.py does not require any tokenizer, model, prompt text or network connection.

* extra24.py varies endpoint type, adds the least-squares and single-group recoding comparisons, and checks the successively stricter inequalities. center24.py fits a frozen origin and runs the size-by-precision experiment. repair24.py separates merged ranges from all other ranges on native queries and measures both terms of KL. The center tensors are generated by the collection command on the original models.
* controls24.py and center24.py run complete model comparisons. rest24.py and follow24.py score the additional question streams. Files tagged 2421 use the same decoder as the earlier study. Tables use complete question counts within the scored part of each stream. The isolated letter scores use a separate fixed set of IDs.
* tr uses temporal keys and rotated values. tr5 switches both to E5. rr rotates both. pre moves key compression before RoPE. hom denotes TR-C. center applies the same correction on Split's temporal keys. new denotes Fit+C. plus, more, ols and clip use the extended candidate sets. splitK keeps keys from Split and changes only values to Fit. splitV is the converse. rescue changes one key head. wide promotes only overflows. e5 keeps Split axes and best5 recalibrates them. half32 is the 24-byte diagnostic.
* needle24.py and needlecenter24.py autoregressively generate four tokens from a 16,384-token input using host staging. This controlled retrieval task uses no official benchmark prompts. The held-out identifier in focal24.csv is the one-based segment index in the combined calibration and held-out array, starting at 17. short24.csv pairs the twelve windows by model.
* latency24.py times packed writes and reads at two batch sizes. fuse24.py and fast24.py are independent timing runs for the two fused variants. The final implementation applies the inverse transform to the weighted prefix, then adds the tail. Timing includes a fraction of a seal. The measurements use synthetic tensors under shared device load. End-to-end generation instead uses explicit reconstructions.
* The extended run_gpu.sh invokes both phases. For a complete GPU replay run each tag once in a common fresh folder. Then run both CPU scripts with the new observation directory as input, first audit21.py and then audit24.py, passing the first analysis output as its third argument. For example, from this folder after a full replay run the commands below.

    python audit21.py . fresh21
    python audit24.py . . fresh21 fresh24

## Contents

* results/ contains per-segment losses, per-layer decomposition sums, allocation bits, per-example option scores, per-layer timings, question IDs and file fingerprints. No benchmark text, pretrained weights, upstream codebooks, activations or remote access information is included.
* published/ contains the original numerical TeX inputs and the corresponding aggregate CSVs. generated/ is created by verification.
* choose21.py constructs the maps before downstream testing. audit21.py performs the checks, paired aggregation, sign tests and Holm adjustment. Its only nonstandard dependency is NumPy.
* model21.py, fit21.py, parts21.py and packed21.py implement calibration, the block comparison and real packing. replay21.py runs a complete causal decoder with rounded, reconstructed caches. extend21.py, cross21.py and layers21.py implement the nested stream extension, crossed objectives and exploratory layer substitutions. books21.py and def21.py interface with the independent DEFECT baseline. Lower-numbered modules provide the original model, data, prompt, Triton attention, codebook and packing helpers. Use only the entry points below.
* run_gpu.sh is a per-checkpoint example for fresh measurements. The GPU pass is separate from CPU verification and writes to the script directory. Always use a fresh extracted copy for a new experiment. Several drivers resume by method name, and codebooks resume by layer. Never mix partially populated runs from different checkpoints or settings.

## Schema and statistical units

The tags mis, q25, ll and q14 denote Mistral-7B-Instruct-v0.3, Qwen2.5-7B-Instruct, Meta-Llama-3-8B base and Qwen3-14B. The selected model types and the files actually fingerprinted are recorded in results/input_hashes21.csv. The index hashes identify the checkpoint layout. They do not cover every model weight byte.

In cal21 files each row contains a layer, KV head, tensor, axis and segment. m0 to m9 are squared relative reconstruction losses, d0 to d9 are sums of native attention KL for K and squared output error for V. Indices 0 to 8 encode a shared interpolation weight equal to the index divided by eight. Index 9 recodes two halves. The three axes are f for contiguous features, t for time and r for rotated features. Only wiki and story enter selection. heldwiki and heldgsm are evaluation only. The row sums are recomputed independently from the decompositions. The calibration score uses FP32 reductions and the block analysis uses FP64 log-sum-exp reductions after FP32 dot products.

Raw layers and heads are zero-based. The human-readable maps, heads, witness, depth and latency tables use one-based layers and heads. Window, stream and segment indices begin at zero. Prefix NLL averages two separate segments within each of twelve parent windows. The expanded 64-stream results include the first 16, so use one summary at a time. Long-stream labels count predictions. Individual-question choices are recomputed from ten relative option logits at the prompt boundary. A question is the unit of the exact discordance test. In the accuracy summaries the SD is taken across subject effects.

In tests.csv the sign refers to an improvement for the destination policy. Each family has its own adjustment. For changes in NLL the unit is millinats per predicted token, for correctness it is percentage points and for native loss it is relative percent. Shared texts and models are never counted as independent signs in a single test. The depth study was motivated by inspecting local losses. The extra streams and depth study are labeled separately.

## Optional GPU replay

Use a Linux CUDA environment with the versions in requirements-gpu.txt. Provide a compatible driver and enough CPU RAM for layer streaming. Timings use an RTX 3090 with BF16 inputs. Attention operations, compilers and relative timings are device and software dependent. Seeded initialization cannot guarantee identical scores on another stack.

Provide these local assets in the extracted root. Keep separate copies of any third-party resources under their own terms.

* test-00000-of-00001.parquet and validation-00000-of-00001.parquet from [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/main/wikitext-2-raw-v1).
* data/TinyStories-valid.txt from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). The helper builds Tiny1600.txt.gz. A fresh gzip timestamp may change the compressed file hash even with identical text.
* bench/gsm.parquet from [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/main/main). The supplied manifest is used by the corpus reader.
* mmlu10.parquet from [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/main/data). The supplied frozen sample is copied by the runner. The code verifies the parquet and the prompt lengths.
* A separate checkout of [DEFECT](https://github.com/Shyanko/DefectQuant) at d85624747bb7142690e360226271831b8475699f, with DEFECT_ROOT set to its root. The implementation imports the calibration and packing routines from this checkout. The codebook runs use the first four WikiText segments. Their static center sizes and the dynamic rate are calculated from actual per-pair assignments.
* A local, unmodified checkpoint directory for each of [Mistral](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3), [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), [Llama](https://huggingface.co/meta-llama/Meta-Llama-3-8B) and [Qwen3](https://huggingface.co/Qwen/Qwen3-14B). Use only weights you are permitted to access.

Run each tag in turn, for instance

    bash run_gpu.sh mis /path/to/mistral

The final argument is a local path. For the first two checkpoints the paper reused the original four-segment codebooks and re-ran the actual prediction batches. For the other two it fitted the codebooks from scratch. The replay script regenerates all four through the common adapter. A compatibility loader used by the first two runs had no effect on the codebook path and is bypassed by this adapter. Kernel timings measure separate cache operations, not service throughput. A fresh full replay in a single clean copy can be summarized with

    python audit21.py . new_tables

For a version change, start from a fresh directory to avoid combining old and new results.
