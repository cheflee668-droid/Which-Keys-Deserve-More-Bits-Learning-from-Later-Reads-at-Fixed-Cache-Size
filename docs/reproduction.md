# Reproducing the experiments

[Back to the project](../README.md) · [Experiment protocols](../experiments/README.md) · [Manifest](../experiments/manifest.csv)

## Choose a starting point

| Goal | Command from the repository root | Inputs |
| --- | --- | --- |
| Check a single saved allocation | `python reproduce.py --model ll` | NumPy and the archived Llama costs |
| Check the five main models | `python reproduce.py --model all` | NumPy and all five layout files |
| Rebuild the tables and comparisons | `python reproduce.py --full` | NumPy and the complete archive |
| Render plots after the audit | `python reproduce.py --figures` | Verified outputs and pdfLaTeX |
| Exercise edge cases | `python -m unittest discover -s tests -v` | NumPy |

Use Python 3.12 and `python -m pip install -r requirements.txt`. Leave Python assertions enabled. The archive uses relative imports and checksums, so keep the files under `experiments/` together. Git preserves their original line endings. The audit writes derived files to ignored `experiments/generated*` directories and checks them against the tracked `published*` files. A complete CPU audit reuses saved measurements and does not perform new model inference.

## From query reads to label bytes

For a sealed token $i$, reader $q$, channel $t$ and candidate width $b$, let $z_{qit}(b)$ be the logit change caused by that channel's candidate key residual. With the original attention probability $p_{qi}$, Paired uses the following separable calibration cost.

$$
L_t(b) = \sum_q \sum_{i \in S(q)}
p_{qi}\left[\exp(z_{qit}(b))-1-z_{qit}(b)\right].
$$

$S(q)$ contains the sealed tokens visible to the reader. Probabilities are normalized over the whole causal prefix, so the mass on $S(q)$ can be smaller than one. This score models one channel at a time. Joint perturbations can interact.

The NumPy functions below take a reader-by-token array `p` and an array `z` of shape `[readers, tokens, channels, 3]`. Widths are ordered 1, 2, 3. Sum cost matrices from separate reader batches before allocating a head.

```python
import numpy as np
from paired_kv import allocate, pack_labels, read_cost, unpack_labels

def fit_head(p, z):
    return allocate(read_cost(p, z))

def check_block(widths, labels):
    packed = pack_labels(labels, widths)
    assert packed.nbytes == 16 * len(widths)
    np.testing.assert_array_equal(unpack_labels(packed, widths), labels)
    return packed
```

The label block has shape `[128, 64]`. For a 64-token block, the label payload is 2,048 bytes per head. The key record adds 512 bytes of endpoints or first-key metadata. The first block uses two bytes per coordinate for the exact first key and two for the remaining range. The static map is shared across requests. The NumPy packing example covers labels only. See [the GPU writer](../experiments/pack38.py) for metadata, the first-block rule and reconstruction.

## Interpreting the saved outputs

- [Stage 38](../experiments/measure38/) stores the original eight-segment Paired calibration under the name `Mass`. Its `Raw`, `Energy` and `Weighted` columns are controls. Layer and head indices in the raw files start at zero.
- [Stages 40–41](../experiments/score40.py) hold the candidate reconstructions fixed while varying the objective and position weights. [The layer file](../experiments/published41/layers41.csv) records calibration and test measurements.
- [Stage 42](../experiments/published42/) contains matched key and value controls and task evaluations. [Stage 43](../experiments/published43/) studies rate, calibration length and head budgets. `Head2` is a separately fitted quadratic allocation using sixteen segments. `Mass` uses the original exponential objective. `Pool` can move bits between heads.
- [tests43.csv](../experiments/published43/tests43.csv) contains 1,023 paired comparisons. Check the method, baseline, metric and unit on each row. Positive savings favor the named method. `holm` adjusts within the indicated family and `holm_all` adjusts across the archive.
- Use [performance43.csv](../experiments/published43/performance43.csv) for full-model timings. Stages 39 and 42 used an integer dtype template for rotary coefficients in earlier packed timing runs. Stage 43 corrects the template and checks the packed path against dense reconstruction. Distinguish packed decoding from common-path timing with a dense decoder.

## Sequence openings and answer changes

Run the [revision audit](../experiments/revision/README.md) with `python experiments/revision/audit49.py`. It checks all 24 new files and rebuilds 13 LaTeX inputs and 20 numerical summaries under `build/revision/`. The full audit invokes this step after verifying the original stages. The five-bit budget-scope results previously used for Table 4 now appear in Appendix L. The new Table 4 crosses the beginning token with the number of exact keys.

## Fresh GPU measurements

Run fresh measurements in a separate working copy. The reference checksums apply to the archived observations. Use a CUDA environment with the [GPU dependencies](../experiments/requirements-gpu.txt) and consult the [stage protocols](../experiments/README.md) for required data files, calibrated constants and third-party revisions.

| Tag | Local checkpoint to prepare |
| --- | --- |
| `mini` | `Qwen/Qwen2.5-1.5B-Instruct` |
| `q25` | `Qwen/Qwen2.5-7B-Instruct` |
| `ll` | `meta-llama/Meta-Llama-3-8B` |
| `q38` | `Qwen/Qwen3-8B` |
| `mis` | `mistralai/Mistral-7B-Instruct-v0.3` |
| `q32` | `Qwen/Qwen3-32B` for the stage 43 routing study |

The scripts run with local model directories. The [stage 38 driver](../experiments/run38.sh) expects WikiText-2, benchmark files, per-model constants, DEFECT fits, `MATH32` and `DEFECT_ROOT`. The [external codec pins](../experiments/pins41.json) specify upstream files and hashes. Check the original licenses and access terms when preparing these dependencies.

For example, after staging the prerequisites, run the following in the separate GPU working copy. The first command preserves the archived stage 43 inputs so that the driver can create a fresh output directory.

```bash
cd experiments
mv measure43 measure43_reference
bash run43.sh ll "$MODEL_DIR"
```

The driver accepts one checkpoint per invocation. Run the move only once in a fresh copy. For Llama and Mistral it includes a choice evaluation and packed timing. The 32B setting streams layers and evaluates routing. Runtime and memory depend on the device and software stack.
