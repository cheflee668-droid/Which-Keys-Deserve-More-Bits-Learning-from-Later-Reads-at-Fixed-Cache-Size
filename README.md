# Does Better Attention Mean Better Predictions?

**Tracing Errors in Quantized KV Caches** follows the same change in a stored key through attention, the projected output, vocabulary probabilities and observed next-token loss. The five-checkpoint study uses each model's own start token or instruction template.

[Current experiments](experiments/revision50/) · [Paired results](experiments/revision50/generated50/paired50.csv) · [Per-prompt measurements](experiments/revision50/measure50/) · [Verification](experiments/revision50/verify50.py)

Run the new audit with Python 3.12 and NumPy 2.x from the repository root.

~~~bash
python experiments/revision50/verify50.py
~~~

The two official-implementation calibration conditions, generation limits, off-budget crossover controls and the earlier unformatted streams are identified in the [reproduction notes](experiments/revision50/README.md). The material below preserves the original paper's tables and figure numbering for reproducibility.

---

## Earlier study

Which Keys Deserve More Bits? Learning from Later Reads at Fixed Cache Size

**Paired** assigns one, two or three bits to each key channel while keeping the total number of label bits fixed. Calibration measures how later queries read each stored key. The resulting channel map stays fixed during inference.

[Quick start](#quick-start) · [GPU implementation](experiments/plan38.py) · [Reproduction guide](docs/reproduction.md) · [Paired comparisons](experiments/published43/tests43.csv) · [Plots](figures/)

![Clipping can reduce key reconstruction error while increasing prediction loss. Paired moves a bit between channels at fixed storage.](docs/figure1.png)

A key can be easy to reconstruct and still be costly to perturb. In the example above, moving one bit between two Llama channels increases their reconstruction error and reduces the attention-weighted cost. The right panel compares two encoders that both retain the first key exactly.

## What changes with a native start token?

On the same 447 scored targets in each Exam pack, inserting BOS changes the saving from position weighting (Flat minus Paired) from **25.87 to −0.38** mnat/token on Llama and from **9.18 to 1.07** on Mistral. Neither remaining difference survives Holm correction. Relative to uniform two-bit keys with the same decoder, Paired still saves **4.29** and **10.98** mnat/token. On 560 additional MMLU-Pro questions Paired lowers answer loss against uniform widths on both models. Neither accuracy change survives correction.

[New experiments, protocols and GPU driver](experiments/revision/) · [Prompt controls](experiments/revision/generated49/detail49.tex) · [Answer switches](experiments/revision/generated49/margins49.tex)

## Quick start

Use Python 3.12 and NumPy. Run these commands from the repository root. The CPU path works offline after installing NumPy.

```bash
python -m pip install -r requirements.txt
python reproduce.py
python reproduce.py --model all
python experiments/revision/audit49.py
python -m unittest discover -s tests -v
```

The first replay uses the saved Qwen2.5-1.5B calibration costs. The five-model replay checks **123,904 channel assignments across 968 KV heads** against the archived maps. It also packs and unpacks a 64-token block for each model. The unit tests check the optimizer against exhaustive search on small inputs and test the bit layout independently.

To verify all numerical results from saved measurements and regenerate the nine figures, install a TeX distribution with pdfLaTeX, PGFPlots and the standalone class. Omit `--figures` for a NumPy-only audit.

```bash
python reproduce.py --full --figures
```

The full audit checks the input manifest, rebuilds the numerical summaries and compares them with the reference files. Plot PDFs go to `build/figures/`. See the [reproduction guide](docs/reproduction.md) for input requirements and fresh GPU runs.

## How the allocation works

1. **Score candidate widths.** For each channel and candidate width, quantize the keys and project their residuals onto later calibration queries. Weight the resulting logit changes by the original attention probabilities over the full causal prefix.
2. **Choose widths.** A dynamic program minimizes the sum of channel costs subject to exactly 256 key label bits per 128-channel head and token. One-bit and three-bit channels occur in equal numbers.
3. **Pack the labels.** Pair donors and receivers in channel order. The receiver's highest bit uses a free slot in the donor's two-bit field. Four endpoint bytes and sixteen label bytes occupy a 20-byte record per 64 scalars.

[`paired_kv.py`](paired_kv.py) is a compact NumPy implementation of scoring, allocation and label packing. [`plan38.py`](experiments/plan38.py) constructs the actual candidate reconstructions and query projections. [`pack38.py`](experiments/pack38.py) implements the complete key record and Triton kernels.

## What does the allocation change?

On 128 exam-text packs per model without a beginning-of-sequence token (BOS), the table shows negative log likelihood in nats per token. The last column measures how much of the First K gap to BF16 Paired closes. These are teacher-forced prediction losses. The [answer-generation results](experiments/published42/greedy42.tex) use separate protocols.

| Model | BF16 | First K | Paired | Gap closed |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B | 1.33406 | 1.35963 | 1.34532 | 56.0% |
| Qwen2.5-7B | 1.26924 | 1.28478 | 1.27741 | 47.5% |
| Llama 3-8B | 1.35318 | 1.36546 | 1.35984 | 45.7% |
| Qwen3-8B | 1.33537 | 1.34434 | 1.33859 | 64.1% |
| Mistral-7B | 1.20727 | 1.22763 | 1.21089 | 82.2% |

[Full-precision measurements](experiments/published39/recovery39.csv) · [Matched encoder comparisons](experiments/revision/generated49/matched49.tex) · [Statistical tests](experiments/published43/tests43.csv)

![Calibration and test layer profiles, followed by interventions on one layer and on all layers](docs/figure3.png)

The layer experiment compares Paired with uniform position weighting. The predicted layer accounts for most of the improvement on Llama. The effect is smaller on the Qwen checkpoints. Each strip has its own color scale. Use the printed peak KL values to compare magnitudes across models.

## Code map

| Question | Start here |
| --- | --- |
| How do the candidate scores and bit constraints work? | [NumPy reference](paired_kv.py) and [unit tests](tests/test_paired_kv.py) |
| Where are the original per-channel costs? | [Calibration records](experiments/measure38/) and [head summaries](experiments/published38/maps38.csv) |
| What changes under Fisher, exact or flat costs? | [Scoring](experiments/score40.py) and [controlled comparisons](experiments/published40/) |
| Which layers benefit from position weighting? | [Forecast](experiments/forecast41.py) and [layer measurements](experiments/published41/layers41.csv) |
| How do rate and budget scope change results? | [Dynamic programs](experiments/dp43.py) and [scores](experiments/published43/scores43.csv) |
| Where are the corrected full-model timings? | [Performance](experiments/published43/performance43.csv) and [benchmark code](experiments/bench43.py) |
| How do I reproduce measurements on a GPU? | [Setup](docs/reproduction.md#fresh-gpu-measurements) and [archived protocols](experiments/README.md) |

The repository includes code, numerical measurements and figure sources. Model weights, benchmark corpora and third-party codec checkouts are obtained separately for GPU runs.
