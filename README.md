---
license: apache-2.0
base_model: allenai/olmicro-275m-base
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- sentiment-analysis
- olmicro
- mlx
- onnx
- openvino
- gguf
---

# Olmicro 275M Sentiment v2

Classify a short English review as **positive** or **negative**. This 275M-parameter causal language model scored **586/600 (97.7%)** on held-out reviews across three domains, nine more correct than [v1](https://huggingface.co/Lucasgitguy-co/Olmicro-275M-Sentiment). All five formats contain the merged model. No separate adapter is needed.

[GitHub releases](https://github.com/Gitguy268/Olmicro-275M-Sentiment-v2/releases/tag/v2.0.0) · [Hugging Face files](https://huggingface.co/Lucasgitguy-co/Olmicro-275M-Sentiment-v2/tree/main) · [Training code](https://github.com/Gitguy268/Olmicro-275M-Sentiment-v2/tree/main/recipe)

## Try a review

Download one ZIP from the GitHub release and unpack it, or download the Hugging Face model repository. Run these commands in the directory containing `run.py` and the selected weights. The GitHub source archive alone has no weights.

```sh
python -m pip install numpy tokenizers onnxruntime
python run.py onnx --review "It worked perfectly on the first try."
python run.py onnx --review "It broke the first time I used it."
```

The examples return `positive` and `negative`, respectively. A known regression from v1 is “I would gladly buy another one.” V2 narrowly predicts `negative` for that sentence. It also misses “Every minute felt like an hour.” and “I want to go back next week.” on the original test.

The runner wraps the text as `Review: {text}\nSentiment:` and picks the higher logit of ` negative` (8389) and ` positive` (6928). Use `--prompt` for the unrestricted next token. The runner accepts 1–64 tokens including the wrapper and rejects longer inputs.

| Backend argument | Additional packages beyond numpy and tokenizers | Files |
| --- | --- | --- |
| `safetensors` | `torch==2.15.0 transformers==5.15.1 safetensors` | Root weights, config, tokenizer and Ai2 Python modules |
| `mlx` | `mlx` on Apple silicon | `mlx/weights.safetensors`, FP16 |
| `onnx` | `onnxruntime` | `onnx/model.onnx` and `onnx/weights.bin`, FP32 |
| `openvino` | `openvino` | `openvino/model.xml` and `openvino/model.bin`, compressed FP16 constants |
| `gguf` | `gguf` | `gguf/model-f16.gguf`, FP16 |

Keep `run.py`, `portable/` and `tokenizer.json` with the selected files. MLX uses the included MLX array implementation. GGUF uses the included NumPy implementation for Olmicro's hybrid attention. Compatibility with stock llama.cpp, Ollama or MLX-LM is unverified. ONNX and OpenVINO take right-padded int64 `input_ids[64]` and an int64 scalar `last_index` and return 100,352 next-token logits. The Transformers backend loads the bundled Python modules with `trust_remote_code=True`.

## Evaluation

The table counts correct binary predictions. Both fine-tunes also achieved the same counts with unrestricted next-token prediction. The unmodified base got 143/600 under unrestricted prediction.

| Evaluation set | Ai2 base | v1 | v2 |
| --- | ---: | ---: | ---: |
| Amazon products | 171/200 | 194/200 | 196/200 |
| IMDb movies | 175/200 | 194/200 | 195/200 |
| Yelp restaurants | 148/200 | 189/200 | 195/200 |
| **Combined** | **494/600** | **577/600** | **586/600** |
| Original handwritten examples, separate | 17/24 | 20/24 | 21/24 |

Full-vocabulary mean cross-entropy on the 600 reviews fell from 0.1097 for v1 to 0.0856 for v2. See [metrics.json](metrics.json) for the full results. These are custom splits of short, clearly polarized reviews. The model always picks a side in review mode. Accuracy on mixed, neutral, sarcastic, long or non-English text is unknown. The evaluation excludes training duplicates after normalization. Prior exposure during Ai2 pretraining is unknown.

## Training and conversion

Training ran on an Apple M4 with 16 GB of unified memory using PyTorch CPU. Of 3,000 UCI reviews, 2,961 remained after deduplication and length filtering. Each domain contributed 50 examples per class for validation and 100 per class for testing. The other 2,061 examples trained the model. The 24 original prompts were kept separate.

Rank-8 LoRA updated the last attention block's query and value projections alongside the two label rows. This trained 27,904 parameters. The optimizer was AdamW with learning rates 0.002 for LoRA and 0.001 for label rows, weight decay 0.01, gradient clipping at 1, batch size 32 and seed 42. The objective was next-token cross-entropy over the entire vocabulary. Epoch 1 had the lowest validation loss of six epochs. The saved model merges that epoch's updates into the original weight dtypes.

Conversion checks compare all logits against the reloaded Safetensors model on the original 24 reviews and three other inputs, including 1 and 64 tokens. All four exports agreed on the top token for all 27 prompts. ONNX Runtime independently reproduced 586/600 across the full test split. See [validation.json](validation.json) for errors and top-token agreement.

## Reproduce the run

Use Python 3.12. Download the pinned checkpoints and data in a fresh directory alongside the recipe. The base load executes Ai2's included model code, so review the files and verify their hashes first. The v1 weights are only used for scoring.

```sh
python -m pip install torch==2.15.0 transformers==5.15.1 safetensors tokenizers numpy huggingface_hub
hf download allenai/olmicro-275m-base --revision 04437a6ce781aa9fbd3063f74d372cf7e1999c06 --local-dir base --include '*.py' '*.json' 'model.safetensors'
(cd base && shasum -a 256 -c ../recipe/base.sha256)
hf download Lucasgitguy-co/Olmicro-275M-Sentiment model.safetensors --revision a77b07e444e0897f639fbe4629a289fdb5466e60 --local-dir v1
curl -fL 'https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip' -o uci.zip
python recipe/features.py base uci.zip features.pt
python recipe/train.py base v1 features.pt output
python -m pip install onnx==1.23.2 onnxruntime==1.32.0 gguf==0.19.0 openvino==2026.5.0
python recipe/export_portable.py output
python recipe/export_openvino.py output
python recipe/validate.py output safetensors reference.npy
for backend in onnx openvino gguf; do
  python recipe/validate.py output "$backend" reference.npy
done
# On an Apple silicon Mac
python -m pip install mlx==0.32.5
python recipe/validate.py output mlx reference.npy
```

The training script reuses the first nine frozen layers' outputs, computes causal attention in the final block and scores the last real token. The code checks that the original v1 model differs from the base only in the two label rows before reusing those features. Floating-point results may vary across machines.

## Attribution and license

Released under [Apache 2.0](LICENSE). This is an independent fine-tune of [Ai2's Olmicro 275M Base](https://huggingface.co/allenai/olmicro-275m-base/tree/04437a6ce781aa9fbd3063f74d372cf7e1999c06) from the [Olmicro project](https://github.com/allenai/olmicro). The tokenizer, configuration and Transformers model implementation are unchanged. See [third-party notices](THIRD_PARTY_NOTICES.md).

Training and evaluation use D. Kotzias (2015), [Sentiment Labelled Sentences](https://doi.org/10.24432/C57604), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See Kotzias, Denil, de Freitas and Smyth, *From Group to Individual Labels Using Deep Features*, KDD 2015. The recipe normalizes whitespace, filters, splits and tokenizes the data. The reviews and cached activations are excluded from the distribution.
