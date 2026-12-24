# Contributing

Thanks for helping with Olmicro-275M-Sentiment-v2.

By taking part you agree to the [Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately: see [SECURITY.md](SECURITY.md).

## Check your change

`python run.py onnx --review "It worked perfectly on the first try."` should answer positive.

## Good to know

- Do not commit model weights, datasets, caches or `.env` files. The weights live on Hugging Face.
- Do not change the test set or a release limit to make a score go up.
- Keep a pull request to one change and say why you made it.
