## Image tokenizer build from synthetic data

This is project builds **Image tokenizer** - a model that takes any image as input and outputs token sequence from predefined token dictionary that. Said sequence acts as instructions for graphic renderer that when executed reconstructs the input image.

Motivation: If we can transform any image into a sequence of discrete instructions (tokens) we can possibly use the model for downstream task of creating purely autoregressive image generator model that operates with discrete tokens in contrast to existing multimodal image generators that rely on continuous vectors.







Further improvement:
- [ ] Replace causal self-attention with joint-attention for autoregressive image predictor.
- [ ] Improve synthetic data generator: start sequence with brushstrokes of bigger size to better imitate human drawing patterns
- [ ] Enrich synthetic data with stroke data obtained from real world data by using differentiable renderer. Partially inspired by [this project](https://jiupinjia.github.io/neuralpainter/). 