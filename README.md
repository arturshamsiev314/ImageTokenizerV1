## Image tokenizer built from synthetic data

This is project builds **Image tokenizer** - a model that takes any image as input and outputs token sequence from predefined token dictionary that. Said sequence acts as instructions for graphic renderer that when executed reconstructs the input image.

Motivation: If we can transform any image into a sequence of discrete instructions (tokens) we can possibly use the model for downstream task of creating purely autoregressive image generator model that operates with discrete tokens in contrast to existing multimodal image generators that rely on continuous vectors.

#### How to run it
You can run experiments with these commands:

```bash
# Training (uses Hydra config)
python main.py attempt=exp5 mode=training

# Inference (loads saved model and reconstructs images)
python main.py mode=inference

# TensorBoard
tensorboard --logdir runs/vit-tokenizer
```


Further improvement:
- [ ] Replace causal self-attention with joint-attention for autoregressive image predictor with 2D RoPE for image embeddings.
- [ ] Use perceptual loss for validation.
- [ ] Add checkpointing to stop and resume training.
- [ ] Improve synthetic data generator: start sequence with brushstrokes of bigger size to better imitate human drawing patterns
- [ ] Enrich synthetic data with stroke data obtained from real world data by using differentiable renderer. Partially inspired by [this project](https://jiupinjia.github.io/neuralpainter/).


List of similar projects:
- https://jiupinjia.github.io/neuralpainter/
- https://guolanqing.github.io/Vec2Pix/
