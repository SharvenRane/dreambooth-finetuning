# dreambooth-finetuning

A compact, runnable implementation of DreamBooth style subject personalization for a small diffusion model, with the prior preservation loss that keeps the method from forgetting the broader class.

DreamBooth takes a handful of photos of one specific subject (your dog, a particular toy) and teaches a pretrained text to image model to render that exact subject on demand. The subject is bound to a rare identifier token so the model can refer to it later in a prompt. The catch is that fine tuning on so few images tends to wreck the model's general knowledge: it starts drawing your dog for every prompt that mentions a dog, and it loses variety. The prior preservation loss is the fix. While the model learns the new subject, it is also shown its own samples of the generic class and asked to keep denoising those correctly, which pins the class prior in place.

This repo implements that idea end to end on tiny synthetic data so it runs offline on a CPU in seconds.

## What is real here

Everything in the diffusion architecture is a genuine implementation:

- **DDPM noise scheduler** (`src/scheduler.py`): a linear beta schedule and the forward process `x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise`.
- **Conditional UNet** (`src/unet.py`): a convolutional denoiser in the epsilon prediction style. It takes a noisy latent, a sinusoidal timestep embedding, and a text conditioning vector, and predicts the noise that was added.
- **DreamBooth loss** (`src/losses.py`): the instance loss, the prior preservation loss, and their combination `total = instance + lambda * prior`.
- **Training step** (`src/train.py`): noises both the instance and the class streams, predicts noise for each, computes the combined loss, and backpropagates.

The one deliberate stand in is the text encoder. A full DreamBooth pipeline conditions on a frozen CLIP or T5 text tower that weighs hundreds of megabytes and needs a download. To keep the repo offline and fast, `src/text_encoder.py` uses a small learned embedding tower with masked mean pooling. The UNet conditions on whatever vector it produces, exactly as it would with a heavyweight encoder, so the surrounding architecture is unchanged. The data is also synthetic: instance and class "latents" are small structured tensors standing in for what a frozen autoencoder would hand the diffusion model.

## The DreamBooth detail that matters

The convention lives in the prompts. The instance prompt carries a rare identifier bound to a class noun, for example "a photo of sks dog", while the class prompt uses only the noun, "a photo of dog". Keeping the identifier rare is what lets the model attach the new subject to it without painting over the class. You can see this convention in `src/data.py` and in the default vocabulary in `src/text_encoder.py`.

The loss combination is the heart of it. `lambda` (the prior preservation weight) trades subject fidelity against retention of the class prior. The original paper uses `lambda = 1`. Set it to zero and the prior term drops out entirely, which is plain instance fine tuning and the regime where forgetting creeps in.

## Layout

```
src/
  scheduler.py      DDPM forward process and variance schedule
  text_encoder.py   tiny text tower plus the prompt vocabulary
  unet.py           conditional epsilon prediction denoiser
  losses.py         instance, prior preservation, and combined losses
  data.py           synthetic paired instance and class batches
  train.py          build the model and run one training step
tests/
  test_losses.py        the loss math and how the terms combine
  test_components.py     scheduler, text encoder, and UNet behavior
  test_train.py          a training step lowers the combined loss
```

## Running the tests

```
python -m pytest tests/ -q
```

The tests are behavior checks on tiny synthetic tensors. They confirm that the instance and prior losses each reduce to the expected mean squared error, that the total is exactly `instance + lambda * prior`, that the two components stay independent, and that a short run of training steps lowers the combined loss on a fixed evaluation batch. The full suite of 22 tests passes on CPU in a couple of seconds with no downloads and no API keys.

## A note on scope

This is a teaching and portfolio implementation. The model is intentionally small and the data is fabricated, so there are no image quality numbers to report and none are claimed. What it demonstrates is the mechanism: how the prior preservation loss is computed, how it combines with the instance loss, and how a training step moves the combined objective down.
