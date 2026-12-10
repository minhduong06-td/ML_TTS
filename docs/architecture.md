# Existing architecture

The implementation is in `vits_engine/TTS/tts/models/vits.py` and related VITS layers. It includes a text encoder, posterior encoder, normalizing flow, monotonic alignment, stochastic duration prediction, waveform decoder and periodic/scale discriminators. Training combines duration, KL, mel reconstruction, generator, discriminator and feature matching objectives. Inference derives durations from text and generates audio without the training posterior or adversarial update. See the source for exact implementation; no model tensors or architecture were changed here.

Two checkpoints share this code. The English baseline uses 22,050 Hz, the 117 symbol IPA vocabulary and eSpeak `en-us`. The Vietnamese baseline uses 24,000 Hz and a 125 symbol vocabulary that adds the tone digits `1234567` plus the combining mark, with eSpeak `vi`; its inference defaults are `length_scale` 1.0, `inference_noise_scale` 0.35 and `inference_noise_scale_dp` 0.6.
