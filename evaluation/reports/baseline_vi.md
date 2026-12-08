# Vietnamese baseline: existing run

The checkpoint and events predate this work and were not produced by a new
training run. The checkpoint's config specifies 24,000 Hz, FFT/window 1024, hop
256, 80 mel bands, `vietnamese_cleaners`, eSpeak `vi` and a 144 symbol vocabulary
(125 IPA characters with the tone digits, plus punctuation). Inference defaults
in the checkpoint are `length_scale` 1.0, `inference_noise_scale` 0.35 and
`inference_noise_scale_dp` 0.6.

The dataset has 14,711 records (`data/vi_ljspeech/clean_metadata.csv`). The audio
is not in this repository.

Four TensorBoard files were parsed, covering steps 300,300 to 359,800: 56, 21,
56 and 56 scalar tags. They hold mel, generator, discriminator, KL and duration
losses plus learning rates. Last values on the training side are mel 23.04,
generator 1.88, discriminator 1.35, KL 2.15 and duration 1.65; the last
evaluation pass reports mel 23.06 and generator 1.96 at step 359,493. The files
are reported separately, values were not interpolated.

On Python 3.11.18 and CPU PyTorch 2.5.1 the model loaded the checkpoint with
`strict=True` and synthesized "Xin chào, đây là nhóm 11, Đại học Bách khoa Hà
Nội." to a WAV of 3.617 s: mono, 24,000 Hz, peak 0.99997, RMS 0.149, one sample
at or above 0.999. This is a technical smoke test, not a listening-quality
assessment, and no MOS, PESQ or STOI was measured.

The corpus is 14,711 clips, 100,797 s of audio, mono at 24,000 Hz; the measured
counts and the duration distribution are in
`data_catalog/reports/dataset_statistics_vi.json`. The audio itself stays off the
repository.
