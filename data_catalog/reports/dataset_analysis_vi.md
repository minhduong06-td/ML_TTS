# Vietnamese dataset audit

The Vietnamese baseline uses `data/vi_ljspeech/clean_metadata.csv`: the same
`|`-separated layout as the English set, `WAV ID | original transcription |
normalized transcription`. The formatter reads the third field when nonempty and
resolves the ID as `wavs/<ID>.wav`.

Example from the actual file:

`000002|Giọng ông vang lên ngay bên tai phải của tôi, rất rõ ràng.|Giọng ông vang lên ngay bên tai phải của tôi, rất rõ ràng.`

The audit found 14,711 records with exactly three fields, unique safe IDs, no
empty text and 271 lines where the normalized transcription differs from the
original. Character length of the normalized text runs from 14 to 340 with a
mean of 106.2. The counts are in `dataset_statistics_vi.json`.

All 14,711 headers are readable: mono, 24,000 Hz, no truncated file and no WAV
without a metadata record. Total audio is 100,797 s, from 3.0 s to 15.0 s per
clip, with 4,668 clips in the 1-5 s band, 7,773 in 5-10 s and 2,270 at 10 s or
more. Headers do not establish decoded quality.

```bash
./tts/bin/python -m data_catalog.analyze_dataset \
  --metadata data/vi_ljspeech/clean_metadata.csv \
  --wav-dir data/vi_ljspeech/wavs --sample-rate 24000
```

The raw `metadata.csv` that came with the archive is not an input: it carries a
byte-order mark, `.wav` in every ID and a trailing comma run on almost every
line. It stays local.
