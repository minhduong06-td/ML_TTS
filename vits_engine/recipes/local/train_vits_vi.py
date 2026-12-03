import argparse
import os
import sys
from pathlib import Path

# Prefer the active environment's eSpeak when Python is invoked without activation.
os.environ["PATH"] = str(Path(sys.executable).absolute().parent) + os.pathsep + os.environ.get("PATH", "")

from TTS.tts.configs.shared_configs import CharactersConfig
from TTS.tts.utils.text.characters import IPAPhonemes

from vits_common import (
    build_audio_config,
    build_dataset_config,
    build_vits_config,
    parse_resume_args,
    run_training,
)

DEFAULT_TEST_SENTENCES = [
    "Xin chào, tôi đang học cách đọc tiếng Việt rõ ràng hơn.",
    "Hôm nay trời nắng nhẹ, gió thổi chậm và không khí rất dễ chịu.",
    "Tôi thích đọc sách, nghe nhạc, và học thêm những điều mới mỗi ngày.",
    "Một chiếc lá rơi xuống mặt nước, rồi lặng lẽ trôi đi.",
    "Câu này dài hơn một chút, để kiểm tra xem mô hình có biết ngắt nghỉ tự nhiên hay không.",
    "Bạn cần đọc rõ các âm cuối như học, sách, thích, lạnh, mạnh, lặng, mát và mặc.",
]


def build_vi_characters_config() -> CharactersConfig:
    base_vi_ipa = IPAPhonemes()
    vi_characters = base_vi_ipa.characters + "1234567̪"
    vi_punctuations = base_vi_ipa.punctuations + "«»“”"

    return CharactersConfig(
        characters=vi_characters,
        punctuations=vi_punctuations,
        pad=base_vi_ipa.pad,
        eos=base_vi_ipa.eos,
        bos=base_vi_ipa.bos,
        blank=base_vi_ipa.blank,
        is_unique=True,
        is_sorted=True,
    )


def parse_run_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Vietnamese VITS baseline.")
    parser.add_argument("--lang_tag", default="vi", help="Language folder under the output root.")
    parser.add_argument("--dataset", default="vi_ljspeech", help="Dataset folder under the data root.")
    parser.add_argument("--meta_file", default="clean_metadata.csv", help="Metadata file inside the dataset folder.")
    parser.add_argument("--run_name", default="vi_ljspeech_vits_real", help="Study name, also the output folder name.")
    parser.add_argument("--data_root", type=Path, default=None, help="Defaults to <AI_ROOT>/data.")
    parser.add_argument("--output_root", type=Path, default=None, help="Defaults to <AI_ROOT>/vits_runs.")
    parser.add_argument("--base_config", type=Path, default=None, help="Defaults to vits_engine/configs/vits_vi.json.")
    parser.add_argument("--text_cleaner", default="vietnamese_cleaners")
    parser.add_argument("--phonemizer", default="espeak")
    parser.add_argument("--phoneme_language", default="vi")
    parser.add_argument("--sample_rate", type=int, default=24000)
    parser.add_argument("--test_sentences", type=Path, default=None, help="Text file with one sentence per line.")
    args = parse_resume_args(parser)
    if args.sample_rate <= 0:
        parser.error("--sample_rate must be greater than 0")
    return args


def load_test_sentences(path: Path | None) -> list[list[str]]:
    if path is None:
        return [[line] for line in DEFAULT_TEST_SENTENCES]
    lines = [line.strip() for line in path.read_text(encoding="utf8").splitlines()]
    sentences = [[line] for line in lines if line]
    if not sentences:
        raise ValueError(f"No sentences in {path}")
    return sentences


args = parse_run_args()

AI_ROOT = Path(os.environ.get("AI_ROOT", str(Path(__file__).resolve().parents[3]))).resolve()
DATA_ROOT = (args.data_root or AI_ROOT / "data").resolve()
OUTPUT_ROOT = (args.output_root or AI_ROOT / "vits_runs").resolve()
BASE_CONFIG = (args.base_config or AI_ROOT / "vits_engine" / "configs" / "vits_vi.json").resolve()

DATASET_PATH = str(DATA_ROOT / args.dataset)
OUTPUT_PATH = str(OUTPUT_ROOT / args.lang_tag / args.run_name)

VI_CHARACTERS = build_vi_characters_config()

dataset_config = build_dataset_config(
    dataset_name=args.dataset,
    dataset_path=DATASET_PATH,
    meta_file=args.meta_file,
    language=args.lang_tag,
)

audio_config = build_audio_config(
    sample_rate=args.sample_rate,
)

config = build_vits_config(
    run_name=args.run_name,
    output_path=OUTPUT_PATH,
    dataset_config=dataset_config,
    audio_config=audio_config,
    text_cleaner=args.text_cleaner,
    phonemizer=args.phonemizer,
    phoneme_language=args.phoneme_language,
    test_sentences=load_test_sentences(args.test_sentences),
    characters=VI_CHARACTERS,
    continue_path=args.continue_path,
    restore_path=args.restore_path,
    restore_config=args.restore_config,
    base_config=str(BASE_CONFIG),
    epochs=args.epochs,
    batch_size=args.batch_size,
    eval_batch_size=args.eval_batch_size,
    num_workers=args.num_workers,
    num_eval_workers=args.num_eval_workers,
    lr_gen=args.lr_gen,
    lr_disc=args.lr_disc,
)

# Vietnamese fine-tuning profile: slower learning rates, stronger mel weight and
# a longer text window than the English baseline.
config.lr_gen = 1e-4
config.lr_disc = 2e-5
config.mel_loss_alpha = 60.0
config.dur_loss_alpha = 1.3
config.disc_loss_alpha = 0.5
config.gen_loss_alpha = 1.0
config.feat_loss_alpha = 1.0
config.kl_loss_alpha = 1.0
config.batch_group_size = 5

config.min_audio_len = args.sample_rate * 1
config.max_audio_len = args.sample_rate * 14
config.min_text_len = 4
config.max_text_len = 260

config.save_step = 2000
config.save_n_checkpoints = 30
config.save_all_best = True
config.save_best_after = 2000
config.target_loss = "loss_mel"

config.model_args.inference_noise_scale = 0.35
config.model_args.inference_noise_scale_dp = 0.6

run_training(
    config=config,
    dataset_config=dataset_config,
    output_path=OUTPUT_PATH,
    continue_path=args.continue_path,
    restore_path=args.restore_path,
)
