import os
import sys
import time
import uuid
import threading
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional, List

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

AI_ROOT = Path(os.environ.get("AI_ROOT", str(Path(__file__).resolve().parents[2]))).resolve()

VITS_ROOT = AI_ROOT / "vits_engine"
VITS_RUNS = AI_ROOT / "vits_runs"

WEB_ROOT = AI_ROOT / "web"
FE_ROOT = WEB_ROOT / "fe"
OUTPUT_ROOT = WEB_ROOT / "output"
RUNTIME_ROOT = WEB_ROOT / "runtime"
_VENV_PYTHON = AI_ROOT / "tts" / "bin" / "python"
# The web server and the TTS environment are different interpreters.
VITS_PYTHON = os.environ.get("VITS_PYTHON", str(_VENV_PYTHON if _VENV_PYTHON.is_file() else sys.executable))

USE_CUDA = os.environ.get("USE_CUDA", "0") == "1"


app = FastAPI(title="Local TTS Web Demo")

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)

app.mount("/output", StaticFiles(directory=str(OUTPUT_ROOT)), name="output")


class GenerateRequest(BaseModel):
    model: str
    lang: str
    text: str

    length_scale: float = 1.0
    noise_scale: float = 0.667
    noise_scale_dp: float = 0.8


JOBS: Dict[str, Dict[str, Any]] = {}

def make_id() -> str:
    return time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]


def set_job(job_id: str, **kwargs):
    if job_id in JOBS:
        JOBS[job_id].update(kwargs)


def add_log(job_id: str, line: str):
    job = JOBS.get(job_id)
    if not job:
        return

    logs = job.setdefault("logs", [])
    logs.append(line.rstrip())

    if len(logs) > 120:
        del logs[:-120]


def run_cmd(job_id: str, cmd: List[str], cwd: Path, env_extra: Optional[Dict[str, str]] = None) -> int:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)

    add_log(job_id, "CWD: " + str(cwd))
    add_log(job_id, "CMD: " + " ".join(str(x) for x in cmd))

    proc = subprocess.Popen(
        [str(x) for x in cmd],
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    progress = 5
    set_job(job_id, progress=progress)

    while True:
        line = proc.stdout.readline() if proc.stdout else ""
        if line:
            add_log(job_id, line)
            progress = min(progress + 2, 95)
            set_job(job_id, progress=progress)
            continue

        if proc.poll() is not None:
            break

        progress = min(progress + 1, 90)
        set_job(job_id, progress=progress)
        time.sleep(1)

    if proc.stdout:
        for line in proc.stdout:
            add_log(job_id, line)

    return proc.returncode


def public_audio_url(path: Path) -> str:
    return "/output/" + path.relative_to(OUTPUT_ROOT).as_posix()


def ensure_file(path: Path, message: str):
    if not path.is_file():
        raise RuntimeError(f"{message}: {path}")


def ensure_dir(path: Path, message: str):
    if not path.is_dir():
        raise RuntimeError(f"{message}: {path}")


def find_vits_run(lang: str) -> Dict[str, Path]:
    """Pick the newest run with a checkpoint, so renamed runs keep working.

    Override with VITS_RUN_EN / VITS_RUN_VI (absolute, or relative to
    vits_runs/<lang>/) to pin a specific run.
    """
    lang_root = VITS_RUNS / lang
    override = os.environ.get(f"VITS_RUN_{lang.upper()}")

    if override:
        run_dir = Path(override).expanduser()
        if not run_dir.is_absolute():
            run_dir = lang_root / run_dir
        if not run_dir.is_dir():
            raise RuntimeError(f"Không thấy folder VITS run: {run_dir}")
    else:
        checkpoints = list(lang_root.rglob("best_model.pth")) if lang_root.is_dir() else []
        if not checkpoints:
            raise RuntimeError(f"Không thấy best_model.pth nào trong {lang_root}")
        run_dir = max((p.parent for p in checkpoints),
                      key=lambda p: (p / "best_model.pth").stat().st_mtime)

    config_path = run_dir / "config.json"
    checkpoint_path = run_dir / "best_model.pth"

    if not config_path.is_file():
        raise RuntimeError(f"Không thấy config.json: {config_path}")

    if not checkpoint_path.is_file():
        raise RuntimeError(f"Không thấy best_model.pth: {checkpoint_path}")

    return {
        "run_dir": run_dir,
        "config": config_path,
        "checkpoint": checkpoint_path,
    }



def generate_vits(job_id: str, req: GenerateRequest) -> Path:
    lang = req.lang.strip().lower()
    text = req.text.strip()

    out_dir = OUTPUT_ROOT / "vits"
    out_dir.mkdir(parents=True, exist_ok=True)

    name = f"{lang}_{make_id()}"
    final_wav = out_dir / f"{name}.wav"

    vits = find_vits_run(lang)

    cmd = [
        VITS_PYTHON,
        "-m",
        "TTS.bin.synthesize",
        "--text",
        text,
        "--model_path",
        str(vits["checkpoint"]),
        "--config_path",
        str(vits["config"]),
        "--out_path",
        str(final_wav),
        "--length_scale",
        str(req.length_scale),
        "--noise_scale",
        str(req.noise_scale),
        "--noise_scale_dp",
        str(req.noise_scale_dp),
    ]

    device = "cuda" if USE_CUDA else "cpu"
    cmd += ["--device", device]

    env = {
        "PYTHONPATH": str(VITS_ROOT),
    }

    code = run_cmd(job_id, cmd, VITS_ROOT, env)

    if code != 0:
        raise RuntimeError(f"VITS lỗi, exit code = {code}")

    ensure_file(final_wav, "VITS chạy xong nhưng không thấy wav output")
    return final_wav

# ============================================================
# API
# ============================================================

@app.get("/")
def index():
    return FileResponse(str(FE_ROOT / "index.html"))


@app.get("/style.css")
def style():
    return FileResponse(str(FE_ROOT / "style.css"))


@app.get("/app.js")
def frontend_js():
    return FileResponse(str(FE_ROOT / "app.js"))


@app.get("/api/health")
def health():
    runs = {}
    for lang in ("en", "vi"):
        try:
            runs[lang] = str(find_vits_run(lang)["run_dir"])
        except RuntimeError as exc:
            runs[lang] = f"unavailable: {exc}"

    return {
        "status": "ok",
        "ai_root": str(AI_ROOT),
        "vits_root": str(VITS_ROOT),
        "output_root": str(OUTPUT_ROOT),
        "vits_python": VITS_PYTHON,
        "use_cuda": USE_CUDA,
        "runs": runs,
    }


@app.post("/api/generate")
def generate(req: GenerateRequest):
    model = req.model.strip().lower()
    lang = req.lang.strip().lower()
    text = req.text.strip()

    if model != "vits":
        raise HTTPException(status_code=400, detail="model phải là vits")

    if lang not in {"en", "vi"}:
        raise HTTPException(status_code=400, detail="lang phải là en hoặc vi")

    if not text:
        raise HTTPException(status_code=400, detail="text không được rỗng")

    job_id = uuid.uuid4().hex

    JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "progress": 0,
        "model": model,
        "lang": lang,
        "text": text,
        "audio_url": None,
        "file_path": None,
        "error": None,
        "logs": [],
    }

    thread = threading.Thread(
        target=generate_worker,
        args=(job_id, req),
        daemon=True,
    )
    thread.start()

    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = JOBS.get(job_id)

    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy job")

    return {
        "job_id": job_id,
        "status": job.get("status"),
        "progress": job.get("progress", 0),
        "model": job.get("model"),
        "lang": job.get("lang"),
        "audio_url": job.get("audio_url"),
        "file_path": job.get("file_path"),
        "error": job.get("error"),
        "logs": job.get("logs", [])[-80:],
    }



def generate_worker(job_id: str, req: GenerateRequest):
    try:
        model = req.model.strip().lower()
        lang = req.lang.strip().lower()
        text = req.text.strip()

        set_job(job_id, status="running", progress=3)
        add_log(job_id, f"Model: {model}")
        add_log(job_id, f"Lang: {lang}")
        add_log(job_id, f"Text: {text}")

        if model == "vits":
            add_log(job_id, f"length_scale: {req.length_scale}")
            add_log(job_id, f"noise_scale: {req.noise_scale}")
            add_log(job_id, f"noise_scale_dp: {req.noise_scale_dp}")
            wav_path = generate_vits(job_id, req)

        else:
            raise RuntimeError("model không hợp lệ")

        set_job(
            job_id,
            status="done",
            progress=100,
            audio_url=public_audio_url(wav_path),
            file_path=str(wav_path),
        )
        add_log(job_id, f"DONE: {wav_path}")

    except Exception as e:
        add_log(job_id, "ERROR: " + str(e))
        set_job(
            job_id,
            status="error",
            progress=100,
            error=str(e),
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
