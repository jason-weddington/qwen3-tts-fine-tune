"""Offline unit tests for MLX transcription wrapper and transcribe_worker."""

from __future__ import annotations

import json
import sys
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from qwen3_tts_ft import transcribe_worker
from qwen3_tts_ft.runner import CommandResult
from qwen3_tts_ft.transcribe import (
    DEFAULT_TRANSCRIBE_ENGINE,
    DEFAULT_TRANSCRIBE_LANGUAGE,
    DEFAULT_TRANSCRIBE_MODEL,
    TranscribeConfig,
    TranscribeError,
    resolve_mlx_python,
    transcribe_audio,
    transcribe_directory,
    transcribe_file,
)

_FORBIDDEN_ML_MODULES = frozenset({"torch", "qwen_tts", "mlx", "mlx_audio", "mlx_whisper"})


class _RecordingRunner:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[tuple[str, ...]] = []

    def run(
        self,
        args: Sequence[str],
        *,
        cwd: Any = None,
        env: Any = None,
        check: bool = True,
        timeout: float | None = None,
    ) -> CommandResult:
        del cwd, env, timeout
        argv = tuple(args)
        self.calls.append(argv)
        res = self._handler(argv)
        if check and res.returncode != 0:
            from qwen3_tts_ft.runner import CommandExecutionError

            raise CommandExecutionError(res)
        return res


def test_resolve_mlx_python_priority(tmp_path: Path) -> None:
    venv_arg = tmp_path / "arg_venv"
    venv_env = tmp_path / "env_venv"
    assert resolve_mlx_python("/explicit/py", venv_arg, environ={"MLX_VENV": str(venv_env)}) == (
        "/explicit/py"
    )
    assert resolve_mlx_python(None, venv_arg, environ={"MLX_VENV": str(venv_env)}) == str(
        venv_arg / "bin" / "python"
    )
    assert resolve_mlx_python(None, None, environ={"MLX_VENV": str(venv_env)}) == str(
        venv_env / "bin" / "python"
    )
    assert resolve_mlx_python(None, None, environ={}) == sys.executable


def test_transcribe_config_validation(tmp_path: Path) -> None:
    with pytest.raises(TranscribeError, match="Exactly one"):
        TranscribeConfig()
    with pytest.raises(TranscribeError, match="Exactly one"):
        TranscribeConfig(input_dir=tmp_path, audio=tmp_path / "a.wav")
    with pytest.raises(TranscribeError, match="engine"):
        TranscribeConfig(input_dir=tmp_path, engine="cloud")


def test_batch_transcribe_directory_skips_existing_writes_sidecars_and_no_blank_files(
    tmp_path: Path,
) -> None:
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    clip1 = clips_dir / "clip_0001.wav"
    clip2 = clips_dir / "clip_0002.flac"
    clip3 = clips_dir / "clip_0003.wav"
    clip4 = clips_dir / "clip_0004.wav"
    for p in (clip1, clip2, clip3, clip4):
        p.write_bytes(b"RIFF")

    # clip1 already has non-empty .txt -> skipped
    (clips_dir / "clip_0001.txt").write_text("Already transcribed.\n", encoding="utf-8")
    # clip3 has empty .txt -> should be re-queued!
    (clips_dir / "clip_0003.txt").write_text("   \n", encoding="utf-8")

    queued_seen: list[list[str]] = []

    def _handler(argv: tuple[str, ...]) -> CommandResult:
        files_json = Path(argv[argv.index("--files-json") + 1])
        files_list = json.loads(files_json.read_text(encoding="utf-8"))["files"]
        queued_seen.append(files_list)
        payload = {
            "engine": "mlx-audio",
            "model": DEFAULT_TRANSCRIBE_MODEL,
            "language": DEFAULT_TRANSCRIBE_LANGUAGE,
            "transcripts": {
                str(clip2): "  Second clip text. ",
                str(clip3): "Third clip text.",
                str(clip4): "   ",  # empty -> no sidecar created
            },
        }
        return CommandResult(args=argv, returncode=0, stdout=json.dumps(payload), stderr="")

    runner = _RecordingRunner(_handler)
    res = transcribe_directory(clips_dir, python_executable="/mlx/py", runner=runner)

    assert len(runner.calls) == 1
    assert runner.calls[0][0] == "/mlx/py"
    assert queued_seen == [[str(clip2), str(clip3), str(clip4)]]
    assert res.skipped_count == 1
    assert res.transcribed_count == 2
    assert res.empty_count == 1
    assert (clips_dir / "clip_0001.txt").read_text(encoding="utf-8") == "Already transcribed.\n"
    assert (clips_dir / "clip_0002.txt").read_text(encoding="utf-8") == "Second clip text.\n"
    assert (clips_dir / "clip_0003.txt").read_text(encoding="utf-8") == "Third clip text.\n"
    assert not (clips_dir / "clip_0004.txt").exists()

    # Running again without overwrite skips all 3 non-empty and still calls worker only for clip4
    runner2 = _RecordingRunner(
        lambda argv: CommandResult(
            args=argv,
            returncode=0,
            stdout=json.dumps(
                {"engine": "mlx-audio", "transcripts": {str(clip4): "Now non-empty"}}
            ),
            stderr="",
        )
    )
    res2 = transcribe_directory(clips_dir, runner=runner2)
    assert res2.skipped_count == 3
    assert res2.transcribed_count == 1

    # When all files have non-empty sidecars, zero worker calls are made
    runner3 = _RecordingRunner(lambda argv: pytest.fail(f"Unexpected call: {argv}"))
    res3 = transcribe_directory(clips_dir, runner=runner3)
    assert runner3.calls == []
    assert res3.skipped_count == 4
    assert res3.transcribed_count == 0

    # overwrite=True re-transcribes all files in a single batch call
    def _overwrite_handler(argv: tuple[str, ...]) -> CommandResult:
        files_json = Path(argv[argv.index("--files-json") + 1])
        files_list = json.loads(files_json.read_text(encoding="utf-8"))["files"]
        return CommandResult(
            args=argv,
            returncode=0,
            stdout=json.dumps(
                {
                    "engine": "mlx-audio",
                    "transcripts": {path: f"Fresh {idx}" for idx, path in enumerate(files_list)},
                }
            ),
            stderr="",
        )

    runner4 = _RecordingRunner(_overwrite_handler)
    res4 = transcribe_directory(clips_dir, overwrite=True, runner=runner4)
    assert len(runner4.calls) == 1
    assert res4.skipped_count == 0
    assert res4.transcribed_count == 4
    assert (clips_dir / "clip_0001.txt").read_text(encoding="utf-8") == "Fresh 0\n"


def test_single_file_transcribe_and_fail_closed(tmp_path: Path) -> None:
    wav = tmp_path / "single.wav"
    wav.write_bytes(b"RIFF")

    runner = _RecordingRunner(
        lambda argv: CommandResult(
            args=argv,
            returncode=0,
            stdout=json.dumps(
                {"engine": "mlx-whisper", "transcripts": {str(wav): "  Hello world.  "}}
            ),
            stderr="",
        )
    )
    text = transcribe_file(wav, prompt="domain terms", runner=runner)
    assert text == "Hello world."
    assert not wav.with_suffix(".txt").exists()
    assert "--prompt" in runner.calls[0]

    res_via_config = transcribe_audio(TranscribeConfig(audio=wav), runner=runner)
    assert res_via_config.mode == "single"
    assert res_via_config.records[0].transcript == "Hello world."

    with pytest.raises(TranscribeError, match="does not exist"):
        transcribe_file(tmp_path / "missing.wav", runner=runner)

    bad_runner = _RecordingRunner(
        lambda argv: CommandResult(args=argv, returncode=0, stdout="{bad-json", stderr="")
    )
    with pytest.raises(TranscribeError, match="malformed JSON"):
        transcribe_file(wav, runner=bad_runner)

    missing_key_runner = _RecordingRunner(
        lambda argv: CommandResult(
            args=argv, returncode=0, stdout=json.dumps({"transcripts": {}}), stderr=""
        )
    )
    with pytest.raises(TranscribeError, match="missing transcript"):
        transcribe_file(wav, runner=missing_key_runner)


def test_transcribe_worker_mlx_audio_kwarg_filtering_and_single_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav1 = tmp_path / "a.wav"
    wav2 = tmp_path / "b.wav"
    wav1.write_bytes(b"RIFF")
    wav2.write_bytes(b"RIFF")
    files_json = tmp_path / "files.json"
    files_json.write_text(json.dumps([str(wav1), str(wav2)]), encoding="utf-8")

    load_calls: list[str] = []
    generate_calls: list[tuple[str, dict[str, Any]]] = []

    class _RestrictedMlxAudioModel:
        def generate(self, audio_path: str, *, language: str = "en") -> dict[str, str]:
            generate_calls.append((audio_path, {"language": language}))
            print("NOISY MLX AUDIO STDOUT")
            return {"text": f" tx:{Path(audio_path).stem} "}

    def _fake_load_model(model_id: str) -> _RestrictedMlxAudioModel:
        load_calls.append(model_id)
        print("NOISY MODEL LOAD STDOUT")
        return _RestrictedMlxAudioModel()

    mlx_audio_mod = types.ModuleType("mlx_audio")
    mlx_audio_stt = types.ModuleType("mlx_audio.stt")
    mlx_audio_stt_utils = types.ModuleType("mlx_audio.stt.utils")
    mlx_audio_stt_utils.load_model = _fake_load_model  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "mlx_audio", mlx_audio_mod)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", mlx_audio_stt)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt.utils", mlx_audio_stt_utils)

    exit_code = transcribe_worker.main(
        [
            "--files-json",
            str(files_json),
            "--engine",
            "auto",
            "--language",
            "en",
            "--prompt",
            "ignored because generate() lacks prompt/initial_prompt",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "NOISY MODEL LOAD STDOUT" in captured.err
    assert "NOISY MLX AUDIO STDOUT" in captured.err

    payload = json.loads(captured.out)
    assert payload["engine"] == "mlx-audio"
    assert payload["model"] == DEFAULT_TRANSCRIBE_MODEL
    assert load_calls == [DEFAULT_TRANSCRIBE_MODEL]
    assert len(generate_calls) == 2
    assert payload["transcripts"][str(wav1)] == "tx:a"
    assert payload["transcripts"][str(wav2)] == "tx:b"

    # Also test generate() accepting initial_prompt and verbose
    class _PromptAcceptingModel:
        def generate(
            self,
            audio_path: str,
            *,
            language: str = "en",
            initial_prompt: str | None = None,
            verbose: bool = True,
        ) -> Any:
            assert verbose is False
            assert initial_prompt == "custom prompt"
            return types.SimpleNamespace(text=f"ok:{Path(audio_path).name}")

    mlx_audio_stt_utils.load_model = lambda _m: _PromptAcceptingModel()  # type: ignore[attr-defined]
    res2 = transcribe_worker.transcribe_files(
        [wav1],
        engine="mlx-audio",
        language="en",
        prompt="custom prompt",
    )
    assert res2["transcripts"][str(wav1)] == "ok:a.wav"


def test_transcribe_worker_auto_fallback_to_mlx_whisper_and_missing_both(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav = tmp_path / "c.wav"
    wav.write_bytes(b"RIFF")

    whisper_calls: list[tuple[str, str, dict[str, Any]]] = []

    def _fake_whisper_transcribe(
        audio: str,
        *,
        path_or_hf_repo: str,
        **kwargs: Any,
    ) -> dict[str, str]:
        whisper_calls.append((audio, path_or_hf_repo, kwargs))
        print("NOISY WHISPER STDOUT")
        return {"text": "  fallback transcript  "}

    fake_whisper = types.ModuleType("mlx_whisper")
    fake_whisper.transcribe = _fake_whisper_transcribe  # type: ignore[attr-defined]

    # Force ImportError on mlx_audio.stt.utils while providing mlx_whisper
    monkeypatch.setitem(sys.modules, "mlx_audio", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "mlx_audio.stt.utils", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "mlx_whisper", fake_whisper)

    exit_code = transcribe_worker.main(
        [
            "--audio",
            str(wav),
            "--engine",
            DEFAULT_TRANSCRIBE_ENGINE,
            "--prompt",
            "tech terms",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "NOISY WHISPER STDOUT" in captured.err
    payload = json.loads(captured.out)
    assert payload["engine"] == "mlx-whisper"
    assert payload["transcripts"][str(wav)] == "fallback transcript"
    assert whisper_calls[0][1] == DEFAULT_TRANSCRIBE_MODEL
    assert whisper_calls[0][2]["initial_prompt"] == "tech terms"
    assert whisper_calls[0][2]["verbose"] is False

    # Missing both fails closed with exit 1
    monkeypatch.setitem(sys.modules, "mlx_whisper", None)  # type: ignore[arg-type]
    fail_code = transcribe_worker.main(["--audio", str(wav)])
    assert fail_code == 1
    assert capsys.readouterr().err != ""


def test_infer_whisper_processor_repo_variants() -> None:
    infer = transcribe_worker._infer_whisper_processor_repo
    assert infer("mlx-community/whisper-large-v3-turbo") == "openai/whisper-large-v3-turbo"
    assert infer("mlx-community/whisper-large-v3-mlx") == "openai/whisper-large-v3"
    assert infer("mlx-community/whisper-large-v3-4bit") == "openai/whisper-large-v3"
    assert infer("mlx-community/whisper-large-v3-8bit") == "openai/whisper-large-v3"
    assert infer("mlx-community/whisper-medium-fp16") == "openai/whisper-medium"
    assert infer("mlx-community/whisper-small-bf16") == "openai/whisper-small"
    assert infer("mlx-community/whisper-base-q4") == "openai/whisper-base"
    assert infer("mlx-community/whisper-tiny-q8") == "openai/whisper-tiny"
    assert infer("mlx-community/whisper-large-v3-turbo-mlx-4bit") == "openai/whisper-large-v3-turbo"
    assert infer("org/WHISPER-LARGE-V3-MLX-8BIT") == "openai/whisper-large-v3"
    assert infer("/tmp/models/whisper-small.en-4bit/") == "openai/whisper-small.en"
    assert infer("mlx-community/parakeet-tdt-0.6b-v2") == "openai/whisper-large-v3-turbo"
    assert infer("mlx-community/whisper-mlx") == "openai/whisper-large-v3-turbo"
    assert infer("mlx-community/whisper-") == "openai/whisper-large-v3-turbo"


def test_transcribe_worker_mlx_audio_whisper_processor_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav = tmp_path / "sample.wav"
    wav.write_bytes(b"RIFF")

    processor_loads: list[str] = []

    class _FakeWhisperProcessor:
        @classmethod
        def from_pretrained(cls, repo_id: str) -> object:
            del cls
            processor_loads.append(repo_id)
            print("NOISY TRANSFORMERS STDOUT")
            return {"processor_repo": repo_id}

    class _FakeMlxWhisperModel:
        def __init__(self) -> None:
            self._processor: Any = None

        def generate(self, audio_path: str, *, language: str = "en") -> dict[str, str]:
            del audio_path, language
            if self._processor is None:
                raise ValueError("Processor not found")
            return {"text": f"ok:{self._processor['processor_repo']}"}

    models_created: list[_FakeMlxWhisperModel] = []

    def _fake_load_model(model_id: str) -> _FakeMlxWhisperModel:
        del model_id
        model = _FakeMlxWhisperModel()
        models_created.append(model)
        return model

    mlx_audio_mod = types.ModuleType("mlx_audio")
    mlx_audio_stt = types.ModuleType("mlx_audio.stt")
    mlx_audio_stt_utils = types.ModuleType("mlx_audio.stt.utils")
    mlx_audio_stt_utils.load_model = _fake_load_model  # type: ignore[attr-defined]

    transformers_mod = types.ModuleType("transformers")
    transformers_mod.WhisperProcessor = _FakeWhisperProcessor  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "mlx_audio", mlx_audio_mod)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", mlx_audio_stt)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt.utils", mlx_audio_stt_utils)
    monkeypatch.setitem(sys.modules, "transformers", transformers_mod)

    cases = [
        ("mlx-community/whisper-large-v3-turbo", "openai/whisper-large-v3-turbo"),
        ("mlx-community/whisper-large-v3-mlx", "openai/whisper-large-v3"),
        ("mlx-community/whisper-medium-4bit", "openai/whisper-medium"),
        ("mlx-community/whisper-large-v3-turbo-mlx-4bit", "openai/whisper-large-v3-turbo"),
        ("/local/cache/whisper-small-8bit/", "openai/whisper-small"),
        ("mlx-community/distil-asr-custom", "openai/whisper-large-v3-turbo"),
    ]

    for model_id, expected_repo in cases:
        processor_loads.clear()
        models_created.clear()
        exit_code = transcribe_worker.main(
            ["--audio", str(wav), "--engine", "mlx-audio", "--model", model_id]
        )
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "NOISY TRANSFORMERS STDOUT" in captured.err
        payload = json.loads(captured.out)
        assert processor_loads == [expected_repo]
        assert models_created[0]._processor == {"processor_repo": expected_repo}
        assert payload["transcripts"][str(wav)] == f"ok:{expected_repo}"


def test_transcribe_worker_mlx_audio_leaves_initialized_or_absent_processor_untouched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wav = tmp_path / "sample.wav"
    wav.write_bytes(b"RIFF")

    sentinel_processor = object()

    class _PreinitializedModel:
        def __init__(self) -> None:
            self._processor = sentinel_processor

        def generate(self, audio_path: str, *, language: str = "en") -> dict[str, str]:
            del audio_path, language
            assert self._processor is sentinel_processor
            return {"text": "preinit"}

    class _NoProcessorAttrModel:
        def generate(self, audio_path: str, *, language: str = "en") -> dict[str, str]:
            del audio_path, language
            return {"text": "no-attr"}

    current_model: Any = None

    mlx_audio_mod = types.ModuleType("mlx_audio")
    mlx_audio_stt = types.ModuleType("mlx_audio.stt")
    mlx_audio_stt_utils = types.ModuleType("mlx_audio.stt.utils")
    mlx_audio_stt_utils.load_model = lambda _m: current_model  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "mlx_audio", mlx_audio_mod)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", mlx_audio_stt)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt.utils", mlx_audio_stt_utils)
    # Fail if transformers is imported
    monkeypatch.setitem(sys.modules, "transformers", None)  # type: ignore[arg-type]

    preinit_model = _PreinitializedModel()
    current_model = preinit_model
    res1 = transcribe_worker.transcribe_files(
        [wav], model="mlx-community/whisper-large-v3-turbo", engine="mlx-audio"
    )
    assert res1["transcripts"][str(wav)] == "preinit"
    assert preinit_model._processor is sentinel_processor

    no_attr_model = _NoProcessorAttrModel()
    current_model = no_attr_model
    res2 = transcribe_worker.transcribe_files(
        [wav], model="mlx-community/parakeet-tdt-0.6b-v2", engine="mlx-audio"
    )
    assert res2["transcripts"][str(wav)] == "no-attr"
    assert not hasattr(no_attr_model, "_processor")


def test_transcribe_imports_no_forbidden_ml_modules() -> None:
    assert _FORBIDDEN_ML_MODULES.isdisjoint(sys.modules)
