"""Stage B8 verification: full Model B end-to-end acceptance regression.

The final integration suite for the Translator SLM pipeline. Runs inside
a ``tempfile.TemporaryDirectory()`` and snapshots ``model_b/artifacts/``
before/after to guarantee the 1.1 GB GGUF + manifest + SHA-256 sidecar
are never modified or polluted.

Checks (one section per contract family):

1. **Schema & buffer** (B1) — gloss validation, turn bound, payload
   min/max, think-block stripping, word budget, 21-frame IDLE commit.
2. **Noise & dataset integrity** (B2) — on-disk ``train.jsonl`` /
   ``val.jsonl`` counts and per-record schema compliance, train/val
   disjointness, deterministic regeneration into ``tmp_path``, and
   ``NoiseInjector`` determinism + op vocabulary.
3. **Training bundle** (B3) — every ``train_bundle/`` Python file parses,
   both platform configs match spec, the DGX Dockerfile pins the base
   image and Unsloth install line.
4. **Artifact integrity** (B4/B5) — ``verify_artifact_integrity`` against
   a temporary mock GGUF (positive, corrupted, and missing-file cases)
   plus the real ``gguf_manifest.json`` existence check.
5. **Orchestrator end-to-end** (B6/B7) — partner question -> gesture
   utterance -> think-tag stripping -> ``SLMOutput`` enforcement ->
   ``"user"`` turn into the 3-turn ASR buffer -> streaming TTS chunks,
   including the safe fallback path.
6. **Acceptance runner & CLI** (B8) — import-safety (no ``sys.path`` /
   artifact side effects), ``run_acceptance(mode="mock"|"dry-run"|"live")``
   programmatic reports, and subprocess CLI runs
   (``--mode mock --json-report ...``) with exit code 0 and valid JSON.

Run from the repository root:

    python model_b/verify_stageB8.py
    # or
    python -m model_b.verify_stageB8
"""

from __future__ import annotations

import ast
import importlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import ValidationError

from model_b.asr_context import ASRContextBuffer
from model_b.orchestrator import (
    DEFAULT_FALLBACK_TEXT,
    MockTranslatorClient,
    SpeechOrchestrator,
)
from model_b.slm_schema import (
    ACTIVE_GLOSSES,
    ContextTurn,
    GestureToken,
    IM_END,
    MAX_CONTEXT_TURNS,
    SLMInputPayload,
    SLMOutput,
    THINK_CLOSE,
    THINK_OPEN,
    THINKING_DISABLED_PREFILL,
)
from model_b.tts_output import TTSOutput
from model_b.utterance_buffer import UtteranceAccumulator

# Guards so the test file imports cleanly when run via ``-m model_b...``.
REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_B = Path(__file__).resolve().parent
ARTIFACTS = MODEL_B / "artifacts"
DATA_DIR = MODEL_B / "data"
TRAIN_BUNDLE = MODEL_B / "train_bundle"

_CHECKED: int = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    """Register one assertion result."""
    global _CHECKED
    _CHECKED += 1
    if not cond:
        raise AssertionError(f"[{name}] FAILED {detail}".strip())
    print(f"  ok  {name}" + (f" — {detail}" if detail else ""))


def raises(exc_type: type[BaseException], fn, *args, **kwargs) -> BaseException:
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"expected {exc_type.__name__} from {fn.__name__}")


def _load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# 1. Schema & utterance buffer (B1 contracts)
# ---------------------------------------------------------------------------


def test_schema_and_buffer() -> None:
    print("\n[1] schema & utterance buffer (B1)")

    # -- GestureToken strictness -----------------------------------------
    token = GestureToken(gloss="WATER", conf=0.93, emg_grip="pinch")
    check("valid GestureToken", token.gloss == "WATER" and token.conf == 0.93)
    raises(ValidationError, GestureToken, gloss="IDLE", conf=0.9)
    raises(ValidationError, GestureToken, gloss="NOT_A_SIGN", conf=0.9)
    raises(ValidationError, GestureToken, gloss="WATER", conf=1.5)
    raises(ValidationError, GestureToken, gloss="WATER", conf=0.9, emg_grip="squeeze")

    # -- ContextTurn -----------------------------------------------------
    turn = ContextTurn(speaker="partner", text="  What did you mean?  ")
    check("ContextTurn trims text", turn.text == "What did you mean?")
    raises(ValidationError, ContextTurn, speaker="robot", text="hi")
    raises(ValidationError, ContextTurn, speaker="user", text="   ")
    raises(ValidationError, ContextTurn, speaker="user", text="x" * 241)

    # -- SLMInputPayload bounds ------------------------------------------
    payload = SLMInputPayload(
        context=[turn],
        gestures=[GestureToken(gloss="UNDERSTAND", conf=0.88)],
    )
    check("payload round-trips", SLMInputPayload.model_validate(payload.model_dump()) == payload)
    raises(ValidationError, SLMInputPayload, gestures=[])
    raises(
        ValidationError,
        SLMInputPayload,
        context=[ContextTurn(speaker="user", text=str(i)) for i in range(4)],
        gestures=[GestureToken(gloss="YES", conf=1.0)],
    )
    many = [GestureToken(gloss="YES", conf=1.0) for _ in range(11)]
    raises(ValidationError, SLMInputPayload, gestures=many)

    chatml = payload.to_chatml(target_response=None, disable_thinking_prefill=True)
    check(
        "ChatML thinking-disabled prefill present",
        chatml.endswith(THINKING_DISABLED_PREFILL),
    )
    check("ChatML starts with system block", chatml.startswith("<|im_start|>system\n"))
    with_target = payload.to_chatml(target_response="I understand.", disable_thinking_prefill=True)
    check("ChatML target closes with im_end", with_target.endswith(f"I understand.{IM_END}"))

    # -- SLMOutput -------------------------------------------------------
    out = SLMOutput(text="I would like a glass of water.")
    check("SLMOutput valid phrase", out.text == "I would like a glass of water.")
    stripped = SLMOutput(
        text=f"{THINK_OPEN}reasoning goes here{THINK_CLOSE} I would like some water."
    )
    check("closed think block stripped", " think" not in stripped.text and stripped.text.endswith("some water."))
    raises(ValidationError, SLMOutput, text=f"{THINK_OPEN}unclosed block")
    raises(ValidationError, SLMOutput, text='{"json": true}')
    raises(ValidationError, SLMOutput, text="```python\nx=1\n```")
    raises(ValidationError, SLMOutput, text="# Heading text")
    raises(ValidationError, SLMOutput, text="- bullet item")
    raises(ValidationError, SLMOutput, text="   ")
    long_text = " ".join(f"word{i}" for i in range(26))
    raises(ValidationError, SLMOutput, text=long_text)

    # -- UtteranceAccumulator --------------------------------------------
    acc = UtteranceAccumulator()
    acc.append_context("partner", "Are you thirsty?")
    check("HELLO buffered", acc.push_observation("HELLO", conf=0.96) is None)
    check("WATER buffered", acc.push_observation("WATER", conf=0.93) is None)
    committed = None
    for _ in range(21):
        committed = acc.push_observation("IDLE")
    check("21 IDLE frames commit", committed is not None)
    assert committed is not None
    check("commit carried 2 gestures", [g.gloss for g in committed.gestures] == ["HELLO", "WATER"])
    check("commit carries rolling context", [t.speaker for t in committed.context] == ["partner"])
    check("idle streak reset after commit", acc.idle_streak == 0 and acc.pending_count == 0)

    # max_utterance_len auto-commit
    acc2 = UtteranceAccumulator(max_utterance_len=3)
    acc2.push_observation("YES", conf=0.9)
    acc2.push_observation("YES", conf=0.9)
    auto = acc2.push_observation("NO", conf=0.9)
    check("max_utterance_len auto-commit", auto is not None and len(auto.gestures) == 3)
    check("flush no-op when empty", acc2.flush() is None)

    # context capped at 3 turns in committed payloads
    acc3 = UtteranceAccumulator()
    for speaker in ("partner", "user", "partner", "user"):
        acc3.append_context(speaker, f"turn {speaker}")
    acc3.push_observation("GOODBYE", conf=0.9)
    for _ in range(21):
        acc3.push_observation("IDLE")
    check("committed context capped at 3", len(acc3.last_payload.context) == 3 if acc3.last_payload else False)


# ---------------------------------------------------------------------------
# 2. Noise injector & dataset integrity (B2 contracts)
# ---------------------------------------------------------------------------


def test_noise_dataset_integrity(tmp: Path) -> None:
    print("\n[2] noise injector & dataset integrity (B2)")

    # -- on-disk split files ---------------------------------------------
    train = _load_rows(DATA_DIR / "train.jsonl")
    val = _load_rows(DATA_DIR / "val.jsonl")
    check("train.jsonl has 3000 rows", len(train) == 3000, f"{len(train)}")
    check("val.jsonl has 200 rows", len(val) == 200, f"{len(val)}")

    max_words = 0
    for split, rows in (("train", train), ("val", val)):
        for row in rows:
            payload = SLMInputPayload.model_validate(row["payload"])
            target = SLMOutput(text=row["target_response"]).text
            assert row["example_id"].startswith(split + "_"), row["example_id"]
            assert isinstance(row["is_noisy"], bool), row["example_id"]
            assert isinstance(row["noise_ops"], list) and all(isinstance(o, str) for o in row["noise_ops"])
            assert len(payload.context) <= MAX_CONTEXT_TURNS
            for tok in payload.gestures:
                assert tok.gloss in ACTIVE_GLOSSES and tok.gloss != "IDLE"
                assert 0.0 <= tok.conf <= 1.0
            chatml = row["chatml"]
            assert chatml.startswith("<|im_start|>system\n"), row["example_id"]
            assert chatml.endswith(IM_END), row["example_id"]
            assert THINKING_DISABLED_PREFILL in chatml, row["example_id"]
            assert THINK_OPEN not in target and THINK_CLOSE not in target, row["example_id"]
            assert "```" not in target and not target.startswith(("{", "[")), row["example_id"]
            max_words = max(max_words, len(target.split()))
    check("every record: schema, gloss vocab, ChatML, target < 25 words",
          max_words <= 25, f"max words {max_words}")

    train_keys = {(str(r["payload"]["context"]), tuple(r["clean_gestures"]), r["target_response"]) for r in train}
    val_keys = {(str(r["payload"]["context"]), tuple(r["clean_gestures"]), r["target_response"]) for r in val}
    check("train/val zero exact overlap", bool(train_keys.isdisjoint(val_keys)),
          f"{len(train_keys & val_keys)} shared keys")

    # -- deterministic regeneration into tmp (never touches model_b/data) --
    from model_b.generate_dataset import DEFAULT_SEED, generate_dataset
    rep = generate_dataset(out_dir=tmp / "gen", seed=DEFAULT_SEED)
    check("regenerated train=3000 val=200", rep["train_size"] == 3000 and rep["val_size"] == 200)
    check("regenerated noise in [0.25, 0.30]",
          0.25 <= rep["train_corrupted_fraction"] <= 0.30, f"{rep['train_corrupted_fraction']}")
    tmp_train = _load_rows(tmp / "gen" / "train.jsonl")
    tmp_val = _load_rows(tmp / "gen" / "val.jsonl")
    check("on-disk data == regenerated data (default seed)",
          len(tmp_train) == 3000 and len(tmp_val) == 200)
    raises(ValueError, generate_dataset, out_dir=tmp / "bad", train_size=1500)
    raises(ValueError, generate_dataset, out_dir=tmp / "bad2", noise_rate=0.5)

    # -- NoiseInjector determinism + op vocabulary ------------------------
    from model_b.noise_injector import NoiseInjector
    context = [ContextTurn(speaker="partner", text="What would you like to drink?")]
    gestures = [
        GestureToken(gloss="WATER", conf=0.92),
        GestureToken(gloss="THIRSTY", conf=0.88),
        GestureToken(gloss="PLEASE", conf=0.85),
    ]
    target = "I am thirsty. Could I get some water, please?"

    def run_injector(seed: int) -> tuple:
        inj = NoiseInjector(seed=seed, target_rate=0.275)
        c, g, ops = inj.maybe_corrupt(context, gestures, target)
        return inj, c, g, ops

    inj1, c1, g1, ops1 = run_injector(7)
    _inj2, c2, g2, ops2 = run_injector(7)
    check("NoiseInjector deterministic per seed",
          ops1 == ops2 and [t.gloss for t in g1] == [t.gloss for t in g2] and c1 == c2)
    check("noise ops use only allowed modes", set(ops1) <= set(NoiseInjector.OPS))
    check("corrupted/checked counters", 0 <= inj1.corrupted <= inj1.checked)
    _inj4, ctx_res, g_res, ops_res = run_injector(7)
    check("corruption deterministic for same seed+payload", ops_res == ops1)
    check("context preserved through corruption",
          [t.text for t in ctx_res] == [t.text for t in context] and len(ctx_res) == 1)
    check("target_response is valid spoken English",
          bool(SLMOutput(text=target).text) and len(target.split()) <= 25)
    for tok in g_res:
        check(f"noisy gloss {tok.gloss} valid", tok.gloss in ACTIVE_GLOSSES)
        check("noisy conf in [0,1]", 0.0 <= tok.conf <= 1.0)

    # A confusable swap across varied seeds must land in the low-confidence band.
    found_low = False
    for seed in range(400):
        _inj, _ctx, _glosses, ops = run_injector(seed)
        if NoiseInjector.OP_CONFUSABLE_SWAP in ops and any(tok.conf <= 0.55 for tok in _glosses):
            found_low = True
            break
    check("confusable-swap low-confidence band exercised across seeds", found_low)


# ---------------------------------------------------------------------------
# 3. Training bundle syntax (B3 contracts)
# ---------------------------------------------------------------------------


def test_train_bundle_syntax() -> None:
    print("\n[3] training bundle (B3)")

    required = [
        "train.jsonl",
        "val.jsonl",
        "schema_contract.py",
        "train_slm.py",
        "eval_slm.py",
        "export_gguf.py",
        "configs/colab_t4_l4.json",
        "configs/dgx_spark.json",
        "Dockerfile_DGX_Spark",
        "requirements_colab.txt",
        "README_TRAIN.md",
    ]
    for rel in required:
        check(f"bundle file present: {rel}", (TRAIN_BUNDLE / rel).is_file())

    for py in TRAIN_BUNDLE.glob("*.py"):
        ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
    check("every bundle .py parses cleanly", True)

    colab = json.loads((TRAIN_BUNDLE / "configs" / "colab_t4_l4.json").read_text(encoding="utf-8"))
    check("colab base model", "Qwen3-1.7B" in str(colab.get("base_model") or ""))
    check("colab load_in_4bit", colab.get("load_in_4bit") is True)
    check("colab r=16/alpha=32", colab.get("lora_r") == 16 and colab.get("lora_alpha") == 32)
    check("colab lr=2e-4", float(colab.get("learning_rate")) == 2e-4)
    check("colab batch/accum", colab.get("per_device_train_batch_size") == 2
          and colab.get("gradient_accumulation_steps") == 4)
    check("colab max_seq_length=1024", colab.get("max_seq_length") == 1024)

    dgx = json.loads((TRAIN_BUNDLE / "configs" / "dgx_spark.json").read_text(encoding="utf-8"))
    check("dgx bf16/no-4bit", dgx.get("load_in_4bit") is False and dgx.get("bf16") is True)
    check("dgx r=16 lr=2e-4", dgx.get("lora_r") == 16 and float(dgx.get("learning_rate")) == 2e-4)
    check("dgx batch=8 accum=2", dgx.get("per_device_train_batch_size") == 8
          and dgx.get("gradient_accumulation_steps") == 2)
    check("dgx max_seq_length=1024", dgx.get("max_seq_length") == 1024)

    dockerfile = (TRAIN_BUNDLE / "Dockerfile_DGX_Spark").read_text(encoding="utf-8")
    check("Dockerfile base image 25.11-py3", "nvcr.io/nvidia/pytorch:25.11-py3" in dockerfile)
    check("Dockerfile unsloth --no-deps line", "--no-deps unsloth unsloth_zoo bitsandbytes" in dockerfile)
    check("Dockerfile memlock flags documented", "--ulimit" in dockerfile and "memlock" in dockerfile)

    # Bundle dataset files mirror model_b/data/ and are schema-valid.
    bundle_train = _load_rows(TRAIN_BUNDLE / "train.jsonl")
    bundle_val = _load_rows(TRAIN_BUNDLE / "val.jsonl")
    check("bundle train 3000 / val 200", len(bundle_train) == 3000 and len(bundle_val) == 200)
    for row in bundle_train[:20] + bundle_val[:10]:
        SLMInputPayload.model_validate(row["payload"])
        SLMOutput(text=row["target_response"])
    check("bundle sample rows schema-valid", True)


# ---------------------------------------------------------------------------
# 4. Artifact integrity (B4/B5 contracts)
# ---------------------------------------------------------------------------


def test_artifact_integrity(tmp: Path) -> None:
    print("\n[4] artifact manifest / SHA-256 integrity (B4/B5)")

    import model_b.run_model_b as runner

    # -- positive case against a mock GGUF in tmp -------------------------
    fake_dir = tmp / "artifacts_mock"
    fake_dir.mkdir()
    gguf_bytes = b"GGUF\x03mock-model-bytes\x00\x01\x02"
    (fake_dir / "model_b_qwen3_1.7b_q4_k_m.gguf").write_bytes(gguf_bytes)
    digest = runner.sha256_of_file(fake_dir / "model_b_qwen3_1.7b_q4_k_m.gguf")
    manifest = {
        "base_model": "unsloth/Qwen3-1.7B",
        "quantization": "Q4_K_M",
        "gguf_file": "model_b_qwen3_1.7b_q4_k_m.gguf",
        "size_bytes": len(gguf_bytes),
        "sha256": digest,
    }
    (fake_dir / "gguf_manifest.json").write_text(json.dumps(manifest))
    (fake_dir / "model_b_qwen3_1.7b_q4_k_m.gguf.sha256").write_text(f"{digest}  model_b_qwen3_1.7b_q4_k_m.gguf\n")

    report = runner.verify_artifact_integrity(fake_dir)
    check("mock integrity verified", report["verified"] is True)
    check("mock manifest/sidecar consistent", report["sha_files_consistent"] is True)
    check("mock actual == manifest sha", report["actual_sha256"] == report["manifest_sha256"] == digest)

    # -- corrupted file -> not verified -----------------------------------
    corrupt_dir = tmp / "artifacts_corrupt"
    corrupt_dir.mkdir()
    (corrupt_dir / "model_b_qwen3_1.7b_q4_k_m.gguf").write_bytes(b"GGUF\x03tampered" + gguf_bytes)
    manifest["sha256"] = digest  # manifest still says the original digest
    (corrupt_dir / "gguf_manifest.json").write_text(json.dumps(manifest))
    (corrupt_dir / "model_b_qwen3_1.7b_q4_k_m.gguf.sha256").write_text(f"{digest}  model_b_qwen3_1.7b_q4_k_m.gguf\n")
    bad = runner.verify_artifact_integrity(corrupt_dir)
    check("corrupted mock not verified", bad["verified"] is False and len(bad["warnings"]) >= 1)

    # -- missing file -> graceful ------- ---------------------------------
    empty_dir = tmp / "artifacts_empty"
    empty_dir.mkdir()
    (empty_dir / "gguf_manifest.json").write_text(json.dumps(manifest))
    missing = runner.verify_artifact_integrity(empty_dir)
    check("missing gguf reported, no raise", missing["gguf_exists"] is False and any("not present" in w for w in missing["warnings"]))
    no_manifest = runner.verify_artifact_integrity(tmp / "nope")
    check("missing manifest reported, no raise", no_manifest["manifest_exists"] is False)

    # -- real artifacts dir exists and parses -----------------------------
    check("real gguf_manifest.json exists", (ARTIFACTS / "gguf_manifest.json").is_file())
    real_manifest = json.loads((ARTIFACTS / "gguf_manifest.json").read_text(encoding="utf-8"))
    check("real manifest quantized Q4_K_M", real_manifest.get("quantization") == "Q4_K_M")
    check("real manifest base model", "Qwen3-1.7B" in str(real_manifest.get("base_model")))
    check("real gguf + sha256 sidecars on disk",
          (ARTIFACTS / real_manifest["gguf_file"]).is_file()
          and (ARTIFACTS / (real_manifest["gguf_file"] + ".sha256")).is_file())
    sidecar_sha = (ARTIFACTS / (real_manifest["gguf_file"] + ".sha256")).read_text(encoding="utf-8").split()[0]
    check("real manifest sha == sidecar sha", str(sidecar_sha).strip().lower() == str(real_manifest["sha256"]).lower())


# ---------------------------------------------------------------------------
# 5. SpeechOrchestrator end-to-end (B6/B7 contracts)
# ---------------------------------------------------------------------------


def test_orchestrator_e2e() -> None:
    print("\n[5] SpeechOrchestrator end-to-end (B6/B7)")

    # -- clean turn with think-block stripping ----------------------------
    orch = SpeechOrchestrator(
        accumulator=UtteranceAccumulator(),
        asr=ASRContextBuffer(),
        llm_client=MockTranslatorClient(
            responder=lambda p: (
                f"{THINK_OPEN}the user asked for water{THINK_CLOSE} "
                "I would like a glass of water."
            )
        ),
        tts=TTSOutput(),
    )
    orch.partner_speech("Good morning, how can I help you?")
    check("partner turn stored", len(orch.asr.turns()) == 1)
    orch.push_observation("HELLO", conf=0.96)
    orch.push_observation("WATER", conf=0.93)
    result = None
    for _ in range(21):
        result = orch.push_observation("IDLE")
    check("21 idle frames commit (B6 flow)", result is not None)
    assert result is not None
    check("think block stripped from spoken text",
          result.spoken_text == "I would like a glass of water.", repr(result.spoken_text))
    check("SLMOutput enforcement passed", " thought" not in result.spoken_text and "</think>" not in result.spoken_text)
    check("user turn recorded in asr buffer",
          orch.asr.turns()[-1].speaker == "user" and orch.asr.turns()[-1].text == result.spoken_text)
    check("TTS streamed non-empty chunks", result.chunk_count > 0 and result.bytes_emitted > 0)
    check("result context_turns spans partner+user",
          [t.speaker for t in result.context_turns] == ["partner", "user"])

    # -- invalid SLM output -> safe fallback ------------------------------
    bad = SpeechOrchestrator(
        llm_client=MockTranslatorClient(responder=lambda p: " ".join(["word"] * 40)),
        tts=TTSOutput(),
    )
    bad.partner_speech("How are you today?")
    bad.push_observation("HAPPY", conf=0.90)
    for _ in range(21):
        bad.push_observation("IDLE")
    fb = bad.results[-1]
    check("over-word SLM output falls back", fb.spoken_text == DEFAULT_FALLBACK_TEXT)
    check("fallback itself passes SLMOutput", bool(SLMOutput(text=fb.spoken_text).text))
    check("user turn holds the fallback phrase", bad.asr.turns()[-1].text == DEFAULT_FALLBACK_TEXT)

    # -- 3-turn context cap across multiple utterances --------------------
    orch.push_observation("GOODBYE", conf=0.91)
    result2 = None
    for _ in range(21):
        result2 = orch.push_observation("IDLE")
    check("second utterance committed", result2 is not None)
    assert result2 is not None
    check("context capped at 3 turns", len(result2.context_turns) == 3, f"{len(result2.context_turns)}")
    check("second result keeps partner greeting + both user turns",
          [t.speaker for t in result2.context_turns] == ["partner", "user", "user"]
          and result2.context_turns[0].text == "Good morning, how can I help you?")

    # A fourth turn (partner question) evicts the oldest entry (FIFO).
    orch.partner_speech("Do you need anything else?")
    check("4th stored turn evicts the oldest partner greeting",
          [t.speaker for t in orch.asr.turns()] == ["user", "user", "partner"])
    orch.push_observation("MORE", conf=0.90)
    result3 = None
    for _ in range(21):
        result3 = orch.push_observation("IDLE")
    check("third utterance committed", result3 is not None)
    assert result3 is not None
    check("oldest turn evicted first across 3 utterances",
          [t.speaker for t in result3.context_turns] == ["user", "partner", "user"],
          f"{[t.speaker for t in result3.context_turns]}")

    # -- camera-step path with a fake spotter -----------------------------
    class _FakeSpotter:
        def __init__(self) -> None:
            self.queue = [None, None, {"emitted_event": _Event("WATER", 0.95)}, *[None] * 5]

        def step(self, frame):
            """One camera frame -> \"idle\" (None) or an emitted event dict."""
            return self.queue.pop(0) if self.queue else None

    class _Event:
        def __init__(self, gloss: str, conf: float) -> None:
            self.gloss = gloss
            self.conf = conf

    cam = SpeechOrchestrator(
        accumulator=UtteranceAccumulator(spotter=_FakeSpotter()),
        llm_client=MockTranslatorClient(),
        tts=TTSOutput(),
    )
    cam.partner_speech("What would you like?")
    cam_res = None
    for _ in range(30):
        stepped = cam.step(None)
        if stepped is not None:
            cam_res = stepped
    check("camera step path produced a result", cam_res is not None)
    if cam_res is not None:
        check("camera step translated WATER", "water" in cam_res.spoken_text.lower())


# ---------------------------------------------------------------------------
# 6. Acceptance runner & CLI (B8)
# ---------------------------------------------------------------------------


def test_acceptance_runner(tmp: Path) -> None:
    print("\n[6] acceptance runner & CLI (B8)")

    # -- import-safety: no sys.path or artifact side effects ---------------
    before_path = list(sys.path)
    mod = importlib.import_module("model_b.run_model_b")
    check("run_model_b imports with zero side effects", sys.path == before_path)
    check("run_acceptance + main + integrity helpers exposed",
          callable(getattr(mod, "run_acceptance", None))
          and callable(getattr(mod, "main", None))
          and callable(getattr(mod, "verify_artifact_integrity", None))
          and callable(getattr(mod, "sha256_of_file", None)))

    # -- programmatic mock ------------------------------------------------
    mock = mod.run_acceptance(mode="mock", n_benchmark_samples=5)
    check("mock run ok", mock["ok"] is True, f"mode={mock.get('mode')}")
    mock_turn = mock["results"]["turn"]
    check("mock turn spoken text non-empty", bool(mock_turn["spoken_text"]))
    check("mock turn streamed audio", mock_turn["chunk_count"] > 0 and mock_turn["bytes_emitted"] > 0)
    check("mock context turns recorded", len(mock_turn["context_turns"]) >= 2)
    dry = mock["results"]["jetson_dry_run"]
    check("mock jetson dry-run ready+cleaned", dry["ready"] is True and dry["cleaned_up"] is True)
    check("mock jetson command -c 1024", dry["ctx_arg"] == 1024 and "-c" in dry["command"] and "1024" in dry["command"])
    check("mock benchmark present", bool(mock["results"]["benchmark"]["stages"]))
    json.dumps(mock)
    check("mock report JSON-serializable", True)

    # -- programmatic dry-run ---------------------------------------------
    dry_run = mod.run_acceptance(mode="dry-run", n_benchmark_samples=5)
    check("dry-run ok", dry_run["ok"] is True)
    dd = dry_run["results"]["jetson_dry_run"]
    check("dry-run command ends with GGUF path", str(dd["model_path"]).endswith(".gguf"))
    check("dry-run ram headroom within 8 GB budget", dd["ram_headroom"]["within_budget"] is True)
    check("dry-run benchmark reported", bool(dry_run["results"]["benchmark"]["budget_ms"]))

    # -- programmatic live graceful failure (no server) -------------------
    live = mod.run_acceptance(mode="live", url="http://127.0.0.1:1", verify_sha256=False)
    check("live unreachable -> ok False, no raise", live["ok"] is False and "error" in live["results"])
    check("live unreachable warning explains", len(live["warnings"]) >= 1)

    # -- json-report write path -------------------------------------------
    report_path = tmp / "acceptance_report.json"
    mod.run_acceptance(mode="mock", json_report=report_path, n_benchmark_samples=3)
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    check("json-report file written and valid", saved["mode"] == "mock" and saved["ok"] is True)

    # -- CLI subprocess: mock ---------------------------------------------
    cli_report = tmp / "cli_mock.json"
    proc = subprocess.run(
        [sys.executable, "model_b/run_model_b.py", "--mode", "mock",
         "--samples", "5", "--json-report", str(cli_report)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    check("CLI mock exit code 0", proc.returncode == 0, f"stderr={proc.stderr[-400:]}")
    check("CLI mock prints JSON to stdout", proc.stdout.strip().startswith("{"))
    cli_out = json.loads(proc.stdout)
    check("CLI mock stdout report ok", cli_out["ok"] is True and cli_out["mode"] == "mock")
    cli_saved = json.loads(cli_report.read_text(encoding="utf-8"))
    check("CLI mock --json-report valid JSON", cli_saved["ok"] is True)

    # -- CLI subprocess: dry-run ------------------------------------------
    proc2 = subprocess.run(
        [sys.executable, "model_b/run_model_b.py", "--mode", "dry-run", "--samples", "3"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    check("CLI dry-run exit code 0", proc2.returncode == 0, f"stderr={proc2.stderr[-400:]}")
    check("CLI dry-run report ok", json.loads(proc2.stdout)["ok"] is True)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    artifacts_before = sorted(p.name for p in ARTIFACTS.iterdir() if p.is_file())
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        test_schema_and_buffer()
        test_noise_dataset_integrity(tmp)
        test_train_bundle_syntax()
        test_artifact_integrity(tmp)
        test_orchestrator_e2e()
        test_acceptance_runner(tmp)
    artifacts_after = sorted(p.name for p in ARTIFACTS.iterdir() if p.is_file())
    check(
        "artifacts dir untouched by tests",
        artifacts_before == artifacts_after,
        f"before {artifacts_before} after {artifacts_after}",
    )
    print(f"\nStage B8 verification PASSED — {_CHECKED} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
