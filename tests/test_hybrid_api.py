"""Integration tests for FastAPI /api/predict/hybrid endpoint."""

import pytest
from pathlib import Path
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

SAMPLE_AUDIO_PATH = Path("data/raw/audio/synthetic_tcy_sample.wav")
EMPTY_AUDIO_PATH = Path("data/raw/audio/empty_invalid_sample.wav")


def test_hybrid_api_text_only_json():
    """1. Verifies that a text-only hybrid request via JSON succeeds with uncorrupted text predictions."""
    res = client.post(
        "/api/predict/hybrid",
        json={"text": "ದಾನೆ ಮಾರ್ರೆ ಮಸ್ತ್ ಎಡ್ಡೆ ಉಂಡು!", "language": "tulu"}
    )
    assert res.status_code == 200
    d = res.json()

    assert d["modality_present"] == {"text": True, "audio": False}
    assert d["text_prediction"] is not None
    assert d["text_prediction"]["sentiment"] == "positive"
    assert d["text_prediction"]["emotion"] == "joy"
    assert d["audio_analysis"] is None

    # Crucial research constraint: no fabricated fused sentiment
    assert d["predicted_sentiment"] is None
    assert d["sentiment_probabilities"] is None
    assert d["fusion_status"] == "unavailable_untrained_model"
    assert d["model_status"] == "untrained"


def test_hybrid_api_audio_only():
    """2. Verifies that an audio-only hybrid request succeeds without fabricating text or sentiment."""
    assert SAMPLE_AUDIO_PATH.exists()
    with open(SAMPLE_AUDIO_PATH, "rb") as f:
        res = client.post(
            "/api/predict/hybrid",
            files={"file": ("synthetic_tcy_sample.wav", f, "audio/wav")},
            data={"language": "tulu"}
        )
    assert res.status_code == 200
    d = res.json()

    assert d["modality_present"] == {"text": False, "audio": True}
    assert d["text_prediction"] is None
    assert d["audio_analysis"] is not None
    assert d["audio_analysis"]["duration_seconds"] > 0
    assert d["audio_analysis"]["num_features_extracted"] > 0
    assert isinstance(d["audio_analysis"]["acoustic_features_sample"], dict)

    # Must withhold sentiment prediction without trained audio model
    assert d["predicted_sentiment"] is None
    assert d["sentiment_probabilities"] is None
    assert d["fusion_status"] == "unavailable_untrained_model"


def test_hybrid_api_combined_text_and_audio():
    """3. Verifies combined text and audio request executes trained fusion checkpoint."""
    assert SAMPLE_AUDIO_PATH.exists()
    with open(SAMPLE_AUDIO_PATH, "rb") as f:
        res = client.post(
            "/api/predict/hybrid",
            files={"file": ("synthetic_tcy_sample.wav", f, "audio/wav")},
            data={"text": "ದಾನೆ ಮಾರ್ರೆ ಮಸ್ತ್ ಎಡ್ಡೆ ಉಂಡು!", "language": "tulu", "fusion_strategy": "gated"}
        )
    assert res.status_code == 200
    d = res.json()

    assert d["modality_present"] == {"text": True, "audio": True}
    assert d["text_prediction"] is not None
    assert d["audio_analysis"] is not None
    assert d["audio_features_available"] is True
    assert d["text_features_available"] is True
    assert d["fusion_strategy"] == "gated"

    assert d["fusion_status"] == "trained"
    assert d["model_status"] == "trained"
    assert d["predicted_sentiment"] in ("positive", "negative", "neutral")
    assert set(d["sentiment_probabilities"].keys()) == {"positive", "negative", "neutral"}
    assert pytest.approx(sum(d["sentiment_probabilities"].values()), abs=1e-3) == 1.0


def test_hybrid_api_invalid_audio_upload():
    """4. Verifies rejection of unsupported file extensions."""
    res = client.post(
        "/api/predict/hybrid",
        files={"file": ("malicious_script.exe", b"binary content", "application/octet-stream")},
        data={"text": "sample text"}
    )
    assert res.status_code == 400
    assert "Unsupported audio file format" in res.json()["detail"]


def test_hybrid_api_empty_request():
    """5. Verifies that request with neither text nor audio returns HTTP 400."""
    res = client.post("/api/predict/hybrid", json={})
    assert res.status_code == 400
    assert "Empty request" in res.json()["detail"]


def test_hybrid_api_corrupt_empty_audio():
    """6. Verifies that 0-byte or corrupted audio files return HTTP 400."""
    assert EMPTY_AUDIO_PATH.exists()
    with open(EMPTY_AUDIO_PATH, "rb") as f:
        res = client.post(
            "/api/predict/hybrid",
            files={"file": ("empty_invalid_sample.wav", f, "audio/wav")},
            data={"text": "sample text"}
        )
    assert res.status_code == 400
    assert "empty" in res.json()["detail"].lower() or "invalid" in res.json()["detail"].lower()


def test_hybrid_api_missing_pretrained_model_handling():
    """7. Verifies that missing transformer model files do not crash the application."""
    res = client.post(
        "/api/predict/hybrid",
        json={"text": "ఈ సినిమా एकदम निक बा भाई!"}
    )
    assert res.status_code == 200
    d = res.json()
    # text_prediction still functions via the trained TF-IDF ensemble
    assert d["text_prediction"] is not None
    assert "sentiment" in d["text_prediction"]
    # text_features_available reflects reality without crashing
    assert isinstance(d["text_features_available"], bool)


def test_hybrid_api_untrained_fusion_checkpoint_status():
    """8. Verifies explicit reporting of untrained fusion model status."""
    res = client.post(
        "/api/predict/hybrid",
        json={"text": "हें पुस्तक खूब बरें आसा!"}
    )
    assert res.status_code == 200
    d = res.json()
    assert d["fusion_status"] == "unavailable_untrained_model"
    assert d["model_status"] == "untrained"


def test_hybrid_api_no_fake_fused_sentiment_returned():
    """9. Strict verification that predicted_sentiment is strictly null when untrained."""
    res = client.post(
        "/api/predict/hybrid",
        json={"text": "नोंथाङा मोजां लागोन!"}
    )
    d = res.json()
    assert d["predicted_sentiment"] is None
    assert d["sentiment_probabilities"] is None


def test_existing_endpoints_remain_functional():
    """10. Regression check: all previously existing API endpoints remain 100% operational."""
    # Health
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    # Languages
    r_lang = client.get("/api/languages")
    assert r_lang.status_code == 200
    assert r_lang.json()["total"] == 7

    # Text predict
    r_text = client.post("/api/predict/text", json={"text": "ದಾನೆ ಮಾರ್ರೆ ಮಸ್ತ್ ಎಡ್ಡೆ ಉಂಡು!"})
    assert r_text.status_code == 200
    assert r_text.json()["sentiment"] == "positive"
    assert r_text.json()["emotion"] == "joy"

    # Audio predict
    with open(SAMPLE_AUDIO_PATH, "rb") as f:
        r_aud = client.post("/api/predict/audio", files={"file": ("sample.wav", f, "audio/wav")})
    assert r_aud.status_code == 200
    assert "emotion" in r_aud.json()

    # Metrics
    r_met = client.get("/api/model/metrics")
    assert r_met.status_code == 200
    assert "overall_accuracy" in r_met.json()



def test_sample_audio_catalog_endpoint():
    """11. Verify sample audio catalog endpoint returns 7 languages, 10 samples, and correct availability."""
    res = client.get("/api/audio/samples")
    assert res.status_code == 200
    data = res.json()
    assert data["total_target_languages"] == 7
    assert data["languages_with_samples"] == 5
    assert data["languages_unavailable"] == 2
    assert data["total_audio_samples"] == 10
    
    # Check unavailable status for Bodo and Dogri
    unavail = [s for s in data["samples"] if s["status"] == "unavailable"]
    unavail_langs = {s["language"] for s in unavail}
    assert "bodo" in unavail_langs
    assert "dogri" in unavail_langs
    for u in unavail:
        assert "Sample unavailable" in u["note"]


def test_sample_audio_files_exist_and_predictable():
    """12. Verify all available genuine audio samples are 16kHz mono WAV and predict successfully."""
    import soundfile as sf
    from pathlib import Path
    
    res = client.get("/api/audio/samples")
    assert res.status_code == 200
    samples = [s for s in res.json()["samples"] if s["status"] == "available"]
    assert len(samples) == 10
    
    base_dir = Path(__file__).parent.parent
    sample_dir = base_dir / "data" / "sample_audio"
    
    for s in samples:
        fpath = sample_dir / s["filename"]
        assert fpath.exists(), f"File {s['filename']} missing from disk"
        info = sf.info(str(fpath))
        assert info.samplerate == 16000, f"Expected 16kHz, got {info.samplerate} for {s['filename']}"
        assert info.channels == 1, f"Expected mono, got {info.channels} for {s['filename']}"
        
        # Test static file serving
        r_static = client.get(s["file_url"])
        assert r_static.status_code == 200, f"Static route failed for {s['file_url']}"
        
        # Test prediction with audio
        with open(fpath, "rb") as f:
            r_pred = client.post("/api/predict/audio", files={"file": (s["filename"], f, "audio/wav")})
        assert r_pred.status_code == 200, f"Prediction failed for {s['filename']}: {r_pred.text}"
        pred_data = r_pred.json()
        assert "emotion" in pred_data
        assert "acoustic_features" in pred_data
