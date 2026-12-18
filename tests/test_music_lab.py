"""Tests for Music Lab (ACE-Step 1.5 client, optional languages, track gallery) & Silero voices."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from aifriend.config import Settings
from aifriend.music import AceStepClient, MusicTrackGallery
from aifriend.speech import create_speech_app
from aifriend.speech.tts_engines import SileroV5TTSEngine


def test_silero_v5_exposes_expanded_voice_catalog() -> None:
    eng = SileroV5TTSEngine(device="cpu")
    info = eng.info()
    assert len(info.builtin_voices) >= 14
    ids = {v.id for v in info.builtin_voices}
    assert {"aidar", "aidar_deep", "aidar_bass", "eugene_story", "xenia_energetic"} <= ids


def test_acestep_payload_supports_optional_languages(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    client = AceStepClient(settings)

    auto_en = client.build_release_payload(
        prompt="synthwave", lyrics="hello world", language="auto"
    )
    assert auto_en["vocal_language"] == "en"
    assert auto_en["use_cot_caption"] is False
    assert auto_en["use_cot_language"] is False

    auto_ru = client.build_release_payload(
        prompt="synthwave", lyrics="Огни витрин в стекле машин", language="auto", thinking=True
    )
    assert auto_ru["vocal_language"] == "ru"
    assert auto_ru["use_cot_caption"] is True
    assert auto_ru["use_cot_language"] is True

    ru_p = client.build_release_payload(prompt="rock", lyrics="привет", language="ru")
    assert ru_p["vocal_language"] == "ru"
    assert ru_p["use_cot_language"] is False

    en_p = client.build_release_payload(prompt="pop", lyrics="hello", language="en")
    assert en_p["vocal_language"] == "en"

    inst_p = client.build_release_payload(prompt="lofi", lyrics="ignored", language="instrumental")
    assert inst_p["lyrics"] == "[Instrumental]"
    assert inst_p["vocal_language"] == "unknown"


def test_music_gallery_and_api_endpoints(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")

    gallery = MusicTrackGallery(tmp_path / "data" / "music")
    saved = gallery.save_track(
        audio_bytes=b"ID3fake-mp3",
        ext="mp3",
        title="Неон",
        prompt="synthwave",
        lyrics="[verse]\nПривет",
        language="ru",
        duration_sec=30.0,
        bpm=120,
    )
    assert gallery.get_track(saved.id) is not None
    assert gallery.get_audio_path(saved.id) is not None

    app = create_speech_app(settings)
    client = TestClient(app)

    status = client.get("/api/music/status")
    assert status.status_code == 200
    body = status.json()
    lang_ids = [item["id"] for item in body["languages"]]
    assert "auto" in lang_ids and "ru" in lang_ids and "en" in lang_ids

    tracks = client.get("/api/music/tracks").json()["tracks"]
    assert any(t["id"] == saved.id for t in tracks)

    audio_resp = client.get(f"/api/music/tracks/{saved.id}/audio")
    assert audio_resp.status_code == 200
    assert audio_resp.content == b"ID3fake-mp3"

    assert client.delete(f"/api/music/tracks/{saved.id}").status_code == 200


def test_activity_tracker_persistent_state_and_presets(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")

    app = create_speech_app(settings)
    client = TestClient(app)

    # Persistent UI state round-trip
    put_resp = client.put(
        "/api/studio/state",
        json={"activeTab": "music", "musicLang": "ru", "ttsEngine": "silero_v5"},
    )
    assert put_resp.status_code == 200
    got = client.get("/api/studio/state").json()["state"]
    assert got["activeTab"] == "music"
    assert got["musicLang"] == "ru"

    # Named presets CRUD
    created = client.post(
        "/api/studio/presets",
        json={
            "name": "Русский рок",
            "kind": "music",
            "config": {"musicLang": "ru", "musicPrompt": "Russian post-punk"},
        },
    )
    assert created.status_code == 200
    preset_id = created.json()["preset"]["id"]
    listed = client.get("/api/studio/presets?kind=music").json()["presets"]
    assert any(p["id"] == preset_id for p in listed)
    assert client.delete(f"/api/studio/presets/{preset_id}").status_code == 200

    # Global activity endpoint
    act = client.get("/api/activity")
    assert act.status_code == 200
    assert "active" in act.json() and "recent" in act.json()

    # Curated Music Style Library endpoint + filtering
    styles_all = client.get("/api/music/styles")
    assert styles_all.status_code == 200
    body = styles_all.json()
    assert len(body["categories"]) >= 6
    assert len(body["styles"]) >= 30
    assert all(30 <= s["bpm"] <= 300 and s["inference_steps"] >= 8 for s in body["styles"])

    synth_only = client.get("/api/music/styles?category=synth").json()["styles"]
    assert synth_only and all(s["category"] == "synth" for s in synth_only)

    sax_search = client.get("/api/music/styles?q=саксофон").json()["styles"]
    assert any(s["id"] == "jazzhop_sax" for s in sax_search)
