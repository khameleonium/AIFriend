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
        prompt="synthwave", lyrics="hello world", language="auto", thinking=False
    )
    assert auto_en["vocal_language"] == "en"
    assert auto_en["use_cot_caption"] is False
    assert auto_en["use_cot_language"] is False

    # Even with thinking=True, user prompt is NOT overwritten unless use_cot_caption=True
    auto_ru = client.build_release_payload(
        prompt="synthwave", lyrics="Огни витрин в стекле машин", language="auto", thinking=True
    )
    assert auto_ru["vocal_language"] == "ru"
    assert auto_ru["thinking"] is True
    assert auto_ru["use_cot_caption"] is False
    assert auto_ru["use_cot_language"] is False

    # Extend / Repaint payload disables LM thinking and includes boundary controls
    ext_p = client.build_release_payload(
        prompt="synthwave",
        lyrics="продолжение",
        task_type="repaint",
        repainting_start=140.0,
        repainting_end=240.0,
        repaint_mode="balanced",
        repaint_strength=0.6,
        repaint_wav_crossfade_sec=0.3,
        thinking=True,
    )
    assert ext_p["task_type"] == "repaint"
    assert ext_p["thinking"] is False
    assert ext_p["repainting_start"] == 140.0
    assert ext_p["repainting_end"] == 240.0
    assert ext_p["repaint_wav_crossfade_sec"] == 0.3

    # Cover / Remix payload
    cov_p = client.build_release_payload(
        prompt="acoustic guitar ballad",
        task_type="cover-nofsq",
        audio_cover_strength=0.85,
        cover_noise_strength=0.15,
        batch_size=2,
    )
    assert cov_p["task_type"] == "cover-nofsq"
    assert cov_p["audio_cover_strength"] == 0.85
    assert cov_p["batch_size"] == 2

    ru_p = client.build_release_payload(prompt="rock", lyrics="привет", language="ru")
    assert ru_p["vocal_language"] == "ru"
    assert ru_p["use_cot_language"] is False

    en_p = client.build_release_payload(
        prompt="pop",
        lyrics="hello",
        language="en",
        seed=777123,
        key_scale="A minor",
        time_signature="4",
        shift=3.5,
        infer_method="ode",
    )
    assert en_p["vocal_language"] == "en"
    assert en_p["use_random_seed"] is False
    assert en_p["seed"] == 777123
    assert en_p["key_scale"] == "A minor"
    assert en_p["time_signature"] == "4"
    assert en_p["shift"] == 3.5
    assert en_p["infer_method"] == "ode"

    # Omitting seed auto-generates a positive deterministic seed
    auto_seed = client.build_release_payload(prompt="rock", lyrics="hi", language="en")
    assert auto_seed["use_random_seed"] is False
    assert isinstance(auto_seed["seed"], int) and auto_seed["seed"] > 0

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
        seed=424242,
        key_scale="A minor",
        time_signature="4",
        inference_steps=10,
        shift=3.0,
        infer_method="ode",
        vocal_language="ru",
    )
    assert gallery.get_track(saved.id) is not None
    assert gallery.get_audio_path(saved.id) is not None
    recipe = saved.recipe_dict()
    assert recipe["seed"] == 424242 and recipe["key_scale"] == "A minor"

    app = create_speech_app(settings)
    client = TestClient(app)

    status = client.get("/api/music/status")
    assert status.status_code == 200
    body = status.json()
    assert "starting" in body
    lang_ids = [item["id"] for item in body["languages"]]
    assert "auto" in lang_ids and "ru" in lang_ids and "en" in lang_ids

    tracks = client.get("/api/music/tracks").json()["tracks"]
    found = next((t for t in tracks if t["id"] == saved.id), None)
    assert found is not None
    assert found["seed"] == 424242
    assert found["recipe"]["seed"] == 424242
    assert found["recipe"]["inference_steps"] == 10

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

    # Curated Music Style Library endpoint + filtering + full 3-4 min lyrics
    styles_all = client.get("/api/music/styles")
    assert styles_all.status_code == 200
    body = styles_all.json()
    assert len(body["categories"]) >= 8
    assert len(body["styles"]) == 55
    style_ids = {s["id"] for s in body["styles"]}
    assert {
        "leningrad_post_punk_80s",
        "leningrad_acoustic_rock_80s",
        "leningrad_heroic_ballad_80s",
        "russian_chanson_urban_romance",
        "russian_blatnyak_raspy",
        "russian_yard_chanson_ballad",
    } <= style_ids
    for s in body["styles"]:
        p_low = s["prompt"].lower()
        for forbidden in ("бутырк", "круг", "цой", "кино", "butyrka", "krug", "tsoi", "kino"):
            assert forbidden not in p_low, f"Forbidden name {forbidden!r} in prompt of {s['id']}"
    assert {
        "black_metal_growl",
        "symphonic_black_metal",
        "melodic_death_groove",
        "gothic_metal_dark",
        "love_metal_him",
        "dark_bass_gothic_doom",
        "dual_male_growl_baritone",
        "dual_male_clean_rock",
        "dual_female_soprano_alto",
        "beauty_and_beast_gothic",
        "dual_mf_dark_synthpop",
        "gregorian_chant_metal",
        "gregorian_ambient_enigma",
        "childrens_choir_dark_rock",
        "folk_metal_throat_singing",
        "cyber_opera_industrial",
        "balkan_brass_folk_punk",
    } <= style_ids
    assert all(
        30 <= s["bpm"] <= 300
        and s["inference_steps"] >= 8
        and 6.0 <= s["guidance_scale"] <= 12.0
        and 180 <= s["duration_sec"] <= 240
        and len(s["prompt"]) >= 160
        and s["sample_title"]
        and "[verse" in s["sample_lyrics"]
        and len(s["sample_lyrics"].splitlines()) >= 20
        for s in body["styles"]
    )
    # Variety: both chorus-based songs and chorus-free continuous poetry/ballads
    with_chorus = [s for s in body["styles"] if "[chorus" in s["sample_lyrics"]]
    no_chorus = [s for s in body["styles"] if "[chorus" not in s["sample_lyrics"]]
    assert len(with_chorus) >= 34 and len(no_chorus) >= 7

    synth_only = client.get("/api/music/styles?category=synth").json()["styles"]
    assert synth_only and all(s["category"] == "synth" for s in synth_only)

    duets_only = client.get("/api/music/styles?category=duets").json()["styles"]
    assert len(duets_only) == 11

    sax_search = client.get("/api/music/styles?q=саксофон").json()["styles"]
    assert any(s["id"] == "jazzhop_sax" for s in sax_search)

    him_search = client.get("/api/music/styles?q=him").json()["styles"]
    assert any(s["id"] == "love_metal_him" for s in him_search)

    growl_search = client.get("/api/music/styles?q=гроул").json()["styles"]
    assert len(growl_search) >= 5

    # Style Prompt Constructor API & deterministic builder check
    b_resp = client.get("/api/music/builder-options")
    assert b_resp.status_code == 200
    b_cat = b_resp.json()
    assert len(b_cat["genres"]) >= 25
    assert len(b_cat["vocals"]) >= 20
    assert len(b_cat["instruments"]) >= 25

    from aifriend.music import build_custom_style_prompt

    built_bm = build_custom_style_prompt(
        genres=["black_metal", "gothic_metal"],
        vocals=["male_guttural_growl"],
        vocal_strictness="strict_extreme",
        instruments=["tremolo_guitars", "blast_beats", "pipe_organ"],
        moods=["cold_grim"],
    )
    assert "genre fusion" in built_bm["prompt"]
    assert "guttural" in built_bm["prompt"]
    assert built_bm["guidance_scale"] >= 9.8
    assert built_bm["thinking"] is False

    built_inst = build_custom_style_prompt(
        genres=["cinematic_ost"],
        vocals=["instrumental_only"],
        instruments=["symphonic_strings", "taiko_war_drums"],
    )
    assert built_inst["recommended_language"] == "instrumental"
    assert "zero vocals" in built_inst["prompt"]


def test_lyrics_language_resolution_and_model_catalog(tmp_path: Path, monkeypatch) -> None:
    from aifriend.music.client import resolve_lyrics_language

    assert resolve_lyrics_language("Ночная поездка под дождём", "auto") == "ru"
    assert resolve_lyrics_language("Midnight neon rain drive", "auto") == "en"
    assert resolve_lyrics_language("Ночная поездка", "en") == "en"
    assert resolve_lyrics_language("Midnight drive", "ru") == "ru"
    assert resolve_lyrics_language("Tokyo neon nights", "ja") == "ja"

    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")

    app = create_speech_app(settings)
    client = TestClient(app)

    cat = client.get("/api/models/catalog")
    assert cat.status_code == 200
    body = cat.json()
    assert body["music_active_model"] == "acestep-v15-turbo"
    assert len(body["music_catalog"]) >= 4

    sel = client.post(
        "/api/models/music/select",
        json={"model": "acestep-v15-sft", "restart_server": False},
    )
    assert sel.status_code == 200
    assert sel.json()["active_model"] == "acestep-v15-sft"
    assert client.get("/api/music/status").json()["active_model"] == "acestep-v15-sft"

    # UI must include '?' interactive parameter tooltips and lyrics language selector
    html = client.get("/").text
    assert 'id="lyricsLang"' in html
    assert 'id="helpPopover"' in html
    assert "installParamHelpIcons()" in html


def test_normalize_audio_transcodes_aac_to_48k_stereo_wav() -> None:
    import io
    import shutil
    import subprocess
    import tempfile

    import numpy as np
    import soundfile as sf

    from aifriend.music.client import normalize_audio_for_acestep

    # Create a real 1-second 440Hz sine WAV first
    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    wave = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    wav_buf = io.BytesIO()
    sf.write(wav_buf, wave, sr, format="WAV", subtype="PCM_16")

    # Native WAV passes through quickly
    same_bytes, same_name = normalize_audio_for_acestep(wav_buf.getvalue(), "demo.wav")
    assert same_name == "demo.wav"
    assert same_bytes == wav_buf.getvalue()

    # Encode a genuine .aac ADTS file (if ffmpeg is available) and verify auto-conversion to WAV
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        with tempfile.TemporaryDirectory() as tmp:
            in_wav = Path(tmp) / "in.wav"
            out_aac = Path(tmp) / "track.aac"
            in_wav.write_bytes(wav_buf.getvalue())
            subprocess.run(
                [ffmpeg, "-y", "-i", str(in_wav), "-c:a", "aac", str(out_aac)],
                capture_output=True,
                check=True,
            )
            aac_bytes = out_aac.read_bytes()
        norm_bytes, norm_name = normalize_audio_for_acestep(aac_bytes, "track.aac")
        assert norm_name == "track.wav"
        info = sf.info(io.BytesIO(norm_bytes))
        assert info.samplerate == 48000
        assert info.channels == 2
        assert info.duration >= 0.8


def test_storage_folders_list_and_clean_temp_api(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")

    app = create_speech_app(settings)
    client = TestClient(app)

    res = client.get("/api/storage/folders")
    assert res.status_code == 200
    ids = {f["id"] for f in res.json()["folders"]}
    assert {"music", "voices", "acestep_outputs", "temp_audio", "models", "data"} <= ids

    # Unknown folder_id is rejected safely (no arbitrary path traversal)
    bad = client.post("/api/storage/open", json={"folder_id": "../../Windows"})
    assert bad.status_code == 404

    # Clean-temp runs safely
    cleaned = client.post("/api/storage/clean-temp")
    assert cleaned.status_code == 200
    assert cleaned.json()["ok"] is True


def test_music_stream_sequential_generation(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    import time

    from aifriend.speech import server as speech_server

    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")

    app = create_speech_app(settings)
    mc = app.state.music_client
    gallery = app.state.music_gallery

    orig_sleep = asyncio.sleep

    async def _fast_sleep(_delay: float) -> None:
        await orig_sleep(0.01)

    monkeypatch.setattr(speech_server.asyncio, "sleep", _fast_sleep)

    async def _fake_running() -> bool:
        return True

    mc.is_running = _fake_running  # type: ignore[method-assign]

    for fixed_seed, expected_seeds in [(100, [100, 101, 102]), (None, [None, None, None])]:
        calls: list[tuple[str, int | None]] = []
        created_by_tid: dict[str, dict[str, object]] = {}

        async def _fake_submit(
            *,
            title: str = "",
            seed: int | None = None,
            _calls: list[tuple[str, int | None]] = calls,
            _created: dict[str, dict[str, object]] = created_by_tid,
            **kwargs,
        ) -> dict[str, object]:
            idx = len(_calls) + 1
            _calls.append((title, seed))
            tid = f"ace_tid_{idx}"
            actual_seed = seed if seed is not None else 5000 + idx
            saved = gallery.save_track(
                audio_bytes=b"ID3stream-test",
                ext="mp3",
                title=title,
                prompt=str(kwargs.get("prompt") or "test"),
                lyrics=str(kwargs.get("lyrics") or ""),
                language="ru",
                duration_sec=30.0,
                seed=actual_seed,
            )
            _created[tid] = saved.to_dict()
            return {"task_id": tid, "status": "queued", "seed": actual_seed}

        async def _fake_poll(
            ace_tid: str,
            _gallery,
            _created: dict[str, dict[str, object]] = created_by_tid,
        ) -> dict[str, object]:
            tr = _created[ace_tid]
            return {"task_id": ace_tid, "status": "succeeded", "track": tr, "tracks": [tr]}

        mc.submit_task = _fake_submit  # type: ignore[method-assign]
        mc.poll_task = _fake_poll  # type: ignore[method-assign]

        with TestClient(app) as client:
            resp = client.post(
                "/api/music/generate",
                json={
                    "title": "Ночь",
                    "prompt": "synthwave rock",
                    "lyrics": "[verse]\nТест",
                    "language": "ru",
                    "duration_sec": 30,
                    "seed": fixed_seed,
                    "stream_count": 3,
                    "auto_unload_vram": False,
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["stream_count"] == 3
            stream_id = data["task_id"]

            item = None
            for _ in range(100):
                act_data = client.get("/api/activity").json()
                all_items = (act_data.get("active") or []) + (act_data.get("recent") or [])
                item = next((x for x in all_items if x["id"] == stream_id), None)
                if item and item["status"] in {"succeeded", "failed", "cancelled"}:
                    break
                time.sleep(0.02)

            assert item is not None
            assert item["status"] == "succeeded", item
            assert "3 из 3" in item["detail"]
            assert [c[0] for c in calls] == ["Ночь #1", "Ночь #2", "Ночь #3"]
            assert [c[1] for c in calls] == expected_seeds


def test_favorites_friendly_filenames_export_and_copy_file(tmp_path: Path, monkeypatch) -> None:
    import json
    import os
    import re

    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")

    app = create_speech_app(settings)
    gallery = app.state.music_gallery
    plat = app.state.pc_executor.platform

    copied_paths: list[Path] = []

    def _fake_clip(p: Path) -> str:
        copied_paths.append(p)
        return f"copied {p.name}"

    monkeypatch.setattr(type(plat), "copy_file_to_clipboard", lambda _self, p: _fake_clip(p))

    t1 = gallery.save_track(
        audio_bytes=b"ID3one",
        ext="mp3",
        title="Осенний: ветер/ночь?",
        prompt="rock",
        lyrics="a",
        language="ru",
        duration_sec=30.0,
    )
    assert re.match(r"^Осенний ветер ночь_\d{8}-\d{6}\.mp3$", t1.audio_filename)
    assert t1.friendly_filename() == t1.audio_filename

    t2 = gallery.save_track(
        audio_bytes=b"ID3two",
        ext="mp3",
        title="Второй трек",
        prompt="pop",
        lyrics="b",
        language="ru",
        duration_sec=30.0,
    )
    meta1 = gallery.music_dir / f"{t1.id}.json"
    meta2 = gallery.music_dir / f"{t2.id}.json"
    os.utime(meta1, (1_700_000_000, 1_700_000_000))
    os.utime(meta2, (1_700_000_100, 1_700_000_100))

    legacy_id = "song_1700000050_abc123"
    (gallery.music_dir / f"{legacy_id}.mp3").write_bytes(b"ID3legacy")
    (gallery.music_dir / f"{legacy_id}.json").write_text(
        json.dumps(
            {
                "id": legacy_id,
                "title": "Старый хит",
                "prompt": "synth",
                "lyrics": "",
                "language": "ru",
                "duration_sec": 30.0,
                "bpm": 120,
                "audio_filename": f"{legacy_id}.mp3",
                "created_at": 1_700_000_050.0,
            }
        ),
        encoding="utf-8",
    )
    os.utime(gallery.music_dir / f"{legacy_id}.json", (1_700_000_050, 1_700_000_050))

    with TestClient(app) as client:
        fav_r = client.post(f"/api/music/tracks/{t1.id}/favorite", json={})
        assert fav_r.status_code == 200 and fav_r.json()["favorite"] is True
        listed = client.get("/api/music/tracks").json()["tracks"]
        assert [x["id"] for x in listed[:3]] == [t2.id, legacy_id, t1.id]
        t1_item = next(x for x in listed if x["id"] == t1.id)
        assert t1_item["favorite"] is True
        assert t1_item["download_filename"] == t1.audio_filename

        leg_item = next(x for x in listed if x["id"] == legacy_id)
        assert re.match(r"^Старый хит_\d{8}-\d{6}\.mp3$", leg_item["download_filename"])

        cp1 = client.post(f"/api/music/tracks/{t1.id}/copy-file")
        assert cp1.status_code == 200 and cp1.json()["filename"] == t1.audio_filename
        cp_leg = client.post(f"/api/music/tracks/{legacy_id}/copy-file")
        assert cp_leg.status_code == 200
        assert cp_leg.json()["filename"] == leg_item["download_filename"]
        assert len(copied_paths) == 2
        assert copied_paths[1].parent.name == "clipboard_share"

        export_dir = tmp_path / "my_exports"
        put_cfg = client.put("/api/music/export/config", json={"export_dir": str(export_dir)})
        assert put_cfg.status_code == 200
        assert client.get("/api/music/export/config").json()["export_dir"] == str(
            export_dir.resolve()
        )

        exp_one = client.post(f"/api/music/tracks/{t2.id}/export", json={})
        assert exp_one.status_code == 200
        assert (export_dir / t2.audio_filename).is_file()

        exp_favs = client.post("/api/music/export/favorites", json={})
        assert exp_favs.status_code == 200
        assert exp_favs.json()["count"] == 1
        assert exp_favs.json()["files"] == [t1.audio_filename]
        assert (export_dir / t1.audio_filename).is_file()

        aud_leg = client.get(f"/api/music/tracks/{legacy_id}/audio")
        assert aud_leg.status_code == 200
        cd = aud_leg.headers.get("content-disposition", "")
        assert leg_item["download_filename"] in cd or "filename*=" in cd


def test_bulk_track_actions_status_features_and_stream_retry(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    import time

    from aifriend.speech import server as speech_server

    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")

    app = create_speech_app(settings)
    gallery = app.state.music_gallery
    mc = app.state.music_client

    orig_sleep = asyncio.sleep

    async def _fast_sleep(_delay: float) -> None:
        await orig_sleep(0.01)

    monkeypatch.setattr(speech_server.asyncio, "sleep", _fast_sleep)

    with TestClient(app) as client:
        st = client.get("/api/music/status").json()
        assert "stream_generation" in st["features"]
        assert "bulk_actions" in st["features"]
        assert isinstance(st["backend_outdated"], bool)
        assert st["backend_outdated"] is False

        t1 = gallery.save_track(
            audio_bytes=b"ID3a", ext="mp3", title="A", prompt="p", lyrics="",
            language="ru", duration_sec=30.0,
        )
        t2 = gallery.save_track(
            audio_bytes=b"ID3b", ext="mp3", title="B", prompt="p", lyrics="",
            language="ru", duration_sec=30.0,
        )
        t3 = gallery.save_track(
            audio_bytes=b"ID3c", ext="mp3", title="C", prompt="p", lyrics="",
            language="ru", duration_sec=30.0,
        )

        bf = client.post(
            "/api/music/tracks/bulk-favorite",
            json={"track_ids": [t1.id, t2.id, t1.id], "favorite": True},
        )
        assert bf.status_code == 200 and bf.json()["count"] == 2
        assert gallery.get_track(t1.id).favorite is True
        assert gallery.get_track(t2.id).favorite is True
        assert gallery.get_track(t3.id).favorite is False

        exp_dir = tmp_path / "bulk_out"
        be = client.post(
            "/api/music/tracks/bulk-export",
            json={"track_ids": [t1.id, t3.id], "export_dir": str(exp_dir)},
        )
        assert be.status_code == 200 and be.json()["count"] == 2
        assert (exp_dir / t1.audio_filename).is_file()
        assert (exp_dir / t3.audio_filename).is_file()

        bd = client.post(
            "/api/music/tracks/bulk-delete",
            json={"track_ids": [t1.id, t2.id]},
        )
        assert bd.status_code == 200 and bd.json()["count"] == 2
        assert gallery.get_track(t1.id) is None
        assert gallery.get_track(t2.id) is None
        assert gallery.get_track(t3.id) is not None

        async def _fake_running() -> bool:
            return True

        created_by_tid: dict[str, dict[str, object]] = {}
        poll_attempts: dict[str, int] = {}

        async def _fake_submit(*, title: str = "", seed: int | None = None, **kwargs):
            tid = f"retry_tid_{len(created_by_tid) + 1}"
            saved = gallery.save_track(
                audio_bytes=b"ID3r", ext="mp3", title=title,
                prompt=str(kwargs.get("prompt") or "p"), lyrics="",
                language="ru", duration_sec=30.0, seed=seed or 777,
            )
            created_by_tid[tid] = saved.to_dict()
            return {"task_id": tid, "status": "queued", "seed": seed or 777}

        async def _flaky_poll(ace_tid: str, _gallery):
            poll_attempts[ace_tid] = poll_attempts.get(ace_tid, 0) + 1
            if poll_attempts[ace_tid] == 1:
                raise RuntimeError("transient timeout")
            tr = created_by_tid[ace_tid]
            return {"task_id": ace_tid, "status": "succeeded", "track": tr, "tracks": [tr]}

        mc.is_running = _fake_running  # type: ignore[method-assign]
        mc.submit_task = _fake_submit  # type: ignore[method-assign]
        mc.poll_task = _flaky_poll  # type: ignore[method-assign]

        r = client.post(
            "/api/music/generate",
            json={
                "title": "Ретрай",
                "prompt": "rock",
                "lyrics": "[verse]\nТ",
                "language": "ru",
                "duration_sec": 30,
                "stream_count": 3,
                "auto_unload_ollama": False,
            },
        )
        assert r.status_code == 200
        stream_id = r.json()["task_id"]
        item = None
        for _ in range(100):
            act = client.get("/api/activity").json()
            all_items = (act.get("active") or []) + (act.get("recent") or [])
            item = next((x for x in all_items if x["id"] == stream_id), None)
            if item and item["status"] in {"succeeded", "failed", "cancelled"}:
                break
            time.sleep(0.02)
        assert item is not None and item["status"] == "succeeded", item
        assert "3 из 3" in item["detail"]
        assert all(v == 2 for v in poll_attempts.values())


def test_custom_and_editable_style_templates(tmp_path: Path, monkeypatch) -> None:
    from aifriend.music.styles import MusicStyleStore

    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")

    app = create_speech_app(settings)
    with TestClient(app) as client:
        st = client.get("/api/music/status").json()
        assert "style_editor" in st["features"]

        orig_all = client.get("/api/music/styles").json()["styles"]
        orig_synth = next(s for s in orig_all if s["id"] == "synthwave_rock")
        assert orig_synth["is_custom"] is False and orig_synth["is_modified"] is False

        cr = client.post(
            "/api/music/styles",
            json={
                "name": "Мой Ночной Драйв",
                "category": "synth",
                "description": "Свой тест",
                "prompt": "dreamy synthwave, strictly clean vocals",
                "recommended_language": "ru",
                "bpm": 122,
                "duration_sec": 180,
                "inference_steps": 12,
                "guidance_scale": 8.5,
                "thinking": True,
                "tags": ["ночь", "драйв"],
                "sample_idea": "Ночная трасса",
                "sample_title": "Трасса",
                "sample_lyrics": "[verse]\nЕдем в ночь",
            },
        )
        assert cr.status_code == 200
        custom_id = cr.json()["style"]["id"]
        assert cr.json()["style"]["is_custom"] is True
        after_cr = client.get("/api/music/styles").json()["styles"]
        assert after_cr[0]["id"] == custom_id
        assert (tmp_path / "data" / "custom_styles.json").is_file()

        up_c = client.put(
            f"/api/music/styles/{custom_id}",
            json={
                "name": "Мой Ночной Драйв v2",
                "category": "synth",
                "prompt": "updated synthwave prompt",
                "sample_lyrics": "[verse]\nНовый текст",
                "bpm": 128,
            },
        )
        assert up_c.status_code == 200
        assert up_c.json()["style"]["sample_lyrics"] == "[verse]\nНовый текст"
        assert up_c.json()["style"]["bpm"] == 128

        up_b = client.put(
            "/api/music/styles/synthwave_rock",
            json={
                "name": orig_synth["name"],
                "category": "synth",
                "prompt": "my edited synthwave rock prompt",
                "sample_lyrics": "[verse]\nОтредактированный куплет",
            },
        )
        assert up_b.status_code == 200
        assert up_b.json()["style"]["is_modified"] is True
        reloaded = MusicStyleStore(tmp_path / "data").get_style("synthwave_rock")
        assert reloaded is not None and reloaded["is_modified"] is True
        assert reloaded["prompt"] == "my edited synthwave rock prompt"
        assert reloaded["sample_lyrics"] == "[verse]\nОтредактированный куплет"

        custom_only = client.get("/api/music/styles?category=custom").json()["styles"]
        assert {s["id"] for s in custom_only} == {custom_id, "synthwave_rock"}

        rst = client.delete("/api/music/styles/synthwave_rock")
        assert rst.status_code == 200 and rst.json()["action"] == "reset"
        assert rst.json()["style"]["is_modified"] is False
        assert rst.json()["style"]["prompt"] == orig_synth["prompt"]

        dl = client.delete(f"/api/music/styles/{custom_id}")
        assert dl.status_code == 200 and dl.json()["action"] == "deleted"
        assert not any(
            s["id"] == custom_id for s in client.get("/api/music/styles").json()["styles"]
        )
