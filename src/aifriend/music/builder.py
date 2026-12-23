"""Interactive Music Style Prompt Constructor catalog & deterministic prompt builder.

Provides an exhaustive, curated taxonomy of genres, subgenres/nuances, vocals (solo,
dual vocals, choirs, exotic techniques), strict vocal constraints, instruments, moods,
mix/production aesthetics, and tempo presets tuned specifically for ACE-Step 1.5 Turbo.
"""
# ruff: noqa: E501

from __future__ import annotations

from typing import Any

# Every option: id, label (Russian UI), prompt (precise English ACE-Step phrase), optional extras.
STYLE_BUILDER_CATALOG: dict[str, Any] = {
    "genres": [
        {"id": "black_metal", "label": "🖤 Black Metal", "prompt": "raw extreme black metal", "bpm": 172},
        {"id": "symphonic_black", "label": "🔥 Symphonic Black Metal", "prompt": "symphonic black metal", "bpm": 160},
        {"id": "blackened_death", "label": "💀 Blackened Death Metal", "prompt": "extreme blackened death metal", "bpm": 158},
        {"id": "melodic_death", "label": "⚡ Melodic Death / Groove Metal", "prompt": "crushing groove melodic death metal", "bpm": 146},
        {"id": "gothic_metal", "label": "🦇 Gothic Metal", "prompt": "heavy atmospheric gothic metal", "bpm": 118},
        {"id": "love_metal", "label": "🥀 Love Metal (HIM-style)", "prompt": "melodic dark romantic gothic love metal rock", "bpm": 126},
        {"id": "doom_metal", "label": "🕯️ Gothic Doom / Dark Metal", "prompt": "melodic dark gothic doom metal", "bpm": 98},
        {"id": "symphonic_metal", "label": "⚔️ Symphonic / Power Metal", "prompt": "epic symphonic power metal", "bpm": 148},
        {"id": "metalcore", "label": "⛓️ Modern Metalcore", "prompt": "modern heavy melodic metalcore", "bpm": 138},
        {"id": "industrial_metal", "label": "⚙️ Industrial Metal (Rammstein-style)", "prompt": "crushing industrial metal", "bpm": 126},
        {"id": "folk_metal", "label": "🐺 Folk / Pagan Metal", "prompt": "epic pagan folk metal", "bpm": 136},
        {"id": "post_punk", "label": "🌧️ Пост-панк / Doomer Rock", "prompt": "atmospheric Eastern European post-punk", "bpm": 132},
        {"id": "leningrad_post_punk", "label": "⭐ Ленинградский пост-панк (80-е)", "prompt": "late-1980s Soviet Leningrad new-wave post-punk rock anthem", "bpm": 134},
        {"id": "russian_chanson", "label": "🪗 Русский шансон / Городской романс", "prompt": "authentic 1990s Russian lyrical chanson and urban tavern romance", "bpm": 104},
        {"id": "russian_blatnyak", "label": "⛓️ Блатняк / Уличный шансон (90–2000-е)", "prompt": "driving late-1990s Russian gritty street chanson blatnyak", "bpm": 124},
        {"id": "grunge", "label": "🔥 Гранж 90-х", "prompt": "raw 90s Seattle grunge alternative rock", "bpm": 112},
        {"id": "indie_rock", "label": "🎸 Инди / Альтернативный рок", "prompt": "modern alternative indie rock", "bpm": 126},
        {"id": "acoustic_folk", "label": "🏕️ Акустический Фолк / Баллада", "prompt": "warm acoustic folk rock ballad", "bpm": 92},
        {"id": "synthwave", "label": "🌃 Synthwave / Retrowave", "prompt": "atmospheric 80s synthwave rock", "bpm": 118},
        {"id": "darkwave", "label": "🌑 Darkwave / Coldwave", "prompt": "cold nocturnal darkwave coldwave", "bpm": 124},
        {"id": "cyberpunk", "label": "🤖 Cyberpunk / Darksynth", "prompt": "aggressive cyberpunk darksynth electronic", "bpm": 130},
        {"id": "electropop", "label": "💫 Electropop / Dance-Pop", "prompt": "modern glossy electropop", "bpm": 122},
        {"id": "cloud_rap", "label": "☁️ Cloud Rap / Melodic Trap", "prompt": "atmospheric melodic cloud rap trap", "bpm": 136},
        {"id": "boombap", "label": "📻 Олдскул Boom Bap (90-е)", "prompt": "classic 90s boom bap hip hop", "bpm": 92},
        {"id": "dark_rnb", "label": "🍷 Dark R&B / Neo-Soul", "prompt": "smooth intimate dark R&B neo-soul", "bpm": 84},
        {"id": "liquid_dnb", "label": "🌊 Liquid Drum & Bass", "prompt": "atmospheric liquid drum and bass", "bpm": 174},
        {"id": "deep_house", "label": "🪩 Melodic Deep House", "prompt": "organic melodic deep house", "bpm": 122},
        {"id": "phonk", "label": "🚗 Drift Phonk", "prompt": "aggressive Memphis drift phonk", "bpm": 130},
        {"id": "ambient_enigma", "label": "🌌 Мистический Ambient / Enigma", "prompt": "mystical 90s new-age ambient downtempo", "bpm": 90},
        {"id": "cinematic_ost", "label": "🎬 Эпический Кино-Оркестр (OST)", "prompt": "epic Hollywood cinematic orchestral score", "bpm": 110},
        {"id": "neoclassical", "label": "🎹 Неоклассика", "prompt": "emotional intimate neoclassical chamber music", "bpm": 78},
        {"id": "blues_rock", "label": "🥃 Блюз-Рок", "prompt": "smoky slow 6/8 midnight blues rock", "bpm": 78},
        {"id": "bossa_jazz", "label": "🌴 Bossa Nova / Nu-Jazz", "prompt": "warm acoustic bossa nova nu-jazz", "bpm": 106},
        {"id": "balkan_punk", "label": "🎺 Балканский Фолк-Панк", "prompt": "wild driving Balkan gypsy brass folk-punk", "bpm": 154},
    ],
    "subgenres": [
        {"id": "norwegian_raw", "label": "❄️ Сырой скандинавский (Raw Norwegian)", "prompt": "second-wave raw Norwegian underground aesthetics"},
        {"id": "symphonic_layer", "label": "🎻 Симфоническая аранжировка", "prompt": "grand symphonic orchestral layers"},
        {"id": "gothic_cathedral", "label": "⛪ Готический соборный стиль", "prompt": "dramatic cathedral gothic architecture"},
        {"id": "cyber_baroque", "label": "🏛️ Кибер-Барокко (классика + синт)", "prompt": "cyber-baroque classical electronic crossover"},
        {"id": "dark_fairytale", "label": "👻 Тёмная сказка (Tim Burton vibe)", "prompt": "eerie dark fairy-tale theatrical mood"},
        {"id": "pagan_ritual", "label": "🔥 Языческий / Ритуальный", "prompt": "ancient northern pagan tribal ritual"},
        {"id": "slavic_ethno", "label": "🌾 Славянские фолк-мотивы", "prompt": "authentic Slavic Eastern European folk motifs"},
        {"id": "melodic_catchy", "label": "🎵 Мелодичный и цепляющий припев", "prompt": "catchy anthemic melodic hooks"},
        {"id": "crushing_breakdowns", "label": "🔨 Тяжёлые брейкдауны и грув", "prompt": "crushing heavy rhythmic breakdowns and groove"},
        {"id": "progressive", "label": "🌀 Прогрессивный / Сложная структура", "prompt": "progressive dynamic evolving song structure"},
        {"id": "shoegaze", "label": "🌫️ Шугейз / Стена реверберации", "prompt": "dreamy shoegaze wall of shimmering reverb"},
        {"id": "retro_80s", "label": "📼 Ретро 80-х (аналог)", "prompt": "authentic 1980s vintage analog hardware style"},
        {"id": "gritty_90s", "label": "📻 Сырой дух 90-х", "prompt": "gritty 1990s analog tape aesthetic"},
        {"id": "electro_crossover", "label": "⚡ Электронный кроссовер", "prompt": "modern heavy electronic rock crossover"},
        {"id": "unplugged", "label": "🪵 Камерный / Unplugged", "prompt": "intimate stripped-down acoustic unplugged feel"},
        {"id": "operatic_drama", "label": "🎭 Оперная театральность", "prompt": "theatrical dramatic operatic grandeur"},
        {"id": "nocturnal_noir", "label": "🕵️ Ночной кибер-нуар", "prompt": "bleak rain-soaked midnight noir atmosphere"},
        {"id": "speed_thrash", "label": "💨 Сверхскоростной напор", "prompt": "relentless high-speed ferocious overdrive"},
    ],
    "vocals": [
        # Solo Male
        {"id": "male_clean_baritone", "label": "🎤 Мужской чистый баритон", "prompt": "deep resonant clean baritone male vocals", "kind": "clean"},
        {"id": "male_deep_bass", "label": "🕯️ Сверхглубокий бархатный бас (HIM / Type O)", "prompt": "ultra-deep cavernous velvety bass-baritone male vocals with seductive vibrato", "kind": "clean"},
        {"id": "male_clean_tenor", "label": "✨ Мужской чистый высокий тенор", "prompt": "soaring expressive clean high tenor male vocals", "kind": "clean"},
        {"id": "male_raspy_rock", "label": "🔥 Мужской хриплый рок-вокал", "prompt": "raw emotional raspy gravelly male rock vocals", "kind": "raspy"},
        {"id": "male_chanson_husky", "label": "🪗 Хрипловатый душевный баритон (шансон)", "prompt": "raw raspy gravelly husky heartfelt male baritone storytelling vocals with clear articulation", "kind": "raspy"},
        {"id": "male_stoic_postpunk", "label": "⭐ Низкий сдержанный баритон (пост-панк 80-х)", "prompt": "low calm stoic resolute deadpan baritone male vocals with crisp clear diction and zero pop vibrato", "kind": "clean"},
        {"id": "male_guttural_growl", "label": "💀 Мужской жёсткий гроул / гуттурал", "prompt": "relentless ultra-low cavernous harsh guttural death growl male vocals", "kind": "extreme"},
        {"id": "male_black_shriek", "label": "🖤 Блэк-метал скрим / рваный шрайк", "prompt": "piercing demonic harsh raspy black metal shriek and venomous screamed vocals", "kind": "extreme"},
        {"id": "male_throat_singing", "label": "🐺 Горловое пение (тувинское / шаманское)", "prompt": "deep resonant Tuvan shamanic throat singing vocal drones", "kind": "exotic"},
        {"id": "male_rap_flow", "label": "🎧 Мужской рэп / чёткий речитатив", "prompt": "confident crisp rhythmic male rap vocals", "kind": "clean"},
        # Solo Female
        {"id": "female_clean_soft", "label": "🌸 Женский чистый нежный вокал", "prompt": "soft airy crystal-clear clean female vocals", "kind": "clean"},
        {"id": "female_operatic_soprano", "label": "👑 Женское оперное сопрано", "prompt": "soaring dramatic clean operatic female soprano vocals with rich vibrato", "kind": "clean"},
        {"id": "female_velvet_alto", "label": "🍷 Женский глубокий бархатный альт", "prompt": "warm smoky deep soulful contralto female vocals", "kind": "clean"},
        {"id": "female_folk_ethno", "label": "🌾 Женский народный / фолк вокал", "prompt": "powerful authentic resonant traditional folk female vocals", "kind": "clean"},
        {"id": "female_extreme_scream", "label": "⚡ Женский агрессивный скрим / гроул", "prompt": "ferocious aggressive harsh female extreme metal scream and growl vocals", "kind": "extreme"},
        # Dual Vocals
        {"id": "duet_2m_growl_clean", "label": "⚔️ 2 мужских: Гроул + Чистый баритон", "prompt": "dual male vocals alternating brutal low harsh death growl verses with soaring clean deep baritone choruses", "kind": "contrast"},
        {"id": "duet_2m_clean", "label": "🎸 2 мужских: Баритон + Тенор (чистый дуэт)", "prompt": "dual clean male vocals with deep baritone and high tenor trading lines and rich two-part harmonies", "kind": "clean"},
        {"id": "duet_2f_soprano_alto", "label": "👑 2 женских: Оперное сопрано + Альт", "prompt": "dual clean female vocals intertwining crystal operatic soprano and warm smoky contralto in lush harmonies", "kind": "clean"},
        {"id": "duet_mf_beauty_beast", "label": "🥀 М+Ж: Гроул + Ангельское сопрано", "prompt": "beauty-and-the-beast duet contrasting ferocious deep harsh male guttural growl with clean angelic operatic female soprano", "kind": "contrast"},
        {"id": "duet_mf_bass_soft", "label": "🌃 М+Ж: Глубокий бас + Нежный женский", "prompt": "male and female vocal duet combining deep velvety male bass-baritone with airy dreamy clean female vocals", "kind": "clean"},
        # Choirs & Exotics
        {"id": "choir_gregorian", "label": "⛪ Грегорианский мужской хорал", "prompt": "solemn reverent deep unison male monastery Gregorian chant choir with cathedral reverb", "kind": "clean"},
        {"id": "choir_children", "label": "👻 Детский хор (мистический / чистый)", "prompt": "haunting innocent crystalline unison children's choir vocals", "kind": "clean"},
        {"id": "choir_gothic_dark", "label": "🦇 Мрачный готический / оперный хор", "prompt": "grand dark ominous gothic mixed orchestral choir", "kind": "clean"},
        {"id": "choir_viking_gang", "label": "🛡️ Боевой мужской хор викингов / ганг-вокал", "prompt": "booming fierce male warrior gang chorus chants", "kind": "raspy"},
        {"id": "vocal_vocoder", "label": "🤖 Роботизированный вокодер", "prompt": "cold futuristic distorted robotic vocoder vocals", "kind": "exotic"},
        {"id": "instrumental_only", "label": "🎹 Строго инструментал (0% вокала)", "prompt": "strictly instrumental only with zero vocals and no singing", "kind": "instrumental"},
    ],
    "vocal_strictness": [
        {
            "id": "strict_clean",
            "label": "✨ Строго чистый вокал (без крика и хрипа)",
            "prompt": "strictly clean melodic singing throughout from start to finish with clear articulation and consistent vocal tone",
            "guidance_scale": 8.0,
            "thinking": True,
        },
        {
            "id": "strict_extreme",
            "label": "💀 Постоянный экстрим / гроул весь трек",
            "prompt": "constant harsh extreme guttural growl and screamed vocal delivery from start to finish on every verse and chorus",
            "guidance_scale": 10.0,
            "thinking": False,
        },
        {
            "id": "strict_contrast",
            "label": "⚖️ Чёткий контраст (куплет ≠ припев / дуэт)",
            "prompt": "clear structured contrast between distinct vocal parts across verses and choruses with crisp transitions",
            "guidance_scale": 9.0,
            "thinking": True,
        },
        {
            "id": "strict_consistent",
            "label": "🔒 Строго держаться выбранного тембра",
            "prompt": "strictly consistent vocal timbre and delivery throughout with no sudden style drift",
            "guidance_scale": 8.5,
            "thinking": True,
        },
        {
            "id": "free",
            "label": "🎨 Свободная интерпретация модели",
            "prompt": "",
            "guidance_scale": 7.5,
            "thinking": True,
        },
    ],
    "instruments": [
        # Guitars & Bass
        {"id": "tremolo_guitars", "label": "⚡ Тремоло перегруженные гитары", "prompt": "blistering high-speed tremolo-picked buzzsaw distorted guitars"},
        {"id": "downtuned_riffs", "label": "🎸 Тяжёлые низкие риффы (downtuned)", "prompt": "heavy downtuned palm-muted chugging distorted electric guitars"},
        {"id": "guitar_solo", "label": "🔥 Виртуозное гитарное соло", "prompt": "soaring expressive melodic electric guitar lead solo"},
        {"id": "chorus_guitar", "label": "🌧️ Чистая гитара с хорусом (пост-панк)", "prompt": "shimmering chorus-drenched clean electric guitar arpeggios"},
        {"id": "fuzz_guitar", "label": "📻 Грязный фузз-гитарный перегруз", "prompt": "thick heavy Big-Muff fuzz distorted electric guitars"},
        {"id": "acoustic_guitar", "label": "🏕️ Акустическая гитара", "prompt": "warm fingerpicked and strummed acoustic guitar"},
        {"id": "nylon_guitar_fingerpick", "label": "🎸 Нейлоновая гитара (перебор / шансон)", "prompt": "warm nylon-string classical guitar fingerpicking and rhythmic yard-song strumming"},
        {"id": "heavy_bass", "label": "🔊 Плотный ведущий бас", "prompt": "thick driving rumbling electric bass guitar"},
        {"id": "sub_808", "label": "💣 Глубокий 808 саб-бас", "prompt": "deep gliding 808 sub bass"},
        # Drums
        {"id": "blast_beats", "label": "🌪️ Ураганные бластбиты", "prompt": "relentless fast furious blast beats"},
        {"id": "double_kick", "label": "🥁 Мощная двойная бочка", "prompt": "thunderous galloping double kick metal drums"},
        {"id": "live_rock_drums", "label": "🥁 Живые плотные рок-барабаны", "prompt": "punchy live acoustic rock drum kit with crisp snare"},
        {"id": "retro_drum_machine", "label": "📼 Ретро драм-машина 80-х (gated snare)", "prompt": "vintage 80s drum machine with punchy gated-reverb snare"},
        {"id": "rx5_drum_machine", "label": "🥁 Сухая драм-машина 80-х (пост-панк бит)", "prompt": "tight dry punchy late-1980s vintage drum machine snare and steady driving four-on-the-floor kick"},
        {"id": "taiko_war_drums", "label": "🛡️ Боевые / Тайко барабаны", "prompt": "massive booming taiko and tribal war drums"},
        {"id": "breakbeat", "label": "⚡ Брейкбит / Быстрый электро-бит", "prompt": "crisp fast rolling breakbeat percussion"},
        # Keys & Synths
        {"id": "pipe_organ", "label": "⛪ Кафедральный орган (Pipe Organ)", "prompt": "booming majestic cathedral pipe organ"},
        {"id": "gothic_keys", "label": "🎹 Тёмные готические клавиши", "prompt": "dark shimmering gothic keyboards and melancholic piano"},
        {"id": "grand_piano", "label": "🎹 Живой рояль / фортепиано", "prompt": "expressive resonant acoustic grand piano"},
        {"id": "analog_synths", "label": "🌃 Аналоговые синты 80-х / арпеджио", "prompt": "pulsing Juno and Moog analog synth arpeggios and lush pads"},
        {"id": "acid_cyber_synths", "label": "🤖 Кислотные киберпанк-синты", "prompt": "screaming overdriven acid cyberpunk lead synths"},
        {"id": "harpsichord", "label": "🏛️ Клавесин (барокко)", "prompt": "crisp baroque harpsichord arpeggios"},
        {"id": "music_box", "label": "👻 Музыкальная шкатулка / челеста", "prompt": "delicate eerie twinkling music box celesta"},
        {"id": "hammond_organ", "label": "🥃 Орган Хаммонд B3", "prompt": "swirling warm Hammond B3 organ"},
        {"id": "rhodes_piano", "label": "🍷 Электропиано Rhodes", "prompt": "warm lush Fender Rhodes electric piano"},
        # Orchestra & Ethnic
        {"id": "symphonic_strings", "label": "🎻 Симфонические струнные", "prompt": "sweeping dramatic orchestral violin and cello string section"},
        {"id": "solo_violin", "label": "🎻 Сольная скрипка / фолк-фиддл", "prompt": "expressive passionate solo violin lead"},
        {"id": "solo_cello", "label": "🎻 Глубокая виолончель", "prompt": "warm mournful expressive solo cello"},
        {"id": "brass_horns", "label": "🎺 Духовая секция (трубы / валторны)", "prompt": "heroic bold brass section trumpets and French horns"},
        {"id": "saxophone", "label": "🎷 Тенор-саксофон", "prompt": "smooth soulful velvety tenor saxophone solo"},
        {"id": "gusli_hurdy", "label": "🐺 Гусли / Колёсная лира / Тагельхарпа", "prompt": "plucked Slavic gusli, bowed tagelharpa and hurdy-gurdy drone"},
        {"id": "ethnic_flute", "label": "🎋 Флейта / Сякухати", "prompt": "haunting breathy wooden folk flute and shakuhachi"},
        {"id": "accordion", "label": "🪗 Аккордеон / Баян (драйвовый)", "prompt": "frantic expressive virtuoso accordion"},
        {"id": "bayan_chanson", "label": "🪗 Русский баян (душевный шансон)", "prompt": "expressive melancholic Russian bayan accordion counter-melodies and warm chords"},
        {"id": "church_bells", "label": "🔔 Церковные / соборные колокола", "prompt": "deep tolling bronze cathedral church bells"},
    ],
    "moods": [
        {"id": "furious_aggressive", "label": "🔥 Агрессивное и яростное", "prompt": "relentless aggressive furious high-intensity energy"},
        {"id": "cold_grim", "label": "❄️ Ледяное и суровое", "prompt": "freezing cold grim frostbitten atmosphere"},
        {"id": "dark_romantic", "label": "🥀 Тёмно-романтичное и страстное", "prompt": "bittersweet dark romantic sensual passion"},
        {"id": "melancholic", "label": "🌧️ Меланхоличное и глубокое", "prompt": "deeply melancholic brooding nocturnal sorrow"},
        {"id": "epic_majestic", "label": "⚔️ Эпичное и величественное", "prompt": "monumental heroic epic grandeur"},
        {"id": "mystical_sacred", "label": "🕯️ Мистическое и сакральное", "prompt": "sacred hypnotic mystical ancient ritual mood"},
        {"id": "eerie_gothic", "label": "👻 Жутковатая сказка / Хоррор", "prompt": "haunting eerie gothic suspense"},
        {"id": "neon_night", "label": "🌃 Ночной неон и дождь", "prompt": "rain-soaked neon midnight urban drive"},
        {"id": "adrenaline_drive", "label": "⚡ Бешеный драйв и адреналин", "prompt": "high-octane headbanging adrenaline drive"},
        {"id": "hypnotic_trance", "label": "🌀 Гипнотическое и трансовое", "prompt": "hypnotic entrancing meditative flow"},
        {"id": "heartfelt_warm", "label": "🏕️ Душевное и тёплое", "prompt": "sincere warm heartfelt storytelling intimacy"},
        {"id": "festive_wild", "label": "🎉 Безумный весёлый угар", "prompt": "wild festive chaotic party celebration"},
        {"id": "uplifting", "label": "🌅 Воодушевляющее и светлое", "prompt": "soaring uplifting euphoric sunrise energy"},
    ],
    "production": [
        {"id": "wall_of_sound", "label": "🧱 Плотная стена звука (Wall of Sound)", "prompt": "massive dense heavy wall-of-sound metal mastering"},
        {"id": "raw_lofi_ug", "label": "📼 Сырой андеграунд / Lo-Fi", "prompt": "raw gritty underground lo-fi analog tape production"},
        {"id": "cathedral_reverb", "label": "⛪ Глубокая соборная реверберация", "prompt": "vast cavernous stone-cathedral hall reverb"},
        {"id": "studio_crystal", "label": "💎 Кристально чистый студийный микс", "prompt": "crystal-clear modern polished studio production with wide stereo"},
        {"id": "cinematic_imax", "label": "🎬 Широкий кино-оркестровый звук", "prompt": "expansive IMAX concert-hall cinematic dynamic mix"},
        {"id": "vinyl_warmth", "label": "📻 Тёплый винил и аналог", "prompt": "warm vintage analog tape and subtle dusty vinyl texture"},
        {"id": "club_punch", "label": "🔊 Мощный клубный панч", "prompt": "tight punchy loud club-ready bass-heavy mix"},
        {"id": "intimate_room", "label": "🪵 Камерный живой звук комнаты", "prompt": "natural intimate close-mic wooden room acoustics"},
    ],
    "tempo_presets": [
        {"id": "auto", "label": "⚙️ Авто (по жанрам)", "bpm": 0},
        {"id": "slow", "label": "🐢 Медленный тягучий (80 BPM)", "bpm": 80},
        {"id": "mid_heavy", "label": "🦇 Средний тяжёлый (110 BPM)", "bpm": 110},
        {"id": "mid_drive", "label": "🎸 Драйвовый средний (128 BPM)", "bpm": 128},
        {"id": "fast_metal", "label": "⚡ Быстрый напор (148 BPM)", "bpm": 148},
        {"id": "extreme_blast", "label": "🌪️ Ураганный экстрим (174 BPM)", "bpm": 174},
    ],
}


def get_style_builder_catalog() -> dict[str, Any]:
    """Return the full Style Prompt Constructor taxonomy for the UI and API."""
    return STYLE_BUILDER_CATALOG


def build_custom_style_prompt(
    *,
    genres: list[str] | None = None,
    subgenres: list[str] | None = None,
    vocals: list[str] | None = None,
    vocal_strictness: str = "strict_consistent",
    instruments: list[str] | None = None,
    moods: list[str] | None = None,
    production: list[str] | None = None,
    tempo_preset: str = "auto",
) -> dict[str, Any]:
    """Deterministically assemble an ACE-Step 1.5 prompt + optimal params from selected IDs."""
    by_id: dict[str, dict[str, dict[str, Any]]] = {
        sec: {item["id"]: item for item in items}
        for sec, items in STYLE_BUILDER_CATALOG.items()
        if isinstance(items, list)
    }

    parts: list[str] = []
    sel_genres = [by_id["genres"][x] for x in (genres or []) if x in by_id["genres"]]
    sel_sub = [by_id["subgenres"][x] for x in (subgenres or []) if x in by_id["subgenres"]]
    sel_voc = [by_id["vocals"][x] for x in (vocals or []) if x in by_id["vocals"]]
    sel_inst = [by_id["instruments"][x] for x in (instruments or []) if x in by_id["instruments"]]
    sel_mood = [by_id["moods"][x] for x in (moods or []) if x in by_id["moods"]]
    sel_prod = [by_id["production"][x] for x in (production or []) if x in by_id["production"]]
    strict_item = by_id["vocal_strictness"].get(vocal_strictness)

    if len(sel_genres) > 1:
        parts.append(" and ".join(g["prompt"] for g in sel_genres) + " genre fusion")
    elif len(sel_genres) == 1:
        parts.append(sel_genres[0]["prompt"])

    for s in sel_sub:
        parts.append(s["prompt"])

    is_instrumental = any(v.get("kind") == "instrumental" for v in sel_voc)
    is_extreme = any(v.get("kind") == "extreme" for v in sel_voc)

    if is_instrumental:
        parts.append("strictly instrumental only with zero vocals and no singing")
    else:
        for v in sel_voc:
            parts.append(v["prompt"])
        if strict_item and strict_item.get("prompt"):
            parts.append(strict_item["prompt"])

    for inst in sel_inst:
        parts.append(inst["prompt"])
    for m in sel_mood:
        parts.append(m["prompt"])
    for pr in sel_prod:
        parts.append(pr["prompt"])

    # Compute recommended BPM, guidance_scale, steps, thinking, language
    tempo_item = by_id["tempo_presets"].get(tempo_preset)
    if tempo_item and int(tempo_item.get("bpm") or 0) > 0:
        bpm = int(tempo_item["bpm"])
    elif sel_genres:
        bpm = int(round(sum(int(g.get("bpm") or 120) for g in sel_genres) / len(sel_genres)))
    else:
        bpm = 124

    guidance_scale = 8.0
    thinking = True
    if strict_item:
        guidance_scale = float(strict_item.get("guidance_scale", 8.0))
        thinking = bool(strict_item.get("thinking", True))
    if is_extreme and not any(v.get("kind") in ("clean", "contrast") for v in sel_voc):
        guidance_scale = max(guidance_scale, 9.8)
        thinking = False
    steps = 12 if (is_extreme or len(sel_genres) > 1 or len(sel_voc) > 1) else 10

    return {
        "prompt": ", ".join(p for p in parts if p),
        "bpm": bpm,
        "guidance_scale": guidance_scale,
        "inference_steps": steps,
        "thinking": thinking,
        "recommended_language": "instrumental" if is_instrumental else "auto",
    }
