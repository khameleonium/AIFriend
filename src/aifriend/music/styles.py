"""Curated Music Style & Genre Combination Library tuned for ACE-Step 1.5 Turbo.

Every preset uses highly detailed, acoustically explicit prompts with strict vocal
constraints (clean-only, constant harsh growl/shriek, dual vocals, choirs, or
strictly instrumental) plus exact instrumentation, rhythm section, mix aesthetics,
and optimal generation parameters (BPM, duration, steps, guidance_scale, thinking).
"""
# ruff: noqa: E501

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from aifriend.music.sample_lyrics import SAMPLE_LYRICS_BY_STYLE


@dataclass(frozen=True)
class MusicStylePreset:
    id: str
    name: str
    category: str
    category_label: str
    description: str
    prompt: str
    recommended_language: str
    bpm: int
    duration_sec: int
    inference_steps: int
    thinking: bool
    tags: tuple[str, ...]
    sample_idea: str
    guidance_scale: float = 7.5

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["tags"] = list(self.tags)
        sample_title, sample_lyrics = SAMPLE_LYRICS_BY_STYLE.get(self.id, (self.name, ""))
        data["sample_title"] = sample_title
        data["sample_lyrics"] = sample_lyrics
        return data


STYLE_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("all", "Все стили"),
    ("synth", "🌃 Synthwave и Кибер"),
    ("rock", "🎸 Рок, Пост-панк и Метал"),
    ("chanson", "🪗 Шансон и Дворовая"),
    ("duets", "🎭 Дуэты, Хоры и Экзотика"),
    ("urban", "🎤 Поп, Рэп и R&B"),
    ("electronic", "🎧 Электроника и Клуб"),
    ("cinematic", "🎻 Кино, Игры и Lo-Fi"),
    ("fusion", "🌍 Фьюжн и Комбинации"),
)


MUSIC_STYLE_LIBRARY: tuple[MusicStylePreset, ...] = (
    # ==================== 1. SYNTHWAVE & CYBER ====================
    MusicStylePreset(
        id="synthwave_rock",
        name="🌃 Неоновый Synthwave Rock",
        category="synth",
        category_label="🌃 Synthwave и Кибер",
        description="Меланхоличный ночной драйв: строго чистый эмоциональный мужской вокал, аналоговые синты 80-х, живая электрогитара и плотные ударные.",
        prompt=(
            "atmospheric 80s synthwave rock, strictly clean emotional melancholic male baritone-tenor vocals throughout with clear articulation and zero harsh screaming, "
            "crunchy chorus-treated electric rhythm guitars and soaring melodic lead guitar solo, pulsing Juno-106 analog synth arpeggios and warm brass pads, "
            "punchy gated-reverb snare and tight acoustic-electronic rock drums, driving warm analog synth bassline, wide glossy retro-modern stereo mix, neon rain midnight mood"
        ),
        recommended_language="auto",
        bpm=118,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("синтвейв", "рок", "неон", "ночь", "гитара", "80s", "synthwave", "чистый вокал"),
        sample_idea="Ночная поездка по дождливому мегаполису сквозь огни витрин",
    ),
    MusicStylePreset(
        id="darkwave_coldwave",
        name="🖤 Darkwave / Ночной Coldwave",
        category="synth",
        category_label="🌃 Synthwave и Кибер",
        description="Холодный нуарный синти-поп: строго чистый глубокий отстранённый баритон, пульсирующий бас, винтажная драм-машина и реверберация.",
        prompt=(
            "cold nocturnal darkwave coldwave synthpop, strictly clean deep detached resonant baritone male vocals throughout with somber dry-reverb delivery, "
            "hypnotic pulsing sawtooth analog synth bassline, shimmering cold string-machine pads, crisp vintage LinnDrum and TR-707 drum machine beats, "
            "sparse chorus-drenched post-punk guitar accents, cavernous dark plate reverb, bleak minimalist noir melancholic atmosphere"
        ),
        recommended_language="auto",
        bpm=124,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("дарквейв", "колдвейв", "нуар", "баритон", "darkwave", "synth", "чистый вокал"),
        sample_idea="Тени на пустой станции метро в три часа ночи",
    ),
    MusicStylePreset(
        id="cyberpunk_industrial",
        name="🤖 Cyberpunk Industrial Bass",
        category="synth",
        category_label="🌃 Synthwave и Кибер",
        description="Агрессивный киберпанк-индастриал: искажённый вокал с перегрузом, рёв дисторшн-баса, металлическая перкуссия и дистопический напор.",
        prompt=(
            "aggressive cyberpunk darksynth industrial electronic metal, gritty distorted aggressive shouted and vocoder-layered male vocals throughout, "
            "razor-sharp overdriven acid synth leads and snarling distorted Reese bass, heavy industrial metallic clangs and stomping four-on-the-floor compressed drums, "
            "chugging palm-muted industrial guitar stabs, dark club-ready wall-of-sound mastering, relentless dystopian megacity high-adrenaline energy"
        ),
        recommended_language="auto",
        bpm=130,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.5,
        tags=("киберпанк", "индастриал", "бас", "агрессивный", "cyberpunk", "darksynth"),
        sample_idea="Побег из цифрового лабиринта неонового мегаполиса",
    ),
    MusicStylePreset(
        id="dreamwave_female",
        name="✨ Dreamwave / Retrowave (женский вокал)",
        category="synth",
        category_label="🌃 Synthwave и Кибер",
        description="Воздушный мечтательный ретровейв: строго чистый нежный эфирный женский вокал, переливы синтезаторов Juno и закатная ностальгия.",
        prompt=(
            "dreamy 80s retrowave dreamwave synthpop, strictly clean soft ethereal airy female vocals throughout with delicate harmonies and warm reverb, "
            "shimmering lush Juno and Prophet analog synth pads, twinkling bell arpeggios, gentle warm round synth bass, "
            "crisp vintage gated-reverb snare and relaxed steady electronic drums, warm cassette-tape analog polish, sunset coastal highway nostalgic mood"
        ),
        recommended_language="auto",
        bpm=108,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("ретровейв", "женский вокал", "мечтательный", "80s", "dreamwave", "чистый вокал"),
        sample_idea="Закат над океаном и воспоминания о бесконечном лете",
    ),
    MusicStylePreset(
        id="outrun_instrumental",
        name="🏎️ Outrun Turbo (инструментал)",
        category="synth",
        category_label="🌃 Synthwave и Кибер",
        description="Скоростной строго инструментальный ретро-синтвейв (0% вокала) с зажигательным гитарным соло — идеально для фона и игр.",
        prompt=(
            "energetic high-speed 80s outrun synthwave, strictly instrumental only with zero vocals and no singing, "
            "blazing virtuosic overdriven electric guitar lead solo, fast rolling 16th-note analog arpeggio bassline, "
            "bright brassy DX7 and analog synth hooks, punchy retro gated-reverb drums with tom fills, crisp arcade-modern production, midnight highway adrenaline"
        ),
        recommended_language="instrumental",
        bpm=134,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("инструментал", "аркада", "гонки", "соло", "outrun", "без вокала"),
        sample_idea="Инструментальная ночная гонка по автостраде будущего",
    ),
    # ==================== 2. ROCK, POST-PUNK & METAL ====================
    MusicStylePreset(
        id="russian_postpunk",
        name="🌧️ Пост-панк / Doomer Rock",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Атмосферный пост-панк: строго чистый низкий отстранённый мужской баритон, гитара с холодным хорусом, ведущий бас и кассетная фактура.",
        prompt=(
            "atmospheric Eastern European post-punk doomer rock, strictly clean deep monotonous detached baritone male vocals throughout with cold hall reverb, "
            "prominent driving picked bass guitar carrying the melody, shimmering chorus-drenched clean and slightly overdriven electric guitar arpeggios, "
            "steady rigid cold drum machine and crisp hi-hat rhythm, subtle gloomy analog synth pad, authentic lo-fi tape warmth, overcast autumn concrete nostalgia"
        ),
        recommended_language="ru",
        bpm=132,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("пост-панк", "русский рок", "думер", "хорус", "гитара", "post-punk", "чистый вокал"),
        sample_idea="Панельные дома в осеннем тумане и свет одинокого окна",
    ),
    MusicStylePreset(
        id="leningrad_post_punk_80s",
        name="⭐ Ленинградский Пост-панк (героический романтизм 80-х)",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Культовый советский пост-панк конца 80-х: сдержанный низкий ровный баритон с чёткой дикцией, звонкая чистая соло-гитара с хорусом и дилеем, сухая драм-машина 80-х и упругий бас.",
        prompt=(
            "iconic late-1980s Soviet Leningrad new-wave post-punk rock anthem, strictly clean low calm stoic resolute deadpan baritone male vocals throughout with crisp clear Russian diction, steady rhythmic phrasing and zero screaming or pop vibrato, "
            "bright crystalline chorus-and-delay clean electric lead guitar playing memorable sparse melodic single-note hooks over rhythmic strummed guitar, "
            "tight dry punchy late-1980s vintage drum machine snare with steady driving four-on-the-floor kick, driving melodic plucked electric bass guitar, "
            "subtle cold analog string-pad synth chords, authentic 1988 analog tape rock studio mix, stoic nocturnal urban romanticism and quiet defiant heroism"
        ),
        recommended_language="ru",
        bpm=134,
        duration_sec=210,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.2,
        tags=("ленинградский рок", "русский рок 80-х", "пост-панк", "героический", "хорус", "драм-машина", "баритон", "чистый вокал"),
        sample_idea="Ночные крыши, холодный ветер, пачка сигарет и дорога к звёздам",
    ),
    MusicStylePreset(
        id="leningrad_acoustic_rock_80s",
        name="🎸 Квартирник 80-х (акустический ленинградский рок)",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Честный камерный рок под жёсткий акустический бой: ровный низкий спокойный мужской баритон, стальные струны с глушением, простой бас и уютная плёночная атмосфера.",
        prompt=(
            "intimate late-1980s Soviet apartment-concert acoustic post-punk folk rock, strictly clean low calm resonant baritone male vocals throughout with unadorned honest conversational delivery and crystal-clear Russian articulation, "
            "prominent steel-string acoustic guitar played with energetic driving rhythmic chord strumming and crisp muted percussive downstrokes, "
            "simple steady clean electric bass guitar and understated dry rimshot snare with light tambourine pulse, "
            "warm raw analog reel-to-reel tape room ambiance, soulful late-night kitchen poetic solitude"
        ),
        recommended_language="ru",
        bpm=116,
        duration_sec=200,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("квартирник", "акустика", "ленинградский рок", "русский рок 80-х", "бой", "баритон", "гитара", "чистый вокал"),
        sample_idea="Тёплая кухня, старый чайник, дождь за окном и честный разговор до утра",
    ),
    MusicStylePreset(
        id="leningrad_heroic_ballad_80s",
        name="🌙 Ленинградская Рок-Баллада (холодный звёздный свет)",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Торжественная меланхоличная рок-баллада конца 80-х: глубокий спокойный баритон, певучая гитара с хорусом и ревербом, холодные аналоговые струнные и гулкий бит.",
        prompt=(
            "sweeping melancholic late-1980s Soviet post-punk rock ballad, strictly clean deep resonant stoic male baritone vocals throughout with solemn restrained emotional weight and crystal-clear Russian phrasing, "
            "slow hypnotic reverb-soaked clean chorus arpeggiated electric guitar and expressive singing melodic lead guitar solo, "
            "warm solemn vintage analog synth strings, deep steady pulsing melodic bassline, echoing late-80s drum machine snare with big hall reverb, "
            "nostalgic cassette-era wide atmospheric mix, bittersweet nocturnal rooftop stargazing mood"
        ),
        recommended_language="ru",
        bpm=96,
        duration_sec=220,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.2,
        tags=("рок-баллада", "ленинградский рок", "пост-панк", "звёзды", "ночь", "русский рок 80-х", "баритон", "чистый вокал"),
        sample_idea="Тихая ночь над спящим городом и далёкая звезда, зовущая в путь",
    ),
    # ==================== 2B. RUSSIAN CHANSON & YARD SONGS ====================
    MusicStylePreset(
        id="russian_chanson_urban_romance",
        name="🪗 Классический Русский Шансон (городской романс)",
        category="chanson",
        category_label="🪗 Шансон и Дворовая",
        description="Душевный городской романс 90-х: тёплый проникновенный баритон с лёгкой хрипотцой, выразительный баян, перебор нейлоновой гитары, мягкая скрипка и тёплый ресторанный саунд.",
        prompt=(
            "authentic 1990s Russian lyrical chanson and heartfelt urban tavern romance, strictly clean warm soulful rich baritone male vocals with subtle husky emotional warmth, expressive storytelling phrasing and crystal-clear Russian diction throughout, "
            "expressive melancholic Russian bayan accordion weaving lyrical counter-melodies and emotional solo, warm nylon-string classical acoustic guitar fingerpicking and steady rhythmic strumming, "
            "gentle weeping solo violin fills, round warm electric bass, soft brushed acoustic snare drums, cozy late-night warm analog studio stereo production, tender nostalgic Russian soul"
        ),
        recommended_language="ru",
        bpm=104,
        duration_sec=215,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.2,
        tags=("шансон", "городской романс", "баян", "аккордеон", "гитара", "душевный", "90-е", "баритон", "чистый вокал"),
        sample_idea="Осенний бульвар, старый вокзал, тёплая память о первой любви и родном городе",
    ),
    MusicStylePreset(
        id="russian_blatnyak_raspy",
        name="⛓️ Тюремный Шансон / Блатняк (хриплый надрыв)",
        category="chanson",
        category_label="🪗 Шансон и Дворовая",
        description="Энергичный уличный шансон конца 90-х – 2000-х: характерный хриплый надрывный мужской вокал, качающий ритм, певучая электрогитара с бендами, баян и клавишные акценты.",
        prompt=(
            "driving late-1990s and early-2000s Russian gritty street chanson blatnyak, raw raspy gravelly rough-edged hoarse male baritone vocals throughout with passionate streetwise emotional grit and crystal-clear Russian pronunciation, zero metal screaming, "
            "driving bouncy rhythmic disco-chanson drum beat and punchy melodic synth-pop bassline, prominent melancholic singing clean-crunch electric guitar solo with expressive bends, "
            "energetic Russian accordion bayan chords and vintage 90s keyboard brass and string stabs, punchy nostalgic late-90s Russian studio production, bittersweet road-and-freedom mood"
        ),
        recommended_language="ru",
        bpm=124,
        duration_sec=215,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.5,
        tags=("шансон", "блатняк", "хриплый вокал", "тюремный шансон", "гитара", "баян", "90-е", "дорога", "свобода"),
        sample_idea="Дальняя дорога домой сквозь северный ветер, верность друзьям и весна на свободе",
    ),
    MusicStylePreset(
        id="russian_yard_chanson_ballad",
        name="🍂 Душевный Дворовый Шансон (гитара и аккордеон)",
        category="chanson",
        category_label="🪗 Шансон и Дворовая",
        description="Искренняя неспешная дворовая песня: тёплый чуть хрипловатый доверительный баритон, классический гитарный перебор, протяжный баян, тихое пианино и осенняя лирика.",
        prompt=(
            "soulful slow Russian backyard chanson ballad, heartfelt slightly husky warm sincere male baritone vocals throughout with intimate conversational storytelling delivery and crystal-clear Russian articulation, "
            "prominent nylon-string and steel-string acoustic guitars playing classic Russian yard-song arpeggios and rhythmic strumming, soulful Russian bayan accordion long expressive chords and melancholic solo, "
            "warm clean bass guitar, gentle understated acoustic drum kit with soft ride cymbal, subtle warm piano accents, nostalgic autumn evening courtyard sincerity"
        ),
        recommended_language="ru",
        bpm=92,
        duration_sec=215,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("шансон", "дворовая", "гитара", "перебор", "баян", "аккордеон", "баллада", "лирика", "осень"),
        sample_idea="Старый двор с клёнами, скамейка под фонарём и песня про ушедшую юность",
    ),
    MusicStylePreset(
        id="modern_indie_rock",
        name="🎸 Альтернативный Инди-Рок",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Свежий энергичный инди-рок: строго чистый выразительный живой вокал, хрустящие гитарные риффы и мощный стадионный припев.",
        prompt=(
            "modern alternative indie rock anthem, strictly clean expressive energetic male vocals throughout with crisp diction and anthemic chorus lift, "
            "bright crunchy overdriven electric rhythm guitars and catchy jangly lead riff, punchy live acoustic drum kit with tight snare, "
            "driving melodic electric bass, dynamic verse-to-chorus buildup, clean modern studio rock production, youthful road-trip energy"
        ),
        recommended_language="auto",
        bpm=126,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("инди", "рок", "альтернатива", "драйв", "indie rock", "чистый вокал"),
        sample_idea="Спонтанное путешествие с друзьями на край света без обратного билета",
    ),
    MusicStylePreset(
        id="symphonic_power_metal",
        name="⚔️ Симфонический Метал",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Эпичный симфо-метал: строго чистый мощный оперный женский вокал, тяжёлые перегруженные гитары, двойная бочка, струнные и хор.",
        prompt=(
            "epic symphonic power metal, strictly clean soaring powerful operatic female soprano vocals throughout with dramatic vibrato, "
            "heavy crunchy distorted rhythm guitars and neoclassical shredding guitar solo, galloping thunderous double kick drums, "
            "grand cinematic orchestral strings, brass fanfare and majestic backing choir, polished arena metal production, heroic fantasy battlefield grandeur"
        ),
        recommended_language="auto",
        bpm=148,
        duration_sec=235,
        inference_steps=12,
        thinking=True,
        guidance_scale=8.5,
        tags=("метал", "симфо", "оркестр", "эпик", "женский вокал", "metal", "чистый вокал"),
        sample_idea="Последняя битва на вершине ледяной цитадели перед рассветом",
    ),
    MusicStylePreset(
        id="black_metal_growl",
        name="🖤 Black Metal (жёсткий гроул и шрайк)",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Бескомпромиссный яростный блэк-метал: постоянный жёсткий гроул и рваный шрайк от начала до конца, стена тремоло-гитар и ураганные бластбиты.",
        prompt=(
            "extreme raw blackened death metal, relentless harsh guttural death growl and demonic raspy shriek male vocals from start to finish, "
            "aggressive roaring extreme vocal delivery on every verse and chorus, wall of buzzsaw high-speed tremolo-picked distorted guitars, "
            "punishing fast blast beats and thunderous double kick drums, ferocious low bass rumble, raw cold grim frostbitten production, intense relentless dark fury"
        ),
        recommended_language="auto",
        bpm=174,
        duration_sec=220,
        inference_steps=12,
        thinking=False,
        guidance_scale=10.0,
        tags=("блэк метал", "black metal", "гроул", "гуттурал", "скрим", "агрессивный", "драйв", "бластбит", "метал"),
        sample_idea="Ледяная буря, чёрное пламя и неукротимая воля среди северных скал",
    ),
    MusicStylePreset(
        id="symphonic_black_metal",
        name="🔥 Симфо-Блэк Метал (гроул + мрачный хор)",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Агрессивный симфо-блэк: постоянный утробный гуттурал-гроул на фоне драматичных струнных, кафедрального органа, мрачного хора и бластбитов.",
        prompt=(
            "brutal driving symphonic black metal, constant ultra-low cavernous guttural death growl and demonic shriek male vocals throughout layered with dark ominous minor choir, "
            "razor-sharp wall of tremolo-picked distorted electric guitars, thunderous machine-gun double bass and furious blast beats, "
            "dramatic gothic orchestral strings and booming cathedral pipe organ, colossal dark ferocious extreme metal production"
        ),
        recommended_language="auto",
        bpm=162,
        duration_sec=230,
        inference_steps=12,
        thinking=False,
        guidance_scale=9.8,
        tags=("симфо блэк", "блэк метал", "гроул", "гуттурал", "хор", "орган", "агрессивный", "black metal", "метал"),
        sample_idea="Затмение над древней обсидиановой крепостью под грохот грозы",
    ),
    MusicStylePreset(
        id="melodic_death_groove",
        name="⚡ Death / Groove Metal (драйвовый гроул)",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Тяжёлый качающий дэт-грув метал: постоянный мощный рычащий гроул, сдвоенные гитарные риффы, брейкдауны и ураганный драйв.",
        prompt=(
            "crushing driving blackened death groove metal, constant powerful deep aggressive roaring guttural growl male vocals throughout, "
            "downtuned razor-tight palm-muted chugging guitar breakdowns and soaring dual-harmony distorted lead riffs, "
            "massive punchy distorted bass guitar, tight thunderous double kick drums and aggressive cymbal crashes, modern heavy high-adrenaline metal mix"
        ),
        recommended_language="auto",
        bpm=146,
        duration_sec=215,
        inference_steps=12,
        thinking=False,
        guidance_scale=9.5,
        tags=("мелодик дэт", "дэт метал", "гроул", "гуттурал", "метал", "драйв", "риффы", "агрессивный", "groove metal"),
        sample_idea="Прорыв сквозь бурю, адреналин и стальной ритм неудержимой силы",
    ),
    MusicStylePreset(
        id="gothic_metal_dark",
        name="🦇 Готический Метал (мрачный драматичный)",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Тяжёлый атмосферный готик-метал: строго чистый глубокий мрачный баритон, низко настроенные гитары, кафедральный орган и готический хор.",
        prompt=(
            "heavy atmospheric gothic metal, strictly clean deep resonant somber baritone male vocals throughout with tragic dramatic emotion and haunting ethereal backing choir, "
            "heavy downtuned chugging distorted rhythm guitars and weeping melancholic lead guitar, majestic cathedral pipe organ and dark cinematic synth strings, "
            "pounding heavy mid-tempo rock drums with deep resonant snare, lush dark cathedral reverb, tragic nocturnal gothic majesty"
        ),
        recommended_language="auto",
        bpm=118,
        duration_sec=225,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.5,
        tags=("готик метал", "готика", "метал", "орган", "баритон", "мрачный", "gothic metal", "чистый вокал"),
        sample_idea="Полночный собор под чёрным дождём, тени витражей и клятва в темноте",
    ),
    MusicStylePreset(
        id="love_metal_him",
        name="🥀 Love Metal / Готик-Рок в духе HIM",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Мелодичный тёмно-романтичный готик-метал в духе HIM: строго чистый глубокий бархатный бас-баритон с вибрато, цепляющий припев, драйвовые гитары и клавишные.",
        prompt=(
            "melodic dark romantic gothic love metal rock, strictly clean deeply resonant velvety low bass-baritone male vocals throughout with seductive emotional crooning vibrato and passionate high-note chorus lifts, "
            "heavy driving crunchy distorted electric guitars with catchy anthemic riff hooks, dark shimmering gothic piano and atmospheric keyboard leads, "
            "tight energetic punchy live rock drums and thick driving bass guitar, rich glossy Nordic rock production, bittersweet dark romantic passion"
        ),
        recommended_language="auto",
        bpm=126,
        duration_sec=220,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.5,
        tags=("him", "love metal", "готик рок", "готик метал", "бас вокал", "баритон", "мелодичный", "драйв", "романтика", "чистый вокал"),
        sample_idea="Тёмная страсть, чёрная роза в огне и клятва любви на краю ночи",
    ),
    MusicStylePreset(
        id="dark_bass_gothic_doom",
        name="🕯️ Deep Bass Gothic / Dark Metal (глубокий бас)",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Гипнотичный мелодичный дарк-дум в духе Type O Negative / 69 Eyes: строго чистый сверхглубокий бархатный басовый вокал, фузз-гитары и орган.",
        prompt=(
            "melodic dark gothic doom metal rock, strictly clean ultra-deep cavernous resonant bass-baritone male vocals throughout with slow hypnotic brooding velvet delivery, "
            "lush chorus-washed clean verses swelling into thick heavy fuzzy downtuned distorted guitar walls, brooding cathedral organ pads and mournful guitar leads, "
            "prominent rumbling distorted bass guitar, slow heavy steady crashing acoustic drums, drenched nocturnal reverb, autumn midnight melancholy"
        ),
        recommended_language="auto",
        bpm=104,
        duration_sec=225,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.5,
        tags=("глубокий бас", "басовый вокал", "готик метал", "дум", "дарк рок", "мелодичный", "type o negative", "gothic", "чистый вокал"),
        sample_idea="Осенняя полночь, шорох увядших листьев и голос из глубины теней",
    ),
    MusicStylePreset(
        id="grunge_90s",
        name="🔥 Гранж / Альтернатива 90-х",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Сырое гаражное звучание Сиэтла 90-х: тихий чистый куплет, взрывной фузз-припев, эмоциональный хриплый рок-вокал и живые барабаны.",
        prompt=(
            "raw 90s Seattle grunge alternative rock, raw raspy angsty passionate male rock vocals with clean gritty verses and strained emotional chorus shouts, "
            "dynamic quiet clean chorus-guitar verse exploding into massive Big-Muff fuzz distortion power chords, thick growling electric bass, "
            "loose punchy live-room acoustic drums with heavy crash cymbals, raw analog tape studio production, rebellious cathartic 90s energy"
        ),
        recommended_language="auto",
        bpm=112,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("гранж", "90s", "фузз", "хриплый вокал", "grunge", "rock"),
        sample_idea="Громкий протест против серой рутины в маленьком гараже",
    ),
    MusicStylePreset(
        id="acoustic_folk_rock",
        name="🏕️ Акустический Фолк-Рок / Баллада",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Тёплая душевная баллада: строго чистый тёплый мужской голос рассказчика, перебор акустической гитары, живая виолончель и мягкие щёточки.",
        prompt=(
            "warm intimate acoustic folk rock ballad, strictly clean warm natural storytelling male baritone vocals throughout with clear heartfelt diction, "
            "fingerpicked steel-string acoustic guitar and gentle strummed chords, expressive mournful acoustic cello and subtle mandolin fills, "
            "soft brushed acoustic snare drums and warm upright wooden bass, natural intimate wooden-room acoustics, sincere campfire nostalgia"
        ),
        recommended_language="auto",
        bpm=92,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("акустика", "фолк", "баллада", "гитара", "душевный", "folk", "чистый вокал"),
        sample_idea="Старая дорога домой через сосновый лес под звёздным небом",
    ),
    # ==================== 3. DUETS, CHOIRS & EXOTIC FUSIONS ====================
    MusicStylePreset(
        id="dual_male_growl_baritone",
        name="⚔️ Дуэт (2 мужских): Гроул + Чистый Баритон",
        category="duets",
        category_label="🎭 Дуэты, Хоры и Экзотика",
        description="Мощный контраст двух мужских голосов: агрессивный гроул в куплетах и брейкдаунах переплетается с глубоким чистым баритоном в припеве.",
        prompt=(
            "modern melodic gothic metalcore with dual male vocals, alternating brutal low harsh guttural death growl verses and soaring deeply resonant clean baritone male vocals on anthemic melodic choruses, "
            "two distinct male singers trading lines and harmonizing at the climax, heavy downtuned chugging distorted guitars and soaring harmonic lead guitar, "
            "pounding double kick drums, dark atmospheric synth layers, crushing modern high-clarity metal production, intense dramatic tension"
        ),
        recommended_language="auto",
        bpm=134,
        duration_sec=225,
        inference_steps=12,
        thinking=True,
        guidance_scale=9.0,
        tags=("дуэт", "два вокала", "два мужских", "гроул", "баритон", "металкор", "готик метал", "контраст"),
        sample_idea="Внутренний спор ярости и разума в разгар ночной бури",
    ),
    MusicStylePreset(
        id="dual_male_clean_rock",
        name="🎸 Дуэт (2 мужских): Баритон + Тенор (Рок-Баллада)",
        category="duets",
        category_label="🎭 Дуэты, Хоры и Экзотика",
        description="Два строго чистых мужских голоса: глубокий баритон и высокий эмоциональный тенор ведут диалог в куплетах и сливаются в мощной гармонии припева.",
        prompt=(
            "dramatic melodic rock ballad with dual clean male vocals, strictly clean deep velvety baritone male singer and bright expressive high tenor male singer trading verses and singing rich two-part vocal harmonies in the chorus, "
            "warm grand piano, soaring clean-to-overdriven electric guitars with emotional solo, lush orchestral strings, "
            "steady stadium acoustic rock drums and warm bass guitar, wide cinematic studio mix, brotherly dramatic heartfelt emotion"
        ),
        recommended_language="auto",
        bpm=102,
        duration_sec=220,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.5,
        tags=("дуэт", "два вокала", "два мужских", "баритон", "тенор", "рок", "баллада", "чистый вокал"),
        sample_idea="Два старых друга встречаются на перроне спустя десять лет",
    ),
    MusicStylePreset(
        id="dual_female_soprano_alto",
        name="👑 Дуэт (2 женских): Сопрано + Бархатный Альт",
        category="duets",
        category_label="🎭 Дуэты, Хоры и Экзотика",
        description="Два строго чистых женских голоса: кристальное оперное сопрано и тёплый дымчатый альт переплетаются поверх симфо-рока и струнных.",
        prompt=(
            "dramatic symphonic gothic rock featuring dual clean female vocals, strictly clean crystal operatic soprano female voice intertwined with warm smoky deep contralto female voice in call-and-response verses and lush two-part harmonies, "
            "crunchy melodic distorted electric guitars, sweeping orchestral violin and cello section, dramatic grand piano arpeggios, "
            "driving live rock drums, polished wide symphonic production, regal mystical bittersweet emotion"
        ),
        recommended_language="auto",
        bpm=118,
        duration_sec=220,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.5,
        tags=("дуэт", "два вокала", "два женских", "сопрано", "альт", "симфо рок", "чистый вокал"),
        sample_idea="Диалог Луны и Зари над спящим серебряным морем",
    ),
    MusicStylePreset(
        id="beauty_and_beast_gothic",
        name="🥀 Дуэт М+Ж: Гроул + Ангельское Сопрано (Gothic)",
        category="duets",
        category_label="🎭 Дуэты, Хоры и Экзотика",
        description="Классика готик-метала «Красавица и Чудовище»: ледяной мужской гроул в диалоге с чистым ангельским женским сопрано, орган и тяжёлые гитары.",
        prompt=(
            "classic beauty-and-the-beast atmospheric gothic doom metal duet, ferocious deep harsh guttural male death growl contrasting and intertwining with strictly clean angelic soaring operatic female soprano vocals, "
            "heavy downtuned chugging distorted rhythm guitars and sorrowful weeping lead guitar, majestic cathedral pipe organ, mournful solo violin and dark synth choir, "
            "heavy thunderous mid-tempo metal drums, dramatic gothic reverb, haunting tragic romantic tale"
        ),
        recommended_language="auto",
        bpm=114,
        duration_sec=230,
        inference_steps=12,
        thinking=True,
        guidance_scale=9.0,
        tags=("дуэт", "два вокала", "мужской и женский", "гроул", "сопрано", "готик метал", "красавица и чудовище"),
        sample_idea="Призрак старого замка и светлый голос, который не боится тьмы",
    ),
    MusicStylePreset(
        id="dual_mf_dark_synthpop",
        name="🌃 Дуэт М+Ж: Ночной Dark-Synthpop",
        category="duets",
        category_label="🎭 Дуэты, Хоры и Экзотика",
        description="Стильный ночной дуэт: строго чистый глубокий мужской баритон и нежный воздушный женский голос поверх пульсирующих аналоговых синтов.",
        prompt=(
            "cinematic nocturnal dark synthpop retrowave duet, strictly clean deep velvety male baritone vocals alternating with strictly clean airy dreamy female vocals and uniting in lush romantic chorus harmonies, "
            "pulsing analog Moog bassline, shimmering 80s Juno synth arpeggios and warm lush pads, subtle chorus electric guitar, "
            "crisp punchy gated-reverb electronic drums, polished wide neon stereo production, midnight lovers driving through rain"
        ),
        recommended_language="auto",
        bpm=116,
        duration_sec=210,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.5,
        tags=("дуэт", "два вокала", "мужской и женский", "синтпоп", "дарквейв", "ночь", "чистый вокал"),
        sample_idea="Два голоса по разные стороны ночного города под шум дождя",
    ),
    MusicStylePreset(
        id="gregorian_chant_metal",
        name="⛪ Грегорианский Хорал + Готик-Метал",
        category="duets",
        category_label="🎭 Дуэты, Хоры и Экзотика",
        description="Экзотический кроссовер: величественный монастырский грегорианский мужской хорал поверх тяжёлых готик-метал риффов, органа и колоколов.",
        prompt=(
            "epic medieval Gregorian chant gothic symphonic metal fusion, strictly clean solemn deep unison male monastery Gregorian choir chanting with vast stone-cathedral reverb, "
            "heavy downtuned chugging distorted metal guitars, booming cathedral pipe organ, tolling bronze church bells, "
            "thunderous taiko drums and heavy double-kick metal percussion, sweeping dark minor orchestral strings, sacred dark monumental atmosphere"
        ),
        recommended_language="auto",
        bpm=108,
        duration_sec=230,
        inference_steps=12,
        thinking=True,
        guidance_scale=9.0,
        tags=("грегорианский", "хорал", "хор", "экзотика", "готик метал", "орган", "колокола", "микс", "фьюжн"),
        sample_idea="Древний монастырь среди грозовых вершин, звон колоколов и каменный хорал",
    ),
    MusicStylePreset(
        id="gregorian_ambient_enigma",
        name="🕯️ Грегорианский Хорал + Мистический Ambient (Enigma)",
        category="duets",
        category_label="🎭 Дуэты, Хоры и Экзотика",
        description="Гипнотический нью-эйдж в духе Enigma: глубокий грегорианский хорал, дыхание флейты сякухати, мягкий даунтемпо-бит и соборное эхо.",
        prompt=(
            "mystical 90s new-age downtempo ambient electronic fusion, strictly clean reverent deep male Gregorian monastery chant choir with cavernous cathedral reverb and whispered ethereal female breath accents, "
            "haunting breathy shakuhachi bamboo flute melody, warm evolving lush analog synth pads, subtle cathedral church bells, "
            "hypnotic slow triphop downtempo breakbeat drums and deep warm sub bass pulse, meditative sacred sensual midnight atmosphere"
        ),
        recommended_language="auto",
        bpm=92,
        duration_sec=230,
        inference_steps=12,
        thinking=True,
        guidance_scale=8.5,
        tags=("грегорианский", "хорал", "enigma", "эмбиент", "флейта", "экзотика", "мистика", "хор"),
        sample_idea="Тайна древнего храма, свет свечей и тихое дыхание вечности",
    ),
    MusicStylePreset(
        id="childrens_choir_dark_rock",
        name="👻 Детский хор + Готический Кино-Рок (Тёмная сказка)",
        category="duets",
        category_label="🎭 Дуэты, Хоры и Экзотика",
        description="Мурашки по коже: чистый таинственный детский хор и музыкальная шкатулка, взрывающиеся тяжёлым готическим роком и оркестром.",
        prompt=(
            "dark fairy-tale cinematic gothic rock fusion, strictly clean haunting innocent unison children's choir vocals throughout with eerie crystalline innocence, "
            "delicate twinkling music box celesta and fragile piano intro exploding into crashing heavy distorted gothic rock guitars, "
            "sweeping dramatic minor orchestral strings and menacing brass swells, thunderous booming cinematic drums, Tim Burton meets gothic metal atmosphere"
        ),
        recommended_language="auto",
        bpm=112,
        duration_sec=225,
        inference_steps=12,
        thinking=True,
        guidance_scale=9.0,
        tags=("детский хор", "хор", "экзотика", "готика", "сказка", "кино", "рок", "шкатулка", "фьюжн"),
        sample_idea="Заброшенный кукольный театр в полночь, где оживают старые сказки",
    ),
    MusicStylePreset(
        id="folk_metal_throat_singing",
        name="🐺 Фолк-Метал + Горловое пение и Гусли (Pagan)",
        category="duets",
        category_label="🎭 Дуэты, Хоры и Экзотика",
        description="Мощная языческая экзотика: глубокое горловое пение, яростный боевой хор викингов и гроул, галопирующие метал-риффы, гусли, тагельхарпа и боевые барабаны.",
        prompt=(
            "epic pagan folk metal fusion, deep resonant Tuvan throat singing drones combined with fierce aggressive Viking war growls and booming male warrior gang choir chants, "
            "heavy galloping distorted metal guitars, bowed tagelharpa and hurdy-gurdy drone, plucked Slavic gusli and wild wooden folk flute melody, "
            "massive tribal war drums and double-kick metal percussion, raw ancient northern ritual battlefield power"
        ),
        recommended_language="auto",
        bpm=136,
        duration_sec=230,
        inference_steps=12,
        thinking=True,
        guidance_scale=9.0,
        tags=("горловое пение", "фолк метал", "гусли", "викинги", "хор", "гроул", "экзотика", "фьюжн", "pagan"),
        sample_idea="Поход древних воинов сквозь северную тайгу под бой шаманских бубнов",
    ),
    MusicStylePreset(
        id="cyber_opera_industrial",
        name="🤖 Кибер-Опера + Industrial Metal (Кроссовер)",
        category="duets",
        category_label="🎭 Дуэты, Хоры и Экзотика",
        description="Взрывной кроссовер жанров: драматичное оперное сопрано + роботизированный вокодер поверх маршевых индастриал-метал риффов и кислотных синтов.",
        prompt=(
            "futuristic cyber-opera industrial metal genre fusion, dramatic soaring clean operatic female soprano vocals contrasting with cold distorted robotic vocoder spoken-sung male lines, "
            "crushing Rammstein-style palm-muted industrial metal guitar chugs, screaming acid cyberpunk lead synths and deep sub bass drops, "
            "stomp-heavy pounding mechanical four-on-the-floor drums, dramatic orchestral stabs, sleek aggressive dystopian future arena sound"
        ),
        recommended_language="auto",
        bpm=128,
        duration_sec=220,
        inference_steps=12,
        thinking=True,
        guidance_scale=9.0,
        tags=("опера", "индастриал", "киберпанк", "метал", "вокодер", "смесь жанров", "кроссовер", "экзотика"),
        sample_idea="Ария искусственного разума посреди горящего неонового театра будущего",
    ),
    MusicStylePreset(
        id="balkan_brass_folk_punk",
        name="🎺 Балканский Фолк-Панк + Духовой Оркестр",
        category="duets",
        category_label="🎭 Дуэты, Хоры и Экзотика",
        description="Ураганный драйвовый фьюжн: лихие балканские трубы, туба и аккордеон поверх скоростных панк-гитар, хриплого вокала и залихватского мужского хора.",
        prompt=(
            "wild driving Balkan gypsy brass folk-punk metal fusion, energetic raspy theatrical male lead vocals joined by rowdy shouting male gang chorus on choruses, "
            "blazing fast Balkan trumpet and brass horn section melodies, bouncing tuba bassline, frantic virtuoso accordion and fiddle violin, "
            "crunchy high-speed punk distorted electric guitars, furious polka-punk acoustic drums, festive chaotic tavern party overdrive"
        ),
        recommended_language="auto",
        bpm=154,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.5,
        tags=("балканский", "духовые", "панк", "фолк", "аккордеон", "драйв", "хор", "экзотика", "фьюжн"),
        sample_idea="Безумный ночной карнавал с оркестром на узких улочках старого южного города",
    ),
    # ==================== 4. POP, HIP-HOP & R&B ====================
    MusicStylePreset(
        id="melodic_cloud_rap",
        name="☁️ Лиричный Cloud Rap / Melodic Trap",
        category="urban",
        category_label="🎤 Поп, Рэп и R&B",
        description="Атмосферный трэп: чистый плавный мелодичный речитатив и пение, глубокий 808 саб-бас, хлёсткие хай-хэты и ночное пианино.",
        prompt=(
            "atmospheric melodic cloud rap trap, strictly clean smooth emotional male melodic rap-singing vocals throughout with subtle modern pitch polish and airy delay, "
            "deep gliding 808 sub bass, crisp rapid trap hi-hat rolls and snappy clap snare, "
            "dreamy reverberant melancholic electric piano chords and soft atmospheric ambient synth pads, clean modern hip-hop mix, late-night city balcony mood"
        ),
        recommended_language="auto",
        bpm=136,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("рэп", "трэп", "клауд", "808", "хип-хоп", "trap", "rap"),
        sample_idea="Размышления о пути наверх глядя на огни ночного города с балкона",
    ),
    MusicStylePreset(
        id="boombap_90s",
        name="📻 Олдскул Boom Bap (90-е)",
        category="urban",
        category_label="🎤 Поп, Рэп и R&B",
        description="Классический качающий хип-хоп 90-х: чёткий уверенный мужской речитатив, виниловый треск, джазовое пианино и жирный брейкбит.",
        prompt=(
            "classic 90s East Coast boom bap hip hop, confident crisp rhythmic dry male rap vocals throughout with tight lyrical flow and clear pronunciation, "
            "chopped warm dusty jazz piano loop with subtle vinyl crackle and brass stab samples, "
            "heavy swinging MPC-style acoustic kick and crisp snare drum break, warm plucked upright jazz bassline, authentic golden-era underground hip-hop mix"
        ),
        recommended_language="auto",
        bpm=92,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("бумбэп", "олдскул", "хип-хоп", "джаз", "винил", "boombap"),
        sample_idea="Истории дворов, кассетный плеер и ритм большого города",
    ),
    MusicStylePreset(
        id="dark_rnb_neosoul",
        name="🍷 Ночной Dark R&B / Neo-Soul",
        category="urban",
        category_label="🎤 Поп, Рэп и R&B",
        description="Чувственный бархатный R&B: строго чистый душевный женский вокал с мелизмами, электропиано Rhodes, глубокий саб-бас и интимный грув.",
        prompt=(
            "smooth intimate dark R&B neo-soul, strictly clean velvety soulful female vocals throughout with delicate vocal runs and lush soft backing harmonies, "
            "warm lush Fender Rhodes electric piano chords, subtle muted jazz electric guitar licks, "
            "deep warm round sub bass, laid-back pocket rimshot and soft kick drum groove, silky studio warmth, candlelit midnight rain lounge atmosphere"
        ),
        recommended_language="auto",
        bpm=84,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("rnb", "соул", "женский вокал", "ночь", "rhodes", "neosoul", "чистый вокал"),
        sample_idea="Тихий разговор при свечах после долгого дня под шум дождя",
    ),
    MusicStylePreset(
        id="modern_electropop",
        name="💫 Современный Electropop / Dance-Pop",
        category="urban",
        category_label="🎤 Поп, Рэп и R&B",
        description="Глянцевый радийный поп: строго чистый яркий харизматичный женский вокал, цепляющий синт-хук, упругий клубный бас и плотный бит.",
        prompt=(
            "modern glossy radio electropop dance-pop, strictly clean bright charismatic female pop vocals throughout with crisp studio diction and catchy layered chorus harmonies, "
            "sparkling bright lead synth hook and shimmering arpeggios, bouncy sidechained electro bass, "
            "punchy four-on-the-floor dance kick and crisp claps, polished crystal-clear commercial pop mastering, vibrant summer rooftop euphoria"
        ),
        recommended_language="auto",
        bpm=122,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("поп", "электропоп", "танцевальный", "хит", "pop", "чистый вокал"),
        sample_idea="Яркая летняя вечеринка на крыше и чувство полной свободы",
    ),
    MusicStylePreset(
        id="bedroom_indie_pop",
        name="🎧 Уютный Bedroom / Lo-Fi Indie Pop",
        category="urban",
        category_label="🎤 Поп, Рэп и R&B",
        description="Мягкий интимный инди-поп: строго чистый тихий тёплый вокал, звенящая гитара, винтажные клавиши и солнечная уютная ностальгия.",
        prompt=(
            "cozy warm bedroom lo-fi indie pop, strictly clean soft intimate close-mic vocals throughout with gentle relaxed phrasing, "
            "warm jangly chorus clean electric guitar chords, wobbly vintage tape-saturated synth keys, "
            "round groovy melodic bass guitar, soft tight indie drum kit, nostalgic sun-drenched analog bedroom recording charm"
        ),
        recommended_language="auto",
        bpm=104,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("инди-поп", "уютный", "мягкий", "лоуфай", "bedroom pop", "чистый вокал"),
        sample_idea="Воскресное утро, горячий кофе и солнечные блики на стене",
    ),
    # ==================== 5. ELECTRONIC & CLUB ====================
    MusicStylePreset(
        id="liquid_dnb",
        name="🌊 Liquid Drum & Bass",
        category="electronic",
        category_label="🎧 Электроника и Клуб",
        description="Атмосферный скоростной D&B (174 BPM): строго чистый парящий женский вокал, стремительный брейкбит, эмоциональное пианино и глубокий риз-бас.",
        prompt=(
            "atmospheric uplifting liquid drum and bass, strictly clean soaring airy angelic female vocals throughout with lush shimmering reverb, "
            "fast rolling crisp breakbeat drums with tight snare and shuffling hi-hats, deep warm gliding Reese sub bass, "
            "emotional bright grand piano chords and expansive atmospheric synth pads, crystal-clear modern UK D&B mix, euphoric sunrise flight"
        ),
        recommended_language="auto",
        bpm=174,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("dnb", "драм-н-бэйс", "быстрый", "атмосферный", "liquid", "чистый вокал"),
        sample_idea="Полёт над ночными облаками навстречу первому лучу рассвета",
    ),
    MusicStylePreset(
        id="drift_phonk",
        name="🚗 Drift Phonk / Memphis Cowbell",
        category="electronic",
        category_label="🎧 Электроника и Клуб",
        description="Жёсткий качающий фонк (инструментал): фирменная мелодия 808 ковбелла, перегруженный саб-бас и хлёсткий уличный трэп-бит.",
        prompt=(
            "aggressive Brazilian and Memphis drift phonk, strictly instrumental beat with zero lead singing, "
            "iconic distorted 808 cowbell lead melody, heavily clipped saturating 808 sub bass, "
            "punchy hard-hitting trap drums and crisp metallic hi-hats, dark underground phonk tape saturation, high-octane midnight street racing drive"
        ),
        recommended_language="instrumental",
        bpm=130,
        duration_sec=185,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.5,
        tags=("фонк", "ковбелл", "бас", "дрифт", "phonk", "инструментал"),
        sample_idea="Ночной дрифт по пустой многоуровневой парковке",
    ),
    MusicStylePreset(
        id="melodic_deep_house",
        name="🪩 Melodic Deep House / Organic",
        category="electronic",
        category_label="🎧 Электроника и Клуб",
        description="Гипнотический мелодичный хаус: мягкий чистый воздушный вокал, тёплые аналоговые плаки, глубокий кик и клубная атмосфера заката.",
        prompt=(
            "organic melodic deep house, strictly clean soft atmospheric breathy vocals with tasteful vocal reverb and zero shouting, "
            "hypnotic warm analog pluck synths and evolving melancholic chord progressions, deep warm pulsing sub-bassline, "
            "crisp four-on-the-floor house kick, organic shaker and rim percussion, refined Ibiza sunset rooftop club mix"
        ),
        recommended_language="auto",
        bpm=122,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("хаус", "клуб", "дип-хаус", "электроника", "house", "чистый вокал"),
        sample_idea="Музыка заката на морском побережье под звёздным небом",
    ),
    MusicStylePreset(
        id="uk_garage_2step",
        name="⚡ UK Garage / 2-Step Future",
        category="electronic",
        category_label="🎧 Электроника и Клуб",
        description="Прыгающий британский 2-step грув: чистый соул-вокал, синкопированный бит, упругий органный бас и свежий ночной вайб Лондона.",
        prompt=(
            "modern UK garage 2-step future garage, strictly clean soulful agile vocals with rhythmic UKG cadence and lush vocal harmonies, "
            "shuffled syncopated 2-step crispy snare and skipping hi-hat drums, bouncy warm organ-style bassline and deep sub hits, "
            "lush electric piano stabs and glossy synth chords, tight crisp London night club production"
        ),
        recommended_language="auto",
        bpm=132,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("гэрэдж", "ukg", "грув", "бит", "2-step", "чистый вокал"),
        sample_idea="Ритм ночного Лондона и огни мокрого асфальта",
    ),
    MusicStylePreset(
        id="ambient_downtempo",
        name="🌌 Космический Ambient / Downtempo",
        category="electronic",
        category_label="🎧 Электроника и Клуб",
        description="Расслабляющий строго инструментальный космический саундскейп (0% вокала) с глубокими эволюционирующими падами и мягким пульсом.",
        prompt=(
            "cinematic deep space ambient downtempo, strictly instrumental only with zero vocals and no singing, "
            "lush slowly evolving warm analog synth pads and granular shimmer textures, delicate echoing crystalline arpeggios, "
            "gentle deep sub-bass heartbeat pulse and ultra-soft minimal percussion, huge cosmic reverb, tranquil weightless nebula atmosphere"
        ),
        recommended_language="instrumental",
        bpm=78,
        duration_sec=235,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("эмбиент", "космос", "релакс", "сон", "инструментал", "ambient", "без вокала"),
        sample_idea="Дрейф космического корабля мимо далёких туманностей",
    ),
    # ==================== 6. CINEMATIC, GAMES & LO-FI ====================
    MusicStylePreset(
        id="epic_orchestral_ost",
        name="🎬 Эпический Оркестровый OST",
        category="cinematic",
        category_label="🎻 Кино, Игры и Lo-Fi",
        description="Голливудский масштаб (инструментал): живой симфонический оркестр, валторны, тайко-барабаны, бессловесный хор и мощная кульминация.",
        prompt=(
            "epic Hollywood cinematic orchestral film score, strictly instrumental soundtrack with no solo lyrics and dramatic wordless epic choir swells, "
            "sweeping lush symphony string section with urgent spiccato ostinato, heroic blazing French horns and low brass trombones, "
            "booming taiko war drums and orchestral timpani, soaring emotional crescendo, wide IMAX concert-hall orchestral production"
        ),
        recommended_language="instrumental",
        bpm=110,
        duration_sec=235,
        inference_steps=12,
        thinking=True,
        guidance_scale=8.5,
        tags=("оркестр", "кино", "эпик", "саундтрек", "ost", "инструментал"),
        sample_idea="Пробуждение древней цивилизации и выход флота в открытый океан",
    ),
    MusicStylePreset(
        id="dark_fantasy_folk",
        name="🐺 Тёмное Фэнтези (RPG / Witcher vibe)",
        category="cinematic",
        category_label="🎻 Кино, Игры и Lo-Fi",
        description="Средневековый славянский фолк-боевик: пронзительный народный женский вокал, яростная скрипка, лютня, колёсная лира и боевые барабаны.",
        prompt=(
            "dark Slavic medieval fantasy RPG battle soundtrack, fierce authentic traditional Eastern European folk female vocals with raw mystical chanting power, "
            "furious virtuosic folk fiddle violin melody, resonant plucked lute and buzzing hurdy-gurdy drone, "
            "driving tribal frame war drums and deep percussive stomps, raw acoustic tavern-to-battlefield energy"
        ),
        recommended_language="auto",
        bpm=128,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.5,
        tags=("фэнтези", "ведьмак", "фолк", "скрипка", "рпг", "игры", "fantasy"),
        sample_idea="Охота на чудовище в туманной чаще у старых руин",
    ),
    MusicStylePreset(
        id="scifi_blade_runner",
        name="🛸 Sci-Fi Нуар (Blade Runner vibe)",
        category="cinematic",
        category_label="🎻 Кино, Игры и Lo-Fi",
        description="Строго инструментальный кибер-нуар (0% вокала): гигантские медные синты CS-80, бесконечная реверберация и меланхолия будущего.",
        prompt=(
            "sci-fi noir cinematic film score, strictly instrumental only with zero vocals and no singing, "
            "massive expressive analog Yamaha CS-80 brass synth swells and mournful lonely synth lead melody, "
            "deep cavernous Lexicon hall reverb, subtle distant rain ambiance and deep slow sub bass drones, slow majestic melancholic cyberpunk future"
        ),
        recommended_language="instrumental",
        bpm=72,
        duration_sec=235,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.5,
        tags=("сайфай", "нуар", "синт", "кино", "blade runner", "инструментал", "без вокала"),
        sample_idea="Полёт спидера сквозь дождливый смог мегаполиса 2099 года",
    ),
    MusicStylePreset(
        id="lofi_study_beats",
        name="☕ Lo-Fi Hip-Hop (для работы и кодинга)",
        category="cinematic",
        category_label="🎻 Кино, Игры и Lo-Fi",
        description="Уютный строго инструментальный Lo-Fi бит (0% вокала): тёплое джазовое пианино, мягкий виниловый треск и спокойный грув.",
        prompt=(
            "cozy lo-fi hip hop study beats, strictly instrumental only with zero vocals and no speech, "
            "warm muted jazzy Rhodes electric piano seventh chords and gentle soft clean guitar plucks, "
            "subtle dusty vinyl record crackle, relaxed swung soft boom-bap drums and mellow round bass, warm analog low-pass filter, rainy midnight cafe focus"
        ),
        recommended_language="instrumental",
        bpm=80,
        duration_sec=235,
        inference_steps=8,
        thinking=True,
        guidance_scale=8.0,
        tags=("лоуфай", "учёба", "работа", "кодинг", "кофе", "lofi", "инструментал", "без вокала"),
        sample_idea="Уютный вечер за ноутбуком под тихий дождь за окном",
    ),
    MusicStylePreset(
        id="neoclassical_piano",
        name="🎹 Неоклассика: Фортепиано и Струнные",
        category="cinematic",
        category_label="🎻 Кино, Игры и Lo-Fi",
        description="Трогательная строго инструментальная камерная неоклассика (0% вокала): живой войлочный рояль, выразительная виолончель и скрипки.",
        prompt=(
            "emotional intimate neoclassical chamber composition, strictly instrumental only with zero vocals and no singing, "
            "expressive close-mic solo felt grand piano with delicate hammer texture, warm swelling solo cello and tender violin string ensemble, "
            "natural concert-room acoustics, deeply bittersweet fragile cinematic beauty"
        ),
        recommended_language="instrumental",
        bpm=76,
        duration_sec=235,
        inference_steps=12,
        thinking=True,
        guidance_scale=8.5,
        tags=("пианино", "рояль", "неоклассика", "струнные", "грустный", "piano", "инструментал", "без вокала"),
        sample_idea="Осенний вальс воспоминаний на старом рояле",
    ),
    # ==================== 7. FUSION & CREATIVE COMBINATIONS ====================
    MusicStylePreset(
        id="slavic_folk_cyber",
        name="⚡ Фьюжн: Славянский Фолк + Кибер-Электро",
        category="fusion",
        category_label="🌍 Фьюжн и Комбинации",
        description="Яркий кроссовер: чистый сильный народный женский вокал, гусли и балалайка поверх жирного современного электронного баса и клубного бита.",
        prompt=(
            "modern Slavic folk electronic cyber-folk fusion, strictly clean powerful resonant traditional Russian folk female vocals throughout with rich ethnic ornaments, "
            "plucked acoustic gusli harp and rhythmic balalaika motifs blended seamlessly with heavy pulsing modern synth bass and shimmering futuristic arpeggios, "
            "punchy modern electronic club drums, wide crisp festival production, ancient legend meets neon future"
        ),
        recommended_language="ru",
        bpm=126,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.5,
        tags=("фолк", "электро", "славянский", "фьюжн", "микс", "киберфолк", "чистый вокал"),
        sample_idea="Танец огней в ночном лесу, где древние легенды встречают будущее",
    ),
    MusicStylePreset(
        id="jazzhop_sax",
        name="🎷 Jazz-Hop / Nu-Jazz с саксофоном",
        category="fusion",
        category_label="🌍 Фьюжн и Комбинации",
        description="Стильный строго инструментальный микс (0% вокала) ночного джаза и хип-хопа: бархатный тенор-саксофон, Rhodes, контрабас и мягкий грув.",
        prompt=(
            "smooth smoky nu-jazz jazz-hop fusion, strictly instrumental only with zero vocals and no singing, "
            "expressive warm velvety tenor saxophone lead solo, lush Fender Rhodes jazz chords, "
            "deep walking acoustic upright bass, crisp laid-back head-nodding hip-hop drum groove with light brushed ride cymbal, intimate midnight jazz club atmosphere"
        ),
        recommended_language="instrumental",
        bpm=94,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("джаз", "саксофон", "хип-хоп", "лаунж", "фьюжн", "jazz", "инструментал", "без вокала"),
        sample_idea="Полуночный джаз-клуб в переулке старого города",
    ),
    MusicStylePreset(
        id="midnight_blues_rock",
        name="🥃 Блюз-Рок в полуночном баре",
        category="fusion",
        category_label="🌍 Фьюжн и Комбинации",
        description="Сочный тягучий блюз-рок 6/8: душевный хрипловатый мужской вокал, ламповая электрогитара с бендами и тёплый орган Хаммонд.",
        prompt=(
            "smoky slow 6/8 midnight blues rock, soulful gravelly expressive male blues vocals throughout with raw heartfelt grit, "
            "juicy tube-amp overdriven electric blues guitar with weeping bends and expressive solo, swirling warm Hammond B3 organ chords, "
            "deep warm round bass guitar, slow heavy pocket shuffle acoustic drums, authentic warm vintage analog bar-room production"
        ),
        recommended_language="auto",
        bpm=78,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("блюз", "рок", "гитара", "орган", "бар", "blues"),
        sample_idea="Долгая дорога, старый блюз в придорожном баре и дождь за стеклом",
    ),
    MusicStylePreset(
        id="bossa_nova_acoustic",
        name="🌴 Bossa Nova / Тёплый Бразильский Джаз",
        category="fusion",
        category_label="🌍 Фьюжн и Комбинации",
        description="Солнечная босса-нова: строго чистый мягкий интимный вокал, нейлоновая гитара, контрабас, щёточки и тёплый морской бриз.",
        prompt=(
            "warm acoustic Brazilian bossa nova jazz, strictly clean soft breezy intimate whispering-smooth vocals throughout with effortless elegance, "
            "syncopated fingerstyle nylon-string classical guitar chords, gentle soft acoustic flute accents, "
            "warm mellow acoustic upright bass, subtle shaker and soft brushed snare drums, sunlit clean acoustic studio warmth, Rio seaside afternoon"
        ),
        recommended_language="auto",
        bpm=112,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("босса-нова", "джаз", "гитара", "лето", "солнечный", "bossa", "чистый вокал"),
        sample_idea="Тёплый морской бриз, чашка кофе и неспешная прогулка по набережной",
    ),
    MusicStylePreset(
        id="synthwave_classical_fusion",
        name="🎻 Нео-Синтвейв + Скрипка (Cyber Baroque)",
        category="fusion",
        category_label="🌍 Фьюжн и Комбинации",
        description="Эффектный строго инструментальный кроссовер (0% вокала): виртуозная электроскрипка и клавесин поверх мощного ретровейв-бита.",
        prompt=(
            "dramatic cyber-baroque synthwave classical crossover fusion, strictly instrumental only with zero vocals and no singing, "
            "virtuosic passionate dramatic solo electric violin and crisp harpsichord baroque arpeggios blended with pulsing analog synthwave bass, "
            "orchestral string swells and punchy modern gated-reverb electronic drums, glossy wide cinematic futuristic masquerade atmosphere"
        ),
        recommended_language="instrumental",
        bpm=124,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.5,
        tags=("скрипка", "синтвейв", "классика", "барокко", "фьюжн", "микс", "инструментал", "без вокала"),
        sample_idea="Бал-маскарад в хрустальном небоскрёбе будущего",
    ),
    MusicStylePreset(
        id="reggae_dub_chill",
        name="🌿 Reggae Dub / Солнечный Чилл",
        category="fusion",
        category_label="🌍 Фьюжн и Комбинации",
        description="Тёплый качающий даб-регги: строго чистый расслабленный тёплый мужской вокал, гитара на слабую долю, глубокий бас и пружинный реверб.",
        prompt=(
            "laid-back warm roots reggae dub, strictly clean relaxed warm melodic male vocals throughout with authentic dub tape-delay echoes, "
            "crisp offbeat skank clean electric guitar and bubbling Hammond organ chops, deep round heavy melodic dub bassline, "
            "one-drop acoustic reggae drums with spring reverb snare splashes, warm analog Kingston studio sunshine chill"
        ),
        recommended_language="auto",
        bpm=86,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.0,
        tags=("регги", "даб", "чилл", "лето", "бас", "reggae", "dub", "чистый вокал"),
        sample_idea="Спокойный день на берегу тёплого моря без спешки и тревог",
    ),
    MusicStylePreset(
        id="jrock_anime_op",
        name="🎌 J-Rock / Энергичный Аниме Опенинг",
        category="fusion",
        category_label="🌍 Фьюжн и Комбинации",
        description="Скоростной драйвовый J-Rock: строго чистый мощный эмоциональный вокал, виртуозные гитары, стремительное пианино и взрывной припев.",
        prompt=(
            "high-energy modern Japanese J-Rock anime opening anthem, strictly clean passionate soaring expressive high vocals throughout with crisp articulation, "
            "fast intricate bright overdriven electric guitars with blazing melodic lead solo, urgent dramatic piano arpeggios and sweeping string accents, "
            "hyper-energetic tight double-time rock drums and agile slap-picked bass guitar, glossy punchy Tokyo studio mix, heroic exhilarating drive"
        ),
        recommended_language="auto",
        bpm=168,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        guidance_scale=8.5,
        tags=("аниме", "jrock", "японский рок", "драйв", "опенинг", "быстрый", "чистый вокал"),
        sample_idea="Рывок навстречу судьбе над крышами сияющего Токио",
    ),
)


def list_music_styles(category: str | None = None, query: str | None = None) -> list[dict[str, Any]]:
    """Return filtered style presets as JSON-serializable dicts."""
    cat = (category or "all").strip().lower()
    q = (query or "").strip().lower()
    result: list[dict[str, Any]] = []
    for preset in MUSIC_STYLE_LIBRARY:
        if cat and cat != "all" and preset.category != cat:
            continue
        if q:
            haystack = " ".join(
                [preset.name, preset.description, preset.prompt, *preset.tags]
            ).lower()
            if q not in haystack:
                continue
        result.append(preset.to_dict())
    return result


def list_style_categories() -> list[dict[str, str]]:
    return [{"id": cid, "label": label} for cid, label in STYLE_CATEGORIES]


CATEGORY_LABEL_MAP: dict[str, str] = {cid: label for cid, label in STYLE_CATEGORIES if cid != "all"}
_BUILTIN_STYLE_MAP: dict[str, MusicStylePreset] = {p.id: p for p in MUSIC_STYLE_LIBRARY}


def _normalize_style_fields(
    raw: dict[str, Any], *, fallback: dict[str, Any] | None = None
) -> dict[str, Any]:
    base = fallback or {}

    def _pick_str(key: str, default: str = "") -> str:
        val = raw.get(key)
        if val is None:
            return str(base.get(key, default))
        return str(val).strip()

    name = _pick_str("name") or str(base.get("name") or "Новый стиль")
    cat = _pick_str("category", str(base.get("category") or "fusion")).lower()
    if cat not in CATEGORY_LABEL_MAP:
        cat = "fusion"
    prompt = _pick_str("prompt") or str(base.get("prompt") or "")

    raw_bpm = raw.get("bpm", base.get("bpm", 120))
    try:
        bpm = max(30, min(300, int(raw_bpm)))
    except Exception:
        bpm = 120

    raw_dur = raw.get("duration_sec", base.get("duration_sec", 205))
    try:
        duration_sec = max(10, min(240, int(float(raw_dur))))
    except Exception:
        duration_sec = 205

    raw_steps = raw.get("inference_steps", base.get("inference_steps", 10))
    try:
        inference_steps = max(4, min(50, int(raw_steps)))
    except Exception:
        inference_steps = 10

    raw_guid = raw.get("guidance_scale", base.get("guidance_scale", 8.0))
    try:
        guidance_scale = round(max(1.0, min(15.0, float(raw_guid))), 2)
    except Exception:
        guidance_scale = 8.0

    raw_tags = raw.get("tags", base.get("tags", []))
    if isinstance(raw_tags, str):
        tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
    elif isinstance(raw_tags, list):
        tags = [str(t).strip() for t in raw_tags if str(t).strip()]
    else:
        tags = []

    raw_thinking = raw.get("thinking", base.get("thinking", True))
    rec_lang = _pick_str("recommended_language", str(base.get("recommended_language") or "auto"))
    if not rec_lang:
        rec_lang = "auto"

    return {
        "name": name,
        "category": cat,
        "category_label": CATEGORY_LABEL_MAP[cat],
        "description": _pick_str("description"),
        "prompt": prompt,
        "recommended_language": rec_lang.lower(),
        "bpm": bpm,
        "duration_sec": duration_sec,
        "inference_steps": inference_steps,
        "guidance_scale": guidance_scale,
        "thinking": bool(raw_thinking),
        "tags": tags,
        "sample_idea": _pick_str("sample_idea"),
        "sample_title": _pick_str("sample_title"),
        "sample_lyrics": str(
            raw.get("sample_lyrics") if raw.get("sample_lyrics") is not None
            else base.get("sample_lyrics", "")
        ),
    }


class MusicStyleStore:
    """Stores custom user music styles & edits to built-in templates in `data/`."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.data_dir / "custom_styles.json"

    def _read(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"overrides": {}, "custom": []}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return {"overrides": {}, "custom": []}
            overrides = raw.get("overrides")
            custom = raw.get("custom")
            return {
                "overrides": overrides if isinstance(overrides, dict) else {},
                "custom": [x for x in custom if isinstance(x, dict)]
                if isinstance(custom, list)
                else [],
            }
        except Exception:
            return {"overrides": {}, "custom": []}

    def _write(self, data: dict[str, Any]) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def list_styles(
        self, category: str | None = None, query: str | None = None
    ) -> list[dict[str, Any]]:
        store = self._read()
        overrides: dict[str, Any] = store["overrides"]
        custom_items: list[dict[str, Any]] = store["custom"]

        merged: list[dict[str, Any]] = []
        for c in custom_items:
            cid = str(c.get("id") or "")
            if not cid:
                continue
            item = {"id": cid, **_normalize_style_fields(c)}
            item["is_custom"] = True
            item["is_modified"] = False
            merged.append(item)

        for preset in MUSIC_STYLE_LIBRARY:
            base = preset.to_dict()
            if preset.id in overrides and isinstance(overrides[preset.id], dict):
                item = {
                    "id": preset.id,
                    **_normalize_style_fields(overrides[preset.id], fallback=base),
                }
                item["is_custom"] = False
                item["is_modified"] = True
            else:
                item = {**base, "is_custom": False, "is_modified": False}
            merged.append(item)

        cat = (category or "all").strip().lower()
        q = (query or "").strip().lower()
        result: list[dict[str, Any]] = []
        for item in merged:
            if cat == "custom":
                if not item["is_custom"] and not item["is_modified"]:
                    continue
            elif cat and cat != "all" and item["category"] != cat:
                continue
            if q:
                haystack = " ".join(
                    [
                        item["name"],
                        item["description"],
                        item["prompt"],
                        item.get("sample_title", ""),
                        item.get("sample_idea", ""),
                        *item.get("tags", []),
                    ]
                ).lower()
                if q not in haystack:
                    continue
            result.append(item)
        return result

    def get_style(self, style_id: str) -> dict[str, Any] | None:
        return next((s for s in self.list_styles() if s["id"] == style_id), None)

    def create_style(self, data: dict[str, Any]) -> dict[str, Any]:
        store = self._read()
        new_id = f"custom_{uuid.uuid4().hex[:8]}"
        entry = {"id": new_id, **_normalize_style_fields(data)}
        store["custom"].insert(0, entry)
        self._write(store)
        return {**entry, "is_custom": True, "is_modified": False}

    def update_style(self, style_id: str, data: dict[str, Any]) -> dict[str, Any] | None:
        store = self._read()
        for idx, cur in enumerate(store["custom"]):
            if cur.get("id") == style_id:
                updated = {"id": style_id, **_normalize_style_fields(data, fallback=cur)}
                store["custom"][idx] = updated
                self._write(store)
                return {**updated, "is_custom": True, "is_modified": False}

        builtin = _BUILTIN_STYLE_MAP.get(style_id)
        if builtin is not None:
            base = builtin.to_dict()
            updated = {"id": style_id, **_normalize_style_fields(data, fallback=base)}
            store["overrides"][style_id] = updated
            self._write(store)
            return {**updated, "is_custom": False, "is_modified": True}

        return None

    def delete_or_reset_style(
        self, style_id: str
    ) -> tuple[str, dict[str, Any] | None] | None:
        store = self._read()
        kept = [c for c in store["custom"] if c.get("id") != style_id]
        if len(kept) != len(store["custom"]):
            store["custom"] = kept
            self._write(store)
            return ("deleted", None)

        if style_id in store["overrides"]:
            store["overrides"].pop(style_id, None)
            self._write(store)
            builtin = _BUILTIN_STYLE_MAP.get(style_id)
            restored = (
                {**builtin.to_dict(), "is_custom": False, "is_modified": False}
                if builtin
                else None
            )
            return ("reset", restored)

        return None
