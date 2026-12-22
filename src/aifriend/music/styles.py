"""Curated Music Style & Genre Combination Library tuned for ACE-Step 1.5 Turbo."""
# ruff: noqa: E501

from __future__ import annotations

from dataclasses import asdict, dataclass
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
        description="Меланхоличный ночной драйв: аналоговые синты 80-х, живая электрогитара и плотные ударные.",
        prompt=(
            "atmospheric synthwave rock, melancholic male vocals, electric guitar, "
            "analog arpeggiated synths, punchy gated reverb drums, warm bassline, neon night mood"
        ),
        recommended_language="auto",
        bpm=118,
        duration_sec=205,
        inference_steps=8,
        thinking=True,
        tags=("синтвейв", "рок", "неон", "ночь", "гитара", "80s", "synthwave"),
        sample_idea="Ночная поездка по дождливому мегаполису сквозь огни витрин",
    ),
    MusicStylePreset(
        id="darkwave_coldwave",
        name="🖤 Darkwave / Ночной Coldwave",
        category="synth",
        category_label="🌃 Synthwave и Кибер",
        description="Холодный нуарный синти-поп с глубоким баритоном, драм-машиной и реверберацией.",
        prompt=(
            "darkwave coldwave, deep baritone male vocals, pulsing analog synth bass, "
            "vintage drum machine, atmospheric reverb pads, noir melancholic mood"
        ),
        recommended_language="auto",
        bpm=124,
        duration_sec=205,
        inference_steps=8,
        thinking=True,
        tags=("дарквейв", "колдвейв", "нуар", "баритон", "darkwave", "synth"),
        sample_idea="Тени на пустой станции метро в три часа ночи",
    ),
    MusicStylePreset(
        id="cyberpunk_industrial",
        name="🤖 Cyberpunk Industrial Bass",
        category="synth",
        category_label="🌃 Synthwave и Кибер",
        description="Агрессивный киберпанк-индастриал: перегруженный бас, индустриальная перкуссия, футуризм.",
        prompt=(
            "cyberpunk darksynth industrial, aggressive distorted bass, metallic percussion, "
            "driving heavy drums, gritty processed vocals, futuristic dystopian high energy"
        ),
        recommended_language="auto",
        bpm=130,
        duration_sec=205,
        inference_steps=8,
        thinking=True,
        tags=("киберпанк", "индастриал", "бас", "агрессивный", "cyberpunk", "darksynth"),
        sample_idea="Побег из цифрового лабиринта неонового мегаполиса",
    ),
    MusicStylePreset(
        id="dreamwave_female",
        name="✨ Dreamwave / Retrowave (женский вокал)",
        category="synth",
        category_label="🌃 Synthwave и Кибер",
        description="Воздушный мечтательный ретровейв с нежным женским вокалом и переливами синтезаторов.",
        prompt=(
            "dreamy retrowave synthpop, ethereal female vocals, shimmering analog pads, "
            "nostalgic Juno synths, crisp 80s snare, sunset highway nostalgic mood"
        ),
        recommended_language="auto",
        bpm=108,
        duration_sec=205,
        inference_steps=8,
        thinking=True,
        tags=("ретровейв", "женский вокал", "мечтательный", "80s", "dreamwave"),
        sample_idea="Закат над океаном и воспоминания о бесконечном лете",
    ),
    MusicStylePreset(
        id="outrun_instrumental",
        name="🏎️ Outrun Turbo (инструментал)",
        category="synth",
        category_label="🌃 Synthwave и Кибер",
        description="Скоростной инструментальный ретро-синтвейв с гитарным соло — идеально для фона и игр.",
        prompt=(
            "energetic outrun synthwave instrumental, blazing electric guitar solo, "
            "fast rolling arpeggio bass, punchy retro drums, soaring lead synth, midnight arcade vibe"
        ),
        recommended_language="instrumental",
        bpm=134,
        duration_sec=205,
        inference_steps=8,
        thinking=True,
        tags=("инструментал", "аркада", "гонки", "соло", "outrun", "без вокала"),
        sample_idea="Инструментальная ночная гонка по автостраде будущего",
    ),
    # ==================== 2. ROCK, POST-PUNK & METAL ====================
    MusicStylePreset(
        id="russian_postpunk",
        name="🌧️ Пост-панк / Doomer Rock",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Атмосферный пост-панк с хорус-гитарой, плотным басом и отстранённым низким вокалом.",
        prompt=(
            "atmospheric post-punk, detached deep male vocals, chorus drenched electric guitar, "
            "prominent driving bassline, steady cold drums, lo-fi tape warmth, overcast melancholic mood"
        ),
        recommended_language="ru",
        bpm=132,
        duration_sec=205,
        inference_steps=8,
        thinking=True,
        tags=("пост-панк", "русский рок", "думер", "хорус", "гитара", "post-punk"),
        sample_idea="Панельные дома в осеннем тумане и свет одинокого окна",
    ),
    MusicStylePreset(
        id="modern_indie_rock",
        name="🎸 Альтернативный Инди-Рок",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Свежий энергичный инди-рок с ярким гитарным риффом и запоминающимся припевом.",
        prompt=(
            "modern alternative indie rock, expressive vocals, crisp crunchy electric guitar riffs, "
            "tight live drums, dynamic chorus buildup, energetic youthful anthem"
        ),
        recommended_language="auto",
        bpm=126,
        duration_sec=205,
        inference_steps=8,
        thinking=True,
        tags=("инди", "рок", "альтернатива", "драйв", "indie rock"),
        sample_idea="Спонтанное путешествие с друзьями на край света без обратного билета",
    ),
    MusicStylePreset(
        id="symphonic_power_metal",
        name="⚔️ Симфонический Метал",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Мощные перегруженные гитары, двойная бочка, хор и оркестровые струнные.",
        prompt=(
            "epic symphonic metal, soaring powerful female vocals, heavy distorted rhythm guitars, "
            "double kick drums, cinematic orchestral strings and choir, dramatic heroic atmosphere"
        ),
        recommended_language="auto",
        bpm=148,
        duration_sec=235,
        inference_steps=10,
        thinking=True,
        tags=("метал", "симфо", "оркестр", "эпик", "женский вокал", "metal"),
        sample_idea="Последняя битва на вершине ледяной цитадели перед рассветом",
    ),
    MusicStylePreset(
        id="black_metal_growl",
        name="🖤 Black Metal (жёсткий гроул и шрайк)",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Яростный драйвовый блэк-метал: скоростные тремоло-риффы, бластбиты, ледяная атмосфера и жёсткий гроул / скрим.",
        prompt=(
            "aggressive melodic black metal, fierce harsh guttural growl and raspy shriek male vocals, "
            "blistering tremolo picked distorted guitars, relentless fast blast beats and double kick drums, "
            "raw cold atmospheric dark reverb, relentless furious dark drive"
        ),
        recommended_language="auto",
        bpm=172,
        duration_sec=220,
        inference_steps=10,
        thinking=True,
        tags=("блэк метал", "black metal", "гроул", "скрим", "агрессивный", "драйв", "бластбит", "метал"),
        sample_idea="Ледяная буря, чёрное пламя и неукротимая воля среди северных скал",
    ),
    MusicStylePreset(
        id="symphonic_black_metal",
        name="🔥 Симфо-Блэк Метал (гроул + мрачный хор)",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Агрессивный симфо-блэк: утробный гортанный гроул на фоне драматичных струнных, органа, яростных гитар и ураганных ударных.",
        prompt=(
            "driving symphonic black metal, brutal low guttural growl male vocals with dark ominous choir, "
            "razor sharp distorted tremolo guitars, thunderous double bass blast beats, "
            "dramatic minor orchestral strings and pipe organ, ferocious epic dark atmosphere"
        ),
        recommended_language="auto",
        bpm=160,
        duration_sec=230,
        inference_steps=10,
        thinking=True,
        tags=("симфо блэк", "блэк метал", "гроул", "хор", "орган", "агрессивный", "black metal", "метал"),
        sample_idea="Затмение над древней обсидиановой крепостью под грохот грозы",
    ),
    MusicStylePreset(
        id="melodic_death_groove",
        name="⚡ Melodic Death / Groove Metal (драйвовый гроул)",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Тяжёлый качающий мелодик-дэт с цепляющими гитарными гармониями, плотным риффовым грувом и мощным рычащим гроулом.",
        prompt=(
            "driving melodic death metal, powerful deep aggressive growl male vocals, "
            "soaring dual harmony distorted electric guitar riffs, crushing rhythmic palm-muted breakdowns, "
            "tight thunderous double kick drums, high adrenaline headbanging energy"
        ),
        recommended_language="auto",
        bpm=146,
        duration_sec=215,
        inference_steps=10,
        thinking=True,
        tags=("мелодик дэт", "гроул", "метал", "драйв", "риффы", "агрессивный", "melodeath", "groove metal"),
        sample_idea="Прорыв сквозь бурю, адреналин и стальной ритм неудержимой силы",
    ),
    MusicStylePreset(
        id="gothic_metal_dark",
        name="🦇 Готический Метал (мрачный драматичный)",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Тяжёлый атмосферный готик-метал: низкие риффы, кафедральный орган, глубокий тёмный баритон и величественная готическая меланхолия.",
        prompt=(
            "heavy atmospheric gothic metal, deep resonant dark baritone male vocals with haunting ethereal backing choir, "
            "downtuned chugging distorted guitars, cathedral pipe organ and dark cinematic synths, "
            "pounding heavy mid-tempo drums, tragic romantic nocturnal atmosphere"
        ),
        recommended_language="auto",
        bpm=118,
        duration_sec=225,
        inference_steps=10,
        thinking=True,
        tags=("готик метал", "готика", "метал", "орган", "баритон", "мрачный", "gothic metal"),
        sample_idea="Полночный собор под чёрным дождём, тени витражей и клятва в темноте",
    ),
    MusicStylePreset(
        id="love_metal_him",
        name="🥀 Love Metal / Готик-Рок в духе HIM",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Мелодичный тёмно-романтичный готик-метал в духе HIM: глубокий бархатный басово-баритоновый вокал, цепляющий припев, драйвовые гитары и клавишные.",
        prompt=(
            "melodic gothic love metal rock, deeply resonant velvety low baritone-bass male vocals with emotional crooning vibrato, "
            "catchy anthemic melancholic chorus, heavy driving distorted electric guitars, "
            "dark shimmering gothic keyboards and piano, punchy energetic rock drums, dark romantic passion"
        ),
        recommended_language="auto",
        bpm=126,
        duration_sec=220,
        inference_steps=10,
        thinking=True,
        tags=("him", "love metal", "готик рок", "готик метал", "бас вокал", "баритон", "мелодичный", "драйв", "романтика"),
        sample_idea="Тёмная страсть, чёрная роза в огне и клятва любви на краю ночи",
    ),
    MusicStylePreset(
        id="dark_bass_gothic_doom",
        name="🕯️ Deep Bass Gothic / Dark Metal (глубокий бас)",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Гипнотичный мелодичный дарк-метал с очень низким бархатным басовым вокалом, тягучими гитарами, органом и тёмным ночным грувом.",
        prompt=(
            "melodic dark gothic doom metal rock, ultra-deep cavernous resonant bass male vocals, "
            "lush melancholic clean and heavy fuzzy distorted guitars, dark atmospheric organ pads, "
            "hypnotic driving heavy bass guitar, steady crashing drums, brooding velvet midnight mood"
        ),
        recommended_language="auto",
        bpm=104,
        duration_sec=225,
        inference_steps=10,
        thinking=True,
        tags=("глубокий бас", "басовый вокал", "готик метал", "дум", "дарк рок", "мелодичный", "type o negative", "gothic"),
        sample_idea="Осенняя полночь, шорох увядших листьев и голос из глубины теней",
    ),
    MusicStylePreset(
        id="grunge_90s",
        name="🔥 Гранж / Альтернатива 90-х",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Сырое гаражное звучание 90-х: тихий куплет, взрывной фузз-припев и хриплый вокал.",
        prompt=(
            "90s grunge alternative rock, raw raspy male vocals, quiet clean verse exploding into "
            "heavy fuzz distortion chorus, punchy live room drums, gritty emotional energy"
        ),
        recommended_language="auto",
        bpm=112,
        duration_sec=205,
        inference_steps=8,
        thinking=True,
        tags=("гранж", "90s", "фузз", "хриплый вокал", "grunge", "rock"),
        sample_idea="Громкий протест против серой рутины в маленьком гараже",
    ),
    MusicStylePreset(
        id="acoustic_folk_rock",
        name="🏕️ Акустический Фолк-Рок / Баллада",
        category="rock",
        category_label="🎸 Рок, Пост-панк и Метал",
        description="Тёплая душевная баллада: акустическая гитара, виолончель, мягкие ударные и чистый вокал.",
        prompt=(
            "warm acoustic folk rock ballad, intimate storytelling male vocals, fingerpicked acoustic guitar, "
            "gentle cello strings, soft brushed drums, heartfelt campfire atmosphere"
        ),
        recommended_language="auto",
        bpm=92,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        tags=("акустика", "фолк", "баллада", "гитара", "душевный", "folk"),
        sample_idea="Старая дорога домой через сосновый лес под звёздным небом",
    ),
    # ==================== 3. POP, HIP-HOP & R&B ====================
    MusicStylePreset(
        id="melodic_cloud_rap",
        name="☁️ Лиричный Cloud Rap / Melodic Trap",
        category="urban",
        category_label="🎤 Поп, Рэп и R&B",
        description="Атмосферный трэп с глубоким 808 басом, мягкими клавишами и мелодичным речитативом.",
        prompt=(
            "melodic cloud rap trap, smooth emotional male rap-singing vocals, deep 808 sub bass, "
            "crisp hi-hat rolls, dreamy atmospheric piano pads, late night urban mood"
        ),
        recommended_language="auto",
        bpm=136,
        duration_sec=205,
        inference_steps=8,
        thinking=True,
        tags=("рэп", "трэп", "клауд", "808", "хип-хоп", "trap", "rap"),
        sample_idea="Размышления о пути наверх глядя на огни ночного города с балкона",
    ),
    MusicStylePreset(
        id="boombap_90s",
        name="📻 Олдскул Boom Bap (90-е)",
        category="urban",
        category_label="🎤 Поп, Рэп и R&B",
        description="Классический качающий хип-хоп с виниловым треском, джазовым сэмплом и чётким флоу.",
        prompt=(
            "90s old school boom bap hip hop, confident rhythmic rap vocals, dusty vinyl crackle, "
            "chopped jazz piano sample, heavy swinging acoustic drum break, warm upright bass"
        ),
        recommended_language="auto",
        bpm=92,
        duration_sec=205,
        inference_steps=8,
        thinking=True,
        tags=("бумбэп", "олдскул", "хип-хоп", "джаз", "винил", "boombap"),
        sample_idea="Истории дворов, кассетный плеер и ритм большого города",
    ),
    MusicStylePreset(
        id="dark_rnb_neosoul",
        name="🍷 Ночной Dark R&B / Neo-Soul",
        category="urban",
        category_label="🎤 Поп, Рэп и R&B",
        description="Чувственный бархатный R&B с мягким суб-басом, электропиано Rhodes и богатыми гармониями.",
        prompt=(
            "smooth dark R&B neo-soul, velvety soulful female vocals, lush Rhodes electric piano, "
            "deep warm sub bass, laid-back rimshot groove, intimate midnight lounge atmosphere"
        ),
        recommended_language="auto",
        bpm=84,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        tags=("rnb", "соул", "женский вокал", "ночь", "rhodes", "neosoul"),
        sample_idea="Тихий разговор при свечах после долгого дня под шум дождя",
    ),
    MusicStylePreset(
        id="modern_electropop",
        name="💫 Современный Electropop / Dance-Pop",
        category="urban",
        category_label="🎤 Поп, Рэп и R&B",
        description="Глянцевый радийный поп с цепляющим припевом, сочным басом и чистым продакшном.",
        prompt=(
            "modern glossy electropop, bright charismatic female vocals, catchy synth hook, "
            "punchy four-on-the-floor dance beat, sparkling arpeggios, uplifting radio polish"
        ),
        recommended_language="auto",
        bpm=122,
        duration_sec=205,
        inference_steps=8,
        thinking=True,
        tags=("поп", "электропоп", "танцевальный", "хит", "pop"),
        sample_idea="Яркая летняя вечеринка на крыше и чувство полной свободы",
    ),
    MusicStylePreset(
        id="bedroom_indie_pop",
        name="🎧 Уютный Bedroom / Lo-Fi Indie Pop",
        category="urban",
        category_label="🎤 Поп, Рэп и R&B",
        description="Мягкий интимный инди-поп с тёплой гитарой, мягким голосом и лёгкой меланхолией.",
        prompt=(
            "cozy bedroom indie pop, soft intimate vocals, warm jangly electric guitar, "
            "vintage tape synth chords, gentle groovy bass, relaxed sunny nostalgia"
        ),
        recommended_language="auto",
        bpm=104,
        duration_sec=205,
        inference_steps=8,
        thinking=True,
        tags=("инди-поп", "уютный", "мягкий", "лоуфай", "bedroom pop"),
        sample_idea="Воскресное утро, горячий кофе и солнечные блики на стене",
    ),
    # ==================== 4. ELECTRONIC & CLUB ====================
    MusicStylePreset(
        id="liquid_dnb",
        name="🌊 Liquid Drum & Bass",
        category="electronic",
        category_label="🎧 Электроника и Клуб",
        description="Атмосферный скоростной D&B (174 BPM) с парящим вокалом, пианино и мягким риз-басом.",
        prompt=(
            "atmospheric liquid drum and bass, soaring airy female vocals, fast rolling breakbeat drums, "
            "deep smooth Reese sub bass, emotional piano chords, uplifting nocturnal euphoria"
        ),
        recommended_language="auto",
        bpm=174,
        duration_sec=205,
        inference_steps=8,
        thinking=True,
        tags=("dnb", "драм-н-бэйс", "быстрый", "атмосферный", "liquid"),
        sample_idea="Полёт над ночными облаками навстречу первому лучу рассвета",
    ),
    MusicStylePreset(
        id="drift_phonk",
        name="🚗 Drift Phonk / Memphis Cowbell",
        category="electronic",
        category_label="🎧 Электроника и Клуб",
        description="Жёсткий качающий фонк с фирменным 808 ковбеллом, искажённым басом и мрачной подачей.",
        prompt=(
            "aggressive drift phonk, iconic distorted 808 cowbell melody, heavy clipped sub bass, "
            "punchy trap drums, dark Memphis vocal chops, high-octane midnight street racing energy"
        ),
        recommended_language="instrumental",
        bpm=130,
        duration_sec=185,
        inference_steps=8,
        thinking=True,
        tags=("фонк", "ковбелл", "бас", "дрифт", "phonk", "инструментал"),
        sample_idea="Ночной дрифт по пустой многоуровневой парковке",
    ),
    MusicStylePreset(
        id="melodic_deep_house",
        name="🪩 Melodic Deep House / Organic",
        category="electronic",
        category_label="🎧 Электроника и Клуб",
        description="Гипнотический мелодичный хаус с тёплыми плаками, глубоким киком и лёгким вокалом.",
        prompt=(
            "melodic deep house, hypnotic warm analog pluck synths, deep pulsing bassline, "
            "crisp house percussion, atmospheric breathy vocals, sunset rooftop club vibe"
        ),
        recommended_language="auto",
        bpm=122,
        duration_sec=205,
        inference_steps=8,
        thinking=True,
        tags=("хаус", "клуб", "дип-хаус", "электроника", "house"),
        sample_idea="Музыка заката на морском побережье под звёздным небом",
    ),
    MusicStylePreset(
        id="uk_garage_2step",
        name="⚡ UK Garage / 2-Step Future",
        category="electronic",
        category_label="🎧 Электроника и Клуб",
        description="Прыгающий британский 2-step бит, вокальные чопы, упругий бас и свежий клубный грув.",
        prompt=(
            "modern UK garage 2-step, shuffled syncopated drums, bouncy warm organ bass, "
            "chopped soulful vocal hooks, lush chords, energetic London night groove"
        ),
        recommended_language="auto",
        bpm=132,
        duration_sec=205,
        inference_steps=8,
        thinking=True,
        tags=("гэрэдж", "ukg", "грув", "бит", "2-step"),
        sample_idea="Ритм ночного Лондона и огни мокрого асфальта",
    ),
    MusicStylePreset(
        id="ambient_downtempo",
        name="🌌 Космический Ambient / Downtempo",
        category="electronic",
        category_label="🎧 Электроника и Клуб",
        description="Расслабляющий медитативный саундскейп с глубокими падами и мягким пульсом.",
        prompt=(
            "cinematic space ambient downtempo instrumental, lush evolving analog pads, "
            "delicate echoing arpeggios, soft sub pulse, tranquil cosmic weightless atmosphere"
        ),
        recommended_language="instrumental",
        bpm=78,
        duration_sec=235,
        inference_steps=10,
        thinking=True,
        tags=("эмбиент", "космос", "релакс", "сон", "инструментал", "ambient"),
        sample_idea="Дрейф космического корабля мимо далёких туманностей",
    ),
    # ==================== 5. CINEMATIC, GAMES & LO-FI ====================
    MusicStylePreset(
        id="epic_orchestral_ost",
        name="🎬 Эпический Оркестровый OST",
        category="cinematic",
        category_label="🎻 Кино, Игры и Lo-Fi",
        description="Голливудский масштаб: струнные, валторны, тайко-барабаны и величественная кульминация.",
        prompt=(
            "epic cinematic orchestral soundtrack instrumental, sweeping string section, "
            "heroic brass French horns, booming taiko war drums, ethereal wordless choir, "
            "Hans Zimmer inspired dramatic crescendo"
        ),
        recommended_language="instrumental",
        bpm=110,
        duration_sec=235,
        inference_steps=12,
        thinking=True,
        tags=("оркестр", "кино", "эпик", "саундтрек", "ost", "инструментал"),
        sample_idea="Пробуждение древней цивилизации и выход флота в открытый океан",
    ),
    MusicStylePreset(
        id="dark_fantasy_folk",
        name="🐺 Тёмное Фэнтези (RPG / Witcher vibe)",
        category="cinematic",
        category_label="🎻 Кино, Игры и Lo-Fi",
        description="Средневековый славянский фолк-боевик: скрипка, лютня, боевые барабаны и мистический вокал.",
        prompt=(
            "dark Slavic fantasy RPG soundtrack, fierce folk fiddle violin, resonant lute and hurdy-gurdy, "
            "tribal frame war drums, mystical haunting female chants, raw tavern battle atmosphere"
        ),
        recommended_language="auto",
        bpm=128,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        tags=("фэнтези", "ведьмак", "фолк", "скрипка", "рпг", "игры", "fantasy"),
        sample_idea="Охота на чудовище в туманной чаще у старых руин",
    ),
    MusicStylePreset(
        id="scifi_blade_runner",
        name="🛸 Sci-Fi Нуар (Blade Runner vibe)",
        category="cinematic",
        category_label="🎻 Кино, Игры и Lo-Fi",
        description="Гигантские аналоговые медные синты CS-80, шум дождя и величественная меланхолия будущего.",
        prompt=(
            "sci-fi noir cinematic soundtrack instrumental, massive analog CS-80 brass synth swells, "
            "deep cavernous reverb, subtle rain texture, slow majestic melancholic futuristic mood"
        ),
        recommended_language="instrumental",
        bpm=72,
        duration_sec=235,
        inference_steps=10,
        thinking=True,
        tags=("сайфай", "нуар", "синт", "кино", "blade runner", "инструментал"),
        sample_idea="Полёт спидера сквозь дождливый смог мегаполиса 2099 года",
    ),
    MusicStylePreset(
        id="lofi_study_beats",
        name="☕ Lo-Fi Hip-Hop (для работы и кодинга)",
        category="cinematic",
        category_label="🎻 Кино, Игры и Lo-Fi",
        description="Тёплый виниловый Lo-Fi бит с джазовым пианино — не отвлекает и помогает сосредоточиться.",
        prompt=(
            "cozy lo-fi hip hop study beats instrumental, warm muted jazz electric piano, "
            "soft dusty vinyl crackle, relaxed boom bap drums, mellow round bass, rainy cafe mood"
        ),
        recommended_language="instrumental",
        bpm=80,
        duration_sec=235,
        inference_steps=8,
        thinking=True,
        tags=("лоуфай", "учёба", "работа", "кодинг", "кофе", "lofi", "инструментал"),
        sample_idea="Уютный вечер за ноутбуком под тихий дождь за окном",
    ),
    MusicStylePreset(
        id="neoclassical_piano",
        name="🎹 Неоклассика: Фортепиано и Струнные",
        category="cinematic",
        category_label="🎻 Кино, Игры и Lo-Fi",
        description="Трогательная камерная неоклассика с живым роялем и выразительной виолончелью.",
        prompt=(
            "emotional neoclassical instrumental, expressive solo felt grand piano, "
            "warm swelling cello and violin strings, delicate cinematic intimacy, bittersweet beauty"
        ),
        recommended_language="instrumental",
        bpm=76,
        duration_sec=235,
        inference_steps=12,
        thinking=True,
        tags=("пианино", "рояль", "неоклассика", "струнные", "грустный", "piano"),
        sample_idea="Осенний вальс воспоминаний на старом рояле",
    ),
    # ==================== 6. FUSION & CREATIVE COMBINATIONS ====================
    MusicStylePreset(
        id="slavic_folk_cyber",
        name="⚡ Фьюжн: Славянский Фолк + Кибер-Электро",
        category="fusion",
        category_label="🌍 Фьюжн и Комбинации",
        description="Неожиданный мощный микс: народный женский вокал, гусли/балалайка и жирный электронный бас!",
        prompt=(
            "Slavic folk electronic fusion, powerful traditional folk female vocals, "
            "plucked balalaika and gusli motifs mixed with heavy modern synth bass and punchy electronic drums, "
            "hypnotic energetic cyber-folk atmosphere"
        ),
        recommended_language="ru",
        bpm=126,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        tags=("фолк", "электро", "славянский", "фьюжн", "микс", "киберфолк"),
        sample_idea="Танец огней в ночном лесу, где древние легенды встречают будущее",
    ),
    MusicStylePreset(
        id="jazzhop_sax",
        name="🎷 Jazz-Hop / Nu-Jazz с саксофоном",
        category="fusion",
        category_label="🌍 Фьюжн и Комбинации",
        description="Стильный микс ночного джаза и хип-хоп бита: бархатный саксофон, контрабас и мягкий грув.",
        prompt=(
            "smooth nu-jazz jazz-hop instrumental, expressive soulful tenor saxophone solo, "
            "warm Rhodes chords, walking upright bass, crisp laid-back hip hop drums, smoky midnight lounge"
        ),
        recommended_language="instrumental",
        bpm=94,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        tags=("джаз", "саксофон", "хип-хоп", "лаунж", "фьюжн", "jazz"),
        sample_idea="Полуночный джаз-клуб в переулке старого города",
    ),
    MusicStylePreset(
        id="jrock_anime_op",
        name="⚡ J-Rock / Энергия Аниме-Опенинга",
        category="fusion",
        category_label="🌍 Фьюжн и Комбинации",
        description="Взрывной японский поп-рок с быстрыми гитарами, пианино и эмоциональным припевом.",
        prompt=(
            "high energy J-Rock anime opening style, passionate bright vocals, fast melodic lead electric guitar, "
            "sparkling piano runs, driving rock drums, dramatic uplifting chorus"
        ),
        recommended_language="auto",
        bpm=162,
        duration_sec=205,
        inference_steps=8,
        thinking=True,
        tags=("аниме", "jrock", "японский", "драйв", "рок", "энергичный"),
        sample_idea="Рывок навстречу мечте сквозь бурю вместе с верными друзьями",
    ),
    MusicStylePreset(
        id="midnight_blues_rock",
        name="🥃 Блюз-Рок в полуночном баре",
        category="fusion",
        category_label="🌍 Фьюжн и Комбинации",
        description="Сочная ламповая электрогитара, орган Хаммонд, хрипловатый вокал и тягучий 6/8 грув.",
        prompt=(
            "smoky slow blues rock, soulful gravelly male vocals, expressive tube-amp blues guitar bends, "
            "warm Hammond B3 organ, slow heavy shuffle drums, late-night whiskey bar mood"
        ),
        recommended_language="auto",
        bpm=78,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        tags=("блюз", "рок", "гитара", "орган", "бар", "blues"),
        sample_idea="Долгая дорога, старый блюз в придорожном баре и дождь за стеклом",
    ),
    MusicStylePreset(
        id="bossa_nova_acoustic",
        name="🌴 Bossa Nova / Тёплый Бразильский Джаз",
        category="fusion",
        category_label="🌍 Фьюжн и Комбинации",
        description="Лёгкая солнечная босса-нова: нейлоновая гитара, мягкий шёпот вокала и щёточки по барабанам.",
        prompt=(
            "warm acoustic bossa nova, soft breezy intimate vocals, syncopated nylon classical guitar, "
            "gentle shaker and brushed drums, mellow acoustic bass, sunny Rio de Janeiro afternoon"
        ),
        recommended_language="auto",
        bpm=112,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        tags=("босса-нова", "джаз", "гитара", "лето", "солнечный", "bossa"),
        sample_idea="Тёплый морской бриз, чашка кофе и неспешная прогулка по набережной",
    ),
    MusicStylePreset(
        id="synthwave_classical_fusion",
        name="🎻 Нео-Синтвейв + Скрипка (Cyber Baroque)",
        category="fusion",
        category_label="🌍 Фьюжн и Комбинации",
        description="Эффектный кроссовер: сольная электроскрипка и клавесин поверх мощного ретровейв-бита.",
        prompt=(
            "cyber baroque synthwave classical fusion, virtuoso dramatic solo violin and harpsichord arpeggios "
            "blended with punchy analog synthwave bass and modern electronic drums, aristocratic futuristic vibe"
        ),
        recommended_language="instrumental",
        bpm=124,
        duration_sec=205,
        inference_steps=10,
        thinking=True,
        tags=("скрипка", "синтвейв", "классика", "барокко", "фьюжн", "микс"),
        sample_idea="Бал-маскарад в хрустальном небоскрёбе будущего",
    ),
    MusicStylePreset(
        id="reggae_dub_chill",
        name="🌿 Reggae Dub / Солнечный Чилл",
        category="fusion",
        category_label="🌍 Фьюжн и Комбинации",
        description="Тёплый качающий даб-регги с глубоким басом, гитарой на слабую долю и космическим дилэем.",
        prompt=(
            "laid-back roots reggae dub, warm relaxed male vocals, offbeat skank electric guitar, "
            "deep round dub bassline, spring reverb and tape delay echoes, sunny island chill mood"
        ),
        recommended_language="auto",
        bpm=86,
        duration_sec=205,
        inference_steps=8,
        thinking=True,
        tags=("регги", "даб", "чилл", "лето", "бас", "reggae", "dub"),
        sample_idea="Спокойный день на берегу тёплого моря без спешки и тревог",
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
