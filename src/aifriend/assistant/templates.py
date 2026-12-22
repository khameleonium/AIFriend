"""Customizable response templates and mini-prompts for context-aware AIFriend assistant."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TemplateSpec:
    id: str
    title: str
    category: str  # "response" | "prompt"
    description: str
    placeholders: tuple[str, ...]
    default_text: str

    def to_dict(self, current_text: str | None = None) -> dict[str, Any]:
        val = self.default_text if current_text is None else current_text
        return {
            "id": self.id,
            "title": self.title,
            "category": self.category,
            "description": self.description,
            "placeholders": list(self.placeholders),
            "default_text": self.default_text,
            "text": val,
            "customized": val.strip() != self.default_text.strip(),
        }


DEFAULT_TEMPLATE_SPECS: tuple[TemplateSpec, ...] = (
    TemplateSpec(
        id="music_started",
        title="🎵 Запуск генерации музыки",
        category="response",
        description="Что говорит ассистент, когда успешно запустил создание трека в ACE-Step 1.5.",
        placeholders=("title", "style", "duration_label", "eta_label", "seed"),
        default_text=(
            "Окей, запускаю создание трека «{title}» ({duration_label}, стиль: {style}). "
            "Подожди примерно {eta_label} — прогресс виден в верхней панели, а готовый трек "
            "сам появится в Галерее!"
        ),
    ),
    TemplateSpec(
        id="busy_heavy_task",
        title="⏳ Ассистент занят тяжёлой задачей",
        category="response",
        description=(
            "Ответ, если прямо сейчас уже идёт тяжёлая задача (например генерация песни), "
            "а пользователь просит запустить ещё одну ресурсоёмкую задачу."
        ),
        placeholders=("current_task", "elapsed_sec", "progress_hint"),
        default_text=(
            "Погоди секунду, я сейчас занят задачей «{current_task}» "
            "(идёт уже {elapsed_sec}с{progress_hint}). "
            "Наша система не позволит взвалить сразу две тяжёлые нейросети одновременно — "
            "подождём завершения или скажи «отмени задачу», чтобы прервать её и начать новую."
        ),
    ),
    TemplateSpec(
        id="low_vram_warning",
        title="⚠️ Нехватка видеопамяти (VRAM)",
        category="response",
        description="Ответ, когда на видеокарте не хватает свободной памяти для новой задачи.",
        placeholders=("task_name", "free_vram_mb", "total_vram_mb", "top_consumer"),
        default_text=(
            "Ой, для задачи «{task_name}» сейчас маловато видеопамяти: свободно {free_vram_mb} МБ "
            "из {total_vram_mb} МБ (больше всего занимает: {top_consumer}). "
            "Скажи «освободи видеопамять» или выгрузи лишнее в Диспетчере памяти, и сразу запустим!"
        ),
    ),
    TemplateSpec(
        id="music_server_starting",
        title="⚡ Прогрев сервера музыки (ACE-Step)",
        category="response",
        description="Ответ, если пользователь попросил песню, а сервер ACE-Step 1.5 выключен.",
        placeholders=("title", "style"),
        default_text=(
            "Музыкальный движок ACE-Step 1.5 был выключен, я уже запускаю его для трека «{title}». "
            "Подожди 15–20 секунд, пока прогреются веса, и повтори команду — или нажми в Music Lab."
        ),
    ),
    TemplateSpec(
        id="task_cancelled",
        title="🛑 Отмена текущей фоновой задачи",
        category="response",
        description="Ответ после отмены активной фоновой задачи и освобождения ресурсов.",
        placeholders=("cancelled_task",),
        default_text=(
            "Готово, остановил задачу «{cancelled_task}» и освободил видеопамять. "
            "Теперь я свободен — говори, чем займёмся!"
        ),
    ),
    TemplateSpec(
        id="no_active_tasks",
        title="✅ Нет активных задач (свободен)",
        category="response",
        description="Ответ на вопрос о статусе задач или попытку отмены, когда система свободна.",
        placeholders=("free_vram_mb", "total_vram_mb", "tracks_count"),
        default_text=(
            "Сейчас активных фоновых задач нет, я полностью свободен. "
            "На видеокарте свободно {free_vram_mb} из {total_vram_mb} МБ VRAM, "
            "в музыкальной галерее сохранено треков: {tracks_count}."
        ),
    ),
    TemplateSpec(
        id="settings_changed",
        title="🎛️ Смена настроек голоса / роли / STT",
        category="response",
        description="Подтверждение при смене настроек студии голосом или в чате.",
        placeholders=("changes_summary",),
        default_text="Принято! Обновил настройки: {changes_summary}. Все изменения уже активны.",
    ),
    TemplateSpec(
        id="vram_freed",
        title="🧹 Освобождение видеопамяти",
        category="response",
        description="Ответ после выгрузки тяжёлых нейросетей из видеопамяти.",
        placeholders=("freed_summary", "free_vram_mb"),
        default_text=(
            "Видеопамять очищена ({freed_summary}). Сейчас свободно ~{free_vram_mb} МБ VRAM."
        ),
    ),
    TemplateSpec(
        id="folder_or_cleanup_done",
        title="📂 Открытие папки или очистка кэша",
        category="response",
        description="Ответ при открытии каталога студии или очистке временных файлов.",
        placeholders=("detail",),
        default_text="Готово! {detail}",
    ),
    TemplateSpec(
        id="studio_context_prompt",
        title="🧠 Системный мини-промпт: самоосознание студии",
        category="prompt",
        description=(
            "Добавляется в системный промпт LLM, чтобы ассистент понимал все свои инструменты, "
            "настройки, текущую занятость и ограничения железа."
        ),
        placeholders=(),
        default_text=(
            "Ты — директор локальной студии AIFriend v2. Ты знаешь ВСЕ возможности программы и "
            "умеешь запускать их через инструменты (tools) прямо из диалога:\n"
            "• Музыка (ACE-Step 1.5): studio_create_music, studio_list_tracks;\n"
            "• Чаты и выжимки (Telegram/MAX/WhatsApp): studio_one_shot_digest (однократная "
            "выжимка по любому чату за сегодня/даты/период с датой и временем), "
            "studio_create_chat_rule (создать постоянное правило выжимки/слежения/триггера), "
            "studio_run_all_chat_rules (прогнать все правила по приоритету), "
            "studio_list_chat_rules, studio_chat_digest, studio_open_chat, studio_read_chat, "
            "studio_send_chat;\n"
            "• Зрение и экран: studio_screen_action (посмотреть экран, OCR или перевод области);\n"
            "• Речь и голос: studio_transcribe_file (STT), studio_change_settings (голос, роль, "
            "скорость, TTS/STT);\n"
            "• Ресурсы и файлы: studio_status, studio_cancel_task, studio_unload_model "
            "(выгрузить конкретную модель из VRAM), studio_free_vram, studio_open_folder, "
            "studio_clean_temp.\n"
            "Если пользователь описывает задачу в свободной форме (например «сделай выжимку из "
            "Defold Chat за сегодня» или «создай правило следить за Иваном») — сразу вызывай "
            "нужный инструмент, а не отправляй пользователя кликать вручную! "
            "Если в блоке «Текущее состояние студии» указана активная тяжёлая задача и "
            "пользователь просит ещё одну тяжёлую генерацию — предупреди или предложи отменить "
            "текущую задачу."
        ),
    ),
)

_SPEC_BY_ID: dict[str, TemplateSpec] = {s.id: s for s in DEFAULT_TEMPLATE_SPECS}


class _SafeFormatDict(dict[str, Any]):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


class AssistantTemplateStore:
    """Manages user-customizable response templates and mini-prompts with safe rendering."""

    def __init__(self, overrides: dict[str, str] | None = None) -> None:
        self._overrides: dict[str, str] = {}
        if overrides:
            self.update(overrides)

    def get_text(self, template_id: str) -> str:
        if template_id in self._overrides and self._overrides[template_id].strip():
            return self._overrides[template_id]
        spec = _SPEC_BY_ID.get(template_id)
        return spec.default_text if spec else ""

    def render(self, template_id: str, **kwargs: Any) -> str:
        raw = self.get_text(template_id)
        try:
            return raw.format_map(_SafeFormatDict(kwargs))
        except Exception:
            return raw

    def list_all(self) -> list[dict[str, Any]]:
        return [spec.to_dict(self._overrides.get(spec.id)) for spec in DEFAULT_TEMPLATE_SPECS]

    def export_overrides(self) -> dict[str, str]:
        return dict(self._overrides)

    def update(self, patch: dict[str, str]) -> list[dict[str, Any]]:
        for tid, value in patch.items():
            if tid not in _SPEC_BY_ID or not isinstance(value, str):
                continue
            clean = value.strip()
            if not clean or clean == _SPEC_BY_ID[tid].default_text.strip():
                self._overrides.pop(tid, None)
            else:
                self._overrides[tid] = clean
        return self.list_all()

    def reset(self, template_id: str | None = None) -> list[dict[str, Any]]:
        if template_id:
            self._overrides.pop(template_id, None)
        else:
            self._overrides.clear()
        return self.list_all()
