"""Zero-relogin, zero-vision-token reader for already-open browser tabs via CDP."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import websockets


@dataclass(frozen=True)
class OpenBrowserTab:
    id: str
    title: str
    url: str
    ws_url: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


async def list_open_browser_tabs(cdp_port: int = 9222) -> list[OpenBrowserTab]:
    """Query a local Chromium/Chrome/Edge browser running with --remote-debugging-port."""
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            resp = await client.get(f"http://127.0.0.1:{cdp_port}/json")
            if resp.status_code != 200:
                return []
            raw = resp.json()
    except Exception:
        return []

    tabs: list[OpenBrowserTab] = []
    if not isinstance(raw, list):
        return tabs
    for item in raw:
        if not isinstance(item, dict) or item.get("type") != "page":
            continue
        url = str(item.get("url") or "")
        ws_url = str(item.get("webSocketDebuggerUrl") or "")
        if not url.startswith(("http://", "https://")) or not ws_url:
            continue
        tabs.append(
            OpenBrowserTab(
                id=str(item.get("id") or ""),
                title=str(item.get("title") or url),
                url=url,
                ws_url=ws_url,
            )
        )
    return tabs


def find_matching_open_tab(
    tabs: list[OpenBrowserTab], target_url: str
) -> OpenBrowserTab | None:
    """Match an already-open tab against a configured web chat URL by hostname."""
    from urllib.parse import urlparse

    target_host = (urlparse(target_url).hostname or "").lower().removeprefix("www.")
    if not target_host:
        return None
    for tab in tabs:
        tab_host = (urlparse(tab.url).hostname or "").lower().removeprefix("www.")
        if tab_host == target_host or tab_host.endswith("." + target_host):
            return tab
    return None


async def read_open_tab_text(ws_url: str, *, max_chars: int = 8000) -> str:
    """Read pure DOM text from an already-open browser tab via CDP Runtime.evaluate."""
    js_expr = (
        "(() => {"
        "  const main = document.querySelector('main') || document.body;"
        "  return (main && main.innerText) ? main.innerText : (document.body?.innerText || '');"
        "})()"
    )
    async with websockets.connect(
        ws_url, open_timeout=5, close_timeout=3, max_size=4_000_000
    ) as ws:
        req = {
            "id": 1,
            "method": "Runtime.evaluate",
            "params": {"expression": js_expr, "returnByValue": True},
        }
        await ws.send(json.dumps(req))
        for _ in range(10):
            raw = await ws.recv()
            msg = json.loads(raw)
            if msg.get("id") != 1:
                continue
            val = (msg.get("result") or {}).get("result", {}).get("value", "")
            text = str(val or "").strip()
            return text[:max_chars]
    return ""


_DISCOVER_DIALOGS_JS = (
    "(async () => {"
    "  const found = new Set();"
    "  const bodyText = (document.body ? (document.body.innerText || '') : '').slice(0, 3500);"
    "  const loginRe = /(войти по qr|отсканируйте qr|log in by qr|scan qr|вход по номеру|"
    "введите номер телефона|enter your phone|link with phone|связать устройство|use whatsapp on)/i;"
    "  const sels = ["
    "    '.chatlist-chat .peer-title', '.ListItem .fullName', '.ListItem .title',"
    "    '[data-testid=\"cell-frame-title\"]', '[data-testid*=\"chat\"]',"
    "    '[role=\"listitem\"]', '[role=\"row\"]', '[role=\"option\"]', '[role=\"gridcell\"]',"
    "    '[class*=\"dialog\"]', '[class*=\"chat-item\"]', '[class*=\"chatItem\"]',"
    "    '[class*=\"peer-title\"]', '[class*=\"conversation\"]', '[class*=\"contact\"]',"
    "    'aside a', 'aside button', 'aside li', 'nav a'"
    "  ];"
    "  const skip = /^(поиск|search|настройки|settings|архив|archive|меню|menu|"
    "чаты|chats|все чаты|контакты|contacts|звонки|calls|папки|folders|профиль|profile|"
    "избранное|новые|непрочитанные|unread|all|войти|вход|далее|next|назад|back|закрыть|close)$/i;"
    "  const noiseRe = /^(\\d{1,2}[:.]\\d{2}|\\d+|вчера|сегодня|yesterday|today|online|в сети)$/i;"
    "  const collectVisible = () => {"
    "    for (const s of sels) {"
    "      document.querySelectorAll(s).forEach(el => {"
    "        if (!el || !el.offsetParent) return;"
    "        const rect = el.getBoundingClientRect();"
    "        if (rect.width < 40 || rect.height < 14) return;"
    "        const raw = (el.innerText || el.getAttribute('aria-label') || '').trim();"
    "        if (!raw) return;"
    "        const firstLine = raw.split(/\\r?\\n/).map(x => x.trim())"
    "          .find(x => x.length >= 2 && x.length <= 64 && !noiseRe.test(x));"
    "        if (!firstLine || skip.test(firstLine) || noiseRe.test(firstLine)) return;"
    "        if (/^https?:\\/\\//i.test(firstLine)) return;"
    "        found.add(firstLine);"
    "      });"
    "    }"
    "  };"
    "  const findChatScroller = () => {"
    "    const preferred = ["
    "      '.chat-list', '#folders-container .scrollable', '.chatlist-top',"
    "      '[data-testid=\"chat-list\"]', '#pane-side', '[role=\"list\"]',"
    "      'aside [class*=\"scroll\"]', '[class*=\"chat-list\"]', '[class*=\"dialogs\"]'"
    "    ];"
    "    for (const ps of preferred) {"
    "      const el = document.querySelector(ps);"
    "      if (el && el.scrollHeight > el.clientHeight + 80) return el;"
    "    }"
    "    let best = null; let bestScore = 0;"
    "    document.querySelectorAll('div, aside, nav, ul, section').forEach(el => {"
    "      if (!el.offsetParent) return;"
    "      const overflowY = getComputedStyle(el).overflowY;"
    "      if (overflowY !== 'auto' && overflowY !== 'scroll' && overflowY !== 'overlay') return;"
    "      const extra = el.scrollHeight - el.clientHeight;"
    "      if (extra < 100 || el.clientHeight < 180) return;"
    "      const r = el.getBoundingClientRect();"
    "      if (r.left > window.innerWidth * 0.55) return;"
    "      const score = extra + (r.left < 120 ? 2000 : 0);"
    "      if (score > bestScore) { bestScore = score; best = el; }"
    "    });"
    "    return best;"
    "  };"
    "  collectVisible();"
    "  const scroller = findChatScroller();"
    "  if (scroller && found.size > 0) {"
    "    const origTop = scroller.scrollTop;"
    "    scroller.scrollTop = 0;"
    "    await new Promise(r => setTimeout(r, 180));"
    "    collectVisible();"
    "    let stagnant = 0;"
    "    const step = Math.max(280, Math.floor(scroller.clientHeight * 0.78));"
    "    for (let i = 0; i < 45 && found.size < 600; i++) {"
    "      const beforeSize = found.size;"
    "      const prevTop = scroller.scrollTop;"
    "      scroller.scrollTop = Math.min(scroller.scrollHeight, prevTop + step);"
    "      await new Promise(r => setTimeout(r, 200));"
    "      collectVisible();"
    "      const atBottom = scroller.scrollTop + scroller.clientHeight >= "
    "scroller.scrollHeight - 20;"
    "      if (found.size === beforeSize) { stagnant++; } else { stagnant = 0; }"
    "      if ((atBottom && stagnant >= 1) || stagnant >= 4 || "
    "scroller.scrollTop === prevTop) break;"
    "    }"
    "    scroller.scrollTop = origTop;"
    "  }"
    "  const dialogs = [...found].slice(0, 600);"
    "  const needsLogin = dialogs.length <= 3 && loginRe.test(bodyText);"
    "  return JSON.stringify({"
    "    dialogs: needsLogin ? [] : dialogs,"
    "    needs_login: needsLogin,"
    "    page_title: document.title || '',"
    "    url: location.href || ''"
    "  });"
    "})()"
)


def parse_discover_payload(raw_value: Any) -> dict[str, Any]:
    """
    Parse either a JSON object/list or a double-encoded JSON string (as returned
    by ``@playwright/mcp`` ``browser_evaluate`` wrapped in Markdown).
    """
    if isinstance(raw_value, dict):
        dialogs = [str(x).strip() for x in (raw_value.get("dialogs") or []) if str(x).strip()]
        return {
            "dialogs": list(dict.fromkeys(dialogs)),
            "needs_login": bool(raw_value.get("needs_login")),
            "page_title": str(raw_value.get("page_title") or ""),
            "url": str(raw_value.get("url") or ""),
        }
    if isinstance(raw_value, list):
        return {
            "dialogs": list(dict.fromkeys(str(x).strip() for x in raw_value if str(x).strip())),
            "needs_login": False,
            "page_title": "",
            "url": "",
        }

    text = str(raw_value or "").strip()
    if not text:
        return {"dialogs": [], "needs_login": False, "page_title": "", "url": ""}

    # Try direct JSON decode first (handles JSON string containing JSON!)
    candidates: list[str] = [text]
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("{", "[", '"')):
            candidates.append(stripped)
    # Also extract outer {...} or [...] slice if embedded in markdown prose
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        s_idx = text.find(open_ch)
        e_idx = text.rfind(close_ch)
        if s_idx != -1 and e_idx > s_idx:
            candidates.append(text[s_idx : e_idx + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, str):
            try:
                obj = json.loads(obj)
            except Exception:
                continue
        if isinstance(obj, (dict, list)):
            return parse_discover_payload(obj)

    return {"dialogs": [], "needs_login": False, "page_title": "", "url": ""}


async def discover_dialogs_from_tab(ws_url: str) -> dict[str, Any]:
    """Extract visible + virtual-scrolled chat names & login state from an open tab via CDP."""
    async with websockets.connect(
        ws_url, open_timeout=5, close_timeout=3, max_size=8_000_000
    ) as ws:
        req = {
            "id": 2,
            "method": "Runtime.evaluate",
            "params": {
                "expression": _DISCOVER_DIALOGS_JS,
                "returnByValue": True,
                "awaitPromise": True,
            },
        }
        await ws.send(json.dumps(req))
        for _ in range(25):
            raw = await ws.recv()
            msg = json.loads(raw)
            if msg.get("id") != 2:
                continue
            val = (msg.get("result") or {}).get("result", {}).get("value", "{}")
            return parse_discover_payload(val)
    return {"dialogs": [], "needs_login": False, "page_title": "", "url": ""}


def build_discover_participants_js(
    dialog_name: str,
    *,
    time_window: str = "today",
    since_ts: float = 0.0,
    date_from: str = "",
    date_to: str = "",
) -> str:
    """
    Build an async JS snippet that opens ``dialog_name`` (auto-scrolling virtualized
    sidebars if needed), scrolls up through messages until the requested ``time_window``
    boundary (``today`` | ``date_range`` | ``all`` | ``since_last`` | ``24h`` | ``3d`` |
    ``7d`` | ``last_100``), and strictly collects ONLY messages within the requested date range
    (never leaking older dates into LLM context when strict filtering is requested).
    """
    target_json = json.dumps((dialog_name or "").strip(), ensure_ascii=False)
    window_json = json.dumps((time_window or "today").strip().lower())
    date_from_json = json.dumps((date_from or "").strip())
    date_to_json = json.dumps((date_to or "").strip())
    since_ms = int(max(0.0, float(since_ts or 0.0)) * 1000)
    return (
        "(async () => {"
        f"  const target = ({target_json}).toLowerCase();"
        f"  const timeWindow = {window_json};"
        f"  const dateFromStr = {date_from_json};"
        f"  const dateToStr = {date_to_json};"
        f"  const sinceMs = {since_ms};"
        "  const sleep = ms => new Promise(r => setTimeout(r, ms));"
        "  const found = new Set();"
        "  let openedDialog = '';"
        "  const now = new Date();"
        "  const todayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();"
        "  const todayEnd = todayStart + 86400000 - 1;"
        "  const parseIsoDay = (s, endOfDay) => {"
        "    const m = (s || '').trim().match(/^(\\d{4})-(\\d{2})-(\\d{2})$/);"
        "    if (!m) return null;"
        "    const d = new Date(parseInt(m[1], 10), parseInt(m[2], 10) - 1, parseInt(m[3], 10));"
        "    return endOfDay ? (d.getTime() + 86400000 - 1) : d.getTime();"
        "  };"
        "  let cutoffMs = todayStart;"
        "  let endMs = Infinity;"
        "  let strictDateFilter = true;"
        "  if (timeWindow === 'today') {"
        "    cutoffMs = todayStart; endMs = todayEnd; strictDateFilter = true;"
        "  } else if (timeWindow === 'date_range') {"
        "    const fMs = parseIsoDay(dateFromStr, false);"
        "    const tMs = parseIsoDay(dateToStr, true);"
        "    cutoffMs = fMs !== null ? fMs : todayStart;"
        "    endMs = tMs !== null ? tMs : todayEnd;"
        "    if (endMs < cutoffMs) {"
        "      const tmp = cutoffMs; cutoffMs = endMs; endMs = tmp + 86399999;"
        "    }"
        "    strictDateFilter = true;"
        "  } else if (timeWindow === '24h') {"
        "    cutoffMs = Date.now() - 86400000; strictDateFilter = true;"
        "  } else if (timeWindow === '3d') {"
        "    cutoffMs = todayStart - 2 * 86400000; strictDateFilter = true;"
        "  } else if (timeWindow === '7d') {"
        "    cutoffMs = todayStart - 6 * 86400000; strictDateFilter = true;"
        "  } else if (timeWindow === 'since_last') {"
        "    cutoffMs = sinceMs > 0 ? sinceMs : (Date.now() - 86400000); strictDateFilter = true;"
        "  } else {"
        "    cutoffMs = 0; endMs = Infinity; strictDateFilter = false;"
        "  }"
        "  const fmtDate = (ms) => {"
        "    if (ms === null || ms === undefined || !Number.isFinite(ms)) return '';"
        "    const d = new Date(ms);"
        "    const dd = String(d.getDate()).padStart(2, '0');"
        "    const mm = String(d.getMonth() + 1).padStart(2, '0');"
        "    return dd + '.' + mm + '.' + d.getFullYear();"
        "  };"
        "  const RU_MONTHS = {"
        "    'январь':0,'января':0,'янв':0,"
        "    'февраль':1,'февраля':1,'фев':1,'февр':1,"
        "    'март':2,'марта':2,'мар':2,"
        "    'апрель':3,'апреля':3,'апр':3,"
        "    'май':4,'мая':4,"
        "    'июнь':5,'июня':5,'июн':5,"
        "    'июль':6,'июля':6,'июл':6,"
        "    'август':7,'августа':7,'авг':7,"
        "    'сентябрь':8,'сентября':8,'сен':8,'сент':8,"
        "    'октябрь':9,'октября':9,'окт':9,"
        "    'ноябрь':10,'ноября':10,'ноя':10,'нояб':10,"
        "    'декабрь':11,'декабря':11,'дек':11,"
        "    'january':0,'jan':0,'february':1,'feb':1,'march':2,'mar':2,"
        "    'april':3,'apr':3,'may':4,'june':5,'jun':5,'july':6,'jul':6,"
        "    'august':7,'aug':7,'september':8,'sep':8,'sept':8,"
        "    'october':9,'oct':9,'november':10,'nov':10,'december':11,'dec':11"
        "  };"
        "  const WEEKDAYS = {"
        "    'воскресенье':0,'вс':0,'sunday':0,'sun':0,"
        "    'понедельник':1,'пн':1,'monday':1,'mon':1,"
        "    'вторник':2,'вт':2,'tuesday':2,'tue':2,"
        "    'среда':3,'ср':3,'wednesday':3,'wed':3,"
        "    'четверг':4,'чт':4,'thursday':4,'thu':4,"
        "    'пятница':5,'пт':5,'friday':5,'fri':5,"
        "    'суббота':6,'сб':6,'saturday':6,'sat':6"
        "  };"
        "  const wdPrefRe = /^(?:понедельник|вторник|среда|четверг|пятница|суббота|"
        "воскресенье|пн|вт|ср|чт|пт|сб|вс|mon(?:day)?|tue(?:sday)?|wed(?:nesday)?|"
        "thu(?:rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)[,.\\s]+/i;"
        "  const wdSuffRe = /[,.\\s]+(?:понедельник|вторник|среда|четверг|пятница|суббота|"
        "воскресенье|пн|вт|ср|чт|пт|сб|вс|mon(?:day)?|tue(?:sday)?|wed(?:nesday)?|"
        "thu(?:rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)$/i;"
        "  const parseDateHeaderMs = (txt) => {"
        "    const raw = (txt || '').trim();"
        "    if (!raw || raw.length > 56) return null;"
        "    let s = raw.replace("
        "/^[\\[\\]()—–\\-·•\\s]+|[\\[\\]()—–\\-·•\\s]+$/g, ''"
        ").toLowerCase();"
        "    if (!s) return null;"
        "    if (/^(сегодня|today)$/i.test(s)) return todayStart;"
        "    if (/^(вчера|yesterday)$/i.test(s)) return todayStart - 86400000;"
        "    if (s === 'позавчера') return todayStart - 2 * 86400000;"
        "    if (s in WEEKDAYS) {"
        "      const want = WEEKDAYS[s];"
        "      const cur = now.getDay();"
        "      let diff = (cur - want + 7) % 7;"
        "      if (diff === 0) diff = 7;"
        "      return todayStart - diff * 86400000;"
        "    }"
        "    s = s.replace(wdPrefRe, '').replace(wdSuffRe, '').trim();"
        "    const mIso = s.match(/^(\\d{4})-(\\d{1,2})-(\\d{1,2})$/);"
        "    if (mIso) {"
        "      return new Date("
        "        parseInt(mIso[1], 10), parseInt(mIso[2], 10) - 1, parseInt(mIso[3], 10)"
        "      ).getTime();"
        "    }"
        "    const mDot = s.match(/^(\\d{1,2})[./](\\d{1,2})[./](\\d{2,4})$/);"
        "    if (mDot) {"
        "      let y = parseInt(mDot[3], 10); if (y < 100) y += 2000;"
        "      return new Date(y, parseInt(mDot[2], 10) - 1, parseInt(mDot[1], 10)).getTime();"
        "    }"
        "    const mWord = s.match("
        "      /^(\\d{1,2})\\s+([а-яёa-z]+)\\.?(?:\\s+(\\d{4}))?(?:\\s*(?:г\\.?|года?))?$/i"
        "    );"
        "    if (mWord) {"
        "      const mk = mWord[2].replace(/\\.$/, '');"
        "      if (mk in RU_MONTHS) {"
        "        let y = mWord[3] ? parseInt(mWord[3], 10) : now.getFullYear();"
        "        const d = new Date(y, RU_MONTHS[mk], parseInt(mWord[1], 10));"
        "        if (!mWord[3] && d.getTime() > Date.now() + 86400000) d.setFullYear(y - 1);"
        "        return d.getTime();"
        "      }"
        "    }"
        "    const mEng = s.match(/^([a-z]+)\\.?\\s+(\\d{1,2})(?:,?\\s+(\\d{4}))?$/i);"
        "    if (mEng) {"
        "      const mk = mEng[1].replace(/\\.$/, '');"
        "      if (mk in RU_MONTHS) {"
        "        let y = mEng[3] ? parseInt(mEng[3], 10) : now.getFullYear();"
        "        const d = new Date(y, RU_MONTHS[mk], parseInt(mEng[2], 10));"
        "        if (!mEng[3] && d.getTime() > Date.now() + 86400000) d.setFullYear(y - 1);"
        "        return d.getTime();"
        "      }"
        "    }"
        "    return null;"
        "  };"
        "  if (target) {"
        "    const titleSels = ["
        "      '.ListItem .fullName', '.ListItem .title', '.chatlist-chat .peer-title',"
        "      '[data-testid=\"cell-frame-title\"]', '[class*=\"peer-title\"]',"
        "      '[class*=\"chat-title\"]', '[class*=\"dialog-title\"]',"
        "      '.ListItem', '.chatlist-chat', '[role=\"listitem\"]', '[role=\"row\"]',"
        "      '[role=\"option\"]', '[class*=\"dialog\"]', '[class*=\"chat-item\"]',"
        "      'aside a', 'aside button'"
        "    ];"
        "    const clickTargetOf = (el) => ("
        "      el.closest('a, button, .ListItem-button, .ListItem, .chatlist-chat, "
        "[data-testid=\"cell-frame-container\"], [role=\"listitem\"], [role=\"row\"]') || el"
        "    );"
        "    const findTargetEl = () => {"
        "      let best = null; let exact = false; let title = '';"
        "      for (const s of titleSels) {"
        "        document.querySelectorAll(s).forEach(el => {"
        "          if (!el || !el.offsetParent) return;"
        "          const r = el.getBoundingClientRect();"
        "          if (r.left > window.innerWidth * 0.55 && window.innerWidth > 700) return;"
        "          const txt = (el.innerText || el.getAttribute('aria-label') || '').trim();"
        "          if (!txt) return;"
        "          const lines = txt.split(/\\r?\\n/).map(x => x.trim()).filter(Boolean);"
        "          for (const ln of lines) {"
        "            const low = ln.toLowerCase();"
        "            if (low === target && !exact) {"
        "              best = clickTargetOf(el); exact = true; title = ln; break;"
        "            }"
        "            if (!best && low.includes(target) && ln.length <= 80) {"
        "              best = clickTargetOf(el); title = ln;"
        "            }"
        "          }"
        "        });"
        "        if (exact) break;"
        "      }"
        "      return best ? { el: best, title } : null;"
        "    };"
        "    const findSidebarScroller = () => {"
        "      const prefs = ['.chat-list', '#folders-container .scrollable', '.chatlist-top',"
        "        '[data-testid=\"chat-list\"]', '#pane-side', '[role=\"list\"]',"
        "        'aside [class*=\"scroll\"]', '[class*=\"chat-list\"]'];"
        "      for (const ps of prefs) {"
        "        const el = document.querySelector(ps);"
        "        if (el && el.clientHeight >= 200"
        "            && el.scrollHeight > el.clientHeight + 60) return el;"
        "      }"
        "      let best = null; let bestScore = 0;"
        "      document.querySelectorAll('div, aside, nav, ul, section').forEach(el => {"
        "        if (!el.offsetParent) return;"
        "        const ov = getComputedStyle(el).overflowY;"
        "        if (ov !== 'auto' && ov !== 'scroll' && ov !== 'overlay') return;"
        "        const extra = el.scrollHeight - el.clientHeight;"
        "        if (extra < 80 || el.clientHeight < 220) return;"
        "        const r = el.getBoundingClientRect();"
        "        if (r.left > window.innerWidth * 0.55) return;"
        "        const score = extra + (r.left < 120 ? 2000 : 0);"
        "        if (score > bestScore) { bestScore = score; best = el; }"
        "      });"
        "      return best;"
        "    };"
        "    const setNativeVal = async (inp, val) => {"
        "      inp.click();"
        "      inp.focus();"
        "      await sleep(350);"
        "      try {"
        "        document.execCommand('selectAll', false, null);"
        "        if (document.execCommand('insertText', false, val)) return;"
        "      } catch (e) {}"
        "      const proto = inp.tagName === 'TEXTAREA'"
        "        ? window.HTMLTextAreaElement.prototype"
        "        : window.HTMLInputElement.prototype;"
        "      const desc = Object.getOwnPropertyDescriptor(proto, 'value');"
        "      if (desc && desc.set) desc.set.call(inp, val); else inp.value = val;"
        "      inp.dispatchEvent(new Event('input', { bubbles: true }));"
        "      inp.dispatchEvent(new Event('change', { bubbles: true }));"
        "    };"
        "    const realClick = (el) => {"
        "      const btn = el.querySelector('.ListItem-button, a, button') || el;"
        "      btn.scrollIntoView({ block: 'center' });"
        "      const evOpt = { bubbles: true, cancelable: true, button: 0 };"
        "      btn.dispatchEvent(new MouseEvent('mousedown', evOpt));"
        "      btn.dispatchEvent(new MouseEvent('mouseup', evOpt));"
        "      btn.click();"
        "    };"
        "    let hit = findTargetEl();"
        "    if (!hit) {"
        "      const searchInp = document.querySelector("
        "        '#telegram-search-input, input[type=\"search\"], "
        "input[placeholder*=\"Search\" i], input[placeholder*=\"Поиск\" i]'"
        "      );"
        "      if (searchInp && searchInp.offsetParent) {"
        "        await setNativeVal(searchInp, " + target_json + ");"
        "        await sleep(1600);"
        "        hit = findTargetEl();"
        "      }"
        "    }"
        "    if (!hit) {"
        "      const sc = findSidebarScroller();"
        "      if (sc) {"
        "        const step = Math.max(280, Math.floor(sc.clientHeight * 0.78));"
        "        sc.scrollTop = 0;"
        "        await sleep(180);"
        "        for (let i = 0; i < 65; i++) {"
        "          hit = findTargetEl();"
        "          if (hit) break;"
        "          const prev = sc.scrollTop;"
        "          sc.scrollTop = Math.min(sc.scrollHeight, prev + step);"
        "          await sleep(180);"
        "          if (sc.scrollTop === prev) break;"
        "        }"
        "      }"
        "    }"
        "    if (hit && hit.el) {"
        "      openedDialog = hit.title;"
        "      realClick(hit.el);"
        "      await sleep(2500);"
        "    }"
        "  }"
        "  const authorSels = ["
        "    '.message-title', '.peer-title', '.sender-title', '.Message .message-title-name',"
        "    '.bubble .name', '[data-testid=\"msg-meta\"]', '[data-testid*=\"author\"]',"
        "    '[data-testid*=\"sender\"]', '[class*=\"sender\"]', '[class*=\"author\"]',"
        "    '[class*=\"MessageSender\"]', '[class*=\"peer-name\"]', '[class*=\"member-name\"]',"
        "    '[class*=\"participant\"]', '[class*=\"user-title\"]', '[class*=\"fullName\"]'"
        "  ];"
        "  const skipRe = /^(поиск|search|настройки|settings|архив|archive|меню|menu|чаты|chats|"
        "контакты|звонки|участники|members|подписчики|subscribers|информация|info|закрыть|close|"
        "переслано|forwarded|вы|you|вчера|сегодня|yesterday|today|online|"
        "в сети|был\\(а\\)|last seen|\\d{1,2}[:.]\\d{2}|\\d+)$/i;"
        "  const collectedMsgs = new Map();"
        "  let oldestSeenMs = Infinity;"
        "  let newestSeenMs = 0;"
        "  let sawAnyDate = false;"
        "  const collectStep = () => {"
        "    const winMid = window.innerWidth * 0.22;"
        "    for (const s of authorSels) {"
        "      document.querySelectorAll(s).forEach(el => {"
        "        if (!el || !el.offsetParent) return;"
        "        const rect = el.getBoundingClientRect();"
        "        if (rect.left < winMid && window.innerWidth > 700) return;"
        "        const raw = (el.innerText || el.getAttribute('aria-label') || '').trim();"
        "        if (!raw) return;"
        "        const line = raw.split(/\\r?\\n/).map(x => x.trim())"
        "          .find(x => x.length >= 2 && x.length <= 64 && !skipRe.test(x));"
        "        if (!line || skipRe.test(line) || /^https?:\\/\\//i.test(line)) return;"
        "        found.add(line);"
        "      });"
        "    }"
        "    const daySels = '.sticky-date, .date-group-title, .bubbles-date-group .service, "
        "[data-testid=\"msg-day\"], [data-testid*=\"date\" i], [class*=\"date-divider\" i], "
        "[class*=\"dateSeparator\" i], [class*=\"sticky-date\" i]';"
        "    document.querySelectorAll(daySels).forEach(el => {"
        "      const ms = parseDateHeaderMs(el.innerText || '');"
        "      if (ms !== null) {"
        "        sawAnyDate = true;"
        "        if (ms < oldestSeenMs) oldestSeenMs = ms;"
        "        if (ms > newestSeenMs) newestSeenMs = ms;"
        "      }"
        "    });"
        "    const msgSels = '[data-message-id], .Message, .bubble[data-mid], "
        "[data-testid=\"msg-container\"], [class*=\"message-list-item\"]';"
        "    let curDayMs = null;"
        "    let curDayLabel = '';"
        "    const mainRoot = document.querySelector("
        "      '#MiddleColumn, .MessageList, .bubbles, main, [role=\"main\"]'"
        "    );"
        "    let domMatchedCount = 0;"
        "    if (mainRoot) {"
        "      mainRoot.querySelectorAll(daySels + ', ' + msgSels).forEach(el => {"
        "        if (el.matches(daySels)) {"
        "          const rawHdr = (el.innerText || '').trim();"
        "          const dms = parseDateHeaderMs(rawHdr);"
        "          if (dms !== null) { curDayMs = dms; curDayLabel = fmtDate(dms); }"
        "          else if (rawHdr && rawHdr.length <= 32) { curDayLabel = rawHdr; }"
        "          return;"
        "        }"
        "        domMatchedCount++;"
        "        const tsAttr = el.getAttribute('data-timestamp') || el.getAttribute('data-ts');"
        "        let msgMs = curDayMs;"
        "        let msgDateLbl = curDayLabel;"
        "        if (msgMs === null) {"
        "          const grp = el.closest('.message-date-group, .bubbles-date-group');"
        "          const hdr = grp ? grp.querySelector(daySels) : null;"
        "          if (hdr) {"
        "            const hTxt = (hdr.innerText || '').trim();"
        "            const hMs = parseDateHeaderMs(hTxt);"
        "            if (hMs !== null) { msgMs = hMs; msgDateLbl = fmtDate(hMs); }"
        "            else if (hTxt && hTxt.length <= 32) { msgDateLbl = hTxt; }"
        "          }"
        "        }"
        "        if (tsAttr && /^\\d{9,13}$/.test(tsAttr)) {"
        "          const n = parseInt(tsAttr, 10);"
        "          msgMs = n < 1e11 ? n * 1000 : n;"
        "          msgDateLbl = fmtDate(msgMs);"
        "        }"
        "        if (msgMs === null) {"
        "          const tm = el.querySelector("
        "            'time[datetime], .message-time[title], [title*=\"202\"]'"
        "          );"
        "          const dtRaw = tm"
        "            ? (tm.getAttribute('datetime') || tm.getAttribute('title') || '')"
        "            : '';"
        "          const parsed = dtRaw ? Date.parse(dtRaw) : NaN;"
        "          if (Number.isFinite(parsed) && parsed > 1e12) {"
        "            msgMs = parsed; msgDateLbl = fmtDate(parsed);"
        "          }"
        "        }"
        "        if (msgMs !== null) {"
        "          sawAnyDate = true;"
        "          if (msgMs < oldestSeenMs) oldestSeenMs = msgMs;"
        "          if (msgMs > newestSeenMs) newestSeenMs = msgMs;"
        "        }"
        "        const txt = (el.innerText || '').trim();"
        "        if (!txt || txt.length < 2) return;"
        "        const key = el.getAttribute('data-message-id') || el.getAttribute('data-mid')"
        "          || txt.slice(0, 80);"
        "        if (!collectedMsgs.has(key)) {"
        "          collectedMsgs.set(key, { text: txt, ms: msgMs, dateLbl: msgDateLbl });"
        "        } else if (msgDateLbl && !collectedMsgs.get(key).dateLbl) {"
        "          const prevItem = collectedMsgs.get(key);"
        "          prevItem.ms = msgMs;"
        "          prevItem.dateLbl = msgDateLbl;"
        "        }"
        "      });"
        "      if (domMatchedCount === 0) {"
        "        const lines = (mainRoot.innerText || '').split(/\\r?\\n/)"
        "          .map(x => x.trim()).filter(Boolean);"
        "        let secMs = null; let secLbl = ''; let buf = [];"
        "        const flushSec = () => {"
        "          if (secMs !== null && buf.length > 0) {"
        "            const blockTxt = buf.join('\\n').trim();"
        "            const key = 'txt|' + secLbl + '|' + blockTxt.slice(0, 80);"
        "            if (blockTxt.length >= 2 && !collectedMsgs.has(key)) {"
        "              collectedMsgs.set(key, { text: blockTxt, ms: secMs, dateLbl: secLbl });"
        "            }"
        "          }"
        "          buf = [];"
        "        };"
        "        for (const ln of lines) {"
        "          const dms = parseDateHeaderMs(ln);"
        "          if (dms !== null) {"
        "            flushSec();"
        "            secMs = dms; secLbl = fmtDate(dms);"
        "            sawAnyDate = true;"
        "            if (dms < oldestSeenMs) oldestSeenMs = dms;"
        "            if (dms > newestSeenMs) newestSeenMs = dms;"
        "            continue;"
        "          }"
        "          if (secMs !== null) buf.push(ln);"
        "        }"
        "        flushSec();"
        "      }"
        "    }"
        "  };"
        "  const findMsgScroller = () => {"
        "    const prefs = ['.MessageList', '.bubbles-inner',"
        "      '[data-testid=\"conversation-panel-messages\"]',"
        "      '[class*=\"messages\"]', '[class*=\"history\"]', 'main [class*=\"scroll\"]'];"
        "    for (const ps of prefs) {"
        "      const el = document.querySelector(ps);"
        "      if (el && el.scrollHeight > el.clientHeight + 50) return el;"
        "    }"
        "    let best = null; let bestH = 0;"
        "    document.querySelectorAll('div, main, section').forEach(el => {"
        "      if (!el.offsetParent) return;"
        "      const ov = getComputedStyle(el).overflowY;"
        "      if (ov !== 'auto' && ov !== 'scroll' && ov !== 'overlay') return;"
        "      const r = el.getBoundingClientRect();"
        "      if (r.left < window.innerWidth * 0.22 || r.width < 260) return;"
        "      const extra = el.scrollHeight - el.clientHeight;"
        "      if (extra > 80 && el.clientHeight > bestH) { bestH = el.clientHeight; best = el; }"
        "    });"
        "    return best;"
        "  };"
        "  collectStep();"
        "  const sc = findMsgScroller();"
        "  if (sc) {"
        "    const orig = sc.scrollTop;"
        "    const step = Math.max(340, Math.floor(sc.clientHeight * 0.85));"
        "    const maxSteps = (timeWindow === 'date_range' || timeWindow === '7d') ? 45 "
        ": (timeWindow === '3d' ? 28 : 20);"
        "    for (let i = 0; i < maxSteps && collectedMsgs.size < 360; i++) {"
        "      if (strictDateFilter && newestSeenMs > 0 && newestSeenMs < cutoffMs) break;"
        "      if (cutoffMs > 0 && oldestSeenMs < cutoffMs - 86400000) break;"
        "      if ((timeWindow === 'last_100' || timeWindow === 'all')"
        "          && collectedMsgs.size >= 160) break;"
        "      const prev = sc.scrollTop;"
        "      sc.scrollTop = Math.max(0, prev - step);"
        "      await sleep(230);"
        "      collectStep();"
        "      if (sc.scrollTop === prev) break;"
        "    }"
        "    sc.scrollTop = orig;"
        "  }"
        "  const kept = [];"
        "  for (const item of collectedMsgs.values()) {"
        "    if (strictDateFilter) {"
        "      if (item.ms !== null) {"
        "        if (item.ms < cutoffMs || item.ms > endMs) continue;"
        "      } else if (sawAnyDate) {"
        "        continue;"
        "      }"
        "    }"
        "    const dTag = item.dateLbl || (item.ms !== null ? fmtDate(item.ms) : '');"
        "    kept.push((dTag ? '[' + dTag + '] ' : '') + item.text);"
        "  }"
        "  let messagesText = '';"
        "  if (kept.length > 0) {"
        "    const slice = timeWindow === 'last_100' ? kept.slice(-100) : kept;"
        "    messagesText = slice.join('\\n---\\n').slice(-16000);"
        "  } else if (!strictDateFilter) {"
        "    const mainEl = document.querySelector("
        "      '#MiddleColumn, .MessageList, .bubbles, main, [role=\"main\"]'"
        "    );"
        "    messagesText = mainEl ? (mainEl.innerText || '').slice(-10000) : '';"
        "  }"
        "  return JSON.stringify({"
        "    opened_dialog: openedDialog,"
        "    found_dialog: Boolean(openedDialog),"
        "    participants: [...found].slice(0, 300),"
        "    messages_excerpt: messagesText,"
        "    collected_count: kept.length,"
        "    total_seen_count: collectedMsgs.size,"
        "    latest_msg_date: newestSeenMs > 0 ? fmtDate(newestSeenMs) : '',"
        "    time_window: timeWindow"
        "  });"
        "})()"
    )


def parse_participants_payload(raw_value: Any) -> dict[str, Any]:
    """Parse JSON or double-encoded Markdown JSON from ``build_discover_participants_js``."""
    if isinstance(raw_value, dict):
        items = [str(x).strip() for x in (raw_value.get("participants") or []) if str(x).strip()]
        opened = str(raw_value.get("opened_dialog") or "")
        return {
            "opened_dialog": opened,
            "found_dialog": bool(raw_value.get("found_dialog", bool(opened))),
            "participants": list(dict.fromkeys(items)),
            "messages_excerpt": str(raw_value.get("messages_excerpt") or ""),
            "collected_count": int(raw_value.get("collected_count") or 0),
            "total_seen_count": int(raw_value.get("total_seen_count") or 0),
            "latest_msg_date": str(raw_value.get("latest_msg_date") or ""),
            "time_window": str(raw_value.get("time_window") or "today"),
        }
    text = str(raw_value or "").strip()
    if not text:
        return {
            "opened_dialog": "",
            "found_dialog": False,
            "participants": [],
            "messages_excerpt": "",
            "collected_count": 0,
            "total_seen_count": 0,
            "latest_msg_date": "",
            "time_window": "today",
        }

    candidates: list[str] = [text]
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(("{", '"')):
            candidates.append(s)
    s_i = text.find("{")
    e_i = text.rfind("}")
    if s_i != -1 and e_i > s_i:
        candidates.append(text[s_i : e_i + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, str):
            try:
                obj = json.loads(obj)
            except Exception:
                continue
        if isinstance(obj, dict):
            return parse_participants_payload(obj)
    return {
        "opened_dialog": "",
        "found_dialog": False,
        "participants": [],
        "messages_excerpt": "",
        "collected_count": 0,
        "time_window": "today",
    }


async def discover_participants_from_tab(
    ws_url: str,
    dialog_name: str,
    *,
    time_window: str = "today",
    since_ts: float = 0.0,
    date_from: str = "",
    date_to: str = "",
) -> dict[str, Any]:
    """Open ``dialog_name`` inside a tab via CDP and collect time-filtered messages/authors."""
    expr = build_discover_participants_js(
        dialog_name,
        time_window=time_window,
        since_ts=since_ts,
        date_from=date_from,
        date_to=date_to,
    )
    async with websockets.connect(
        ws_url, open_timeout=5, close_timeout=3, max_size=8_000_000
    ) as ws:
        req = {
            "id": 3,
            "method": "Runtime.evaluate",
            "params": {"expression": expr, "returnByValue": True, "awaitPromise": True},
        }
        await ws.send(json.dumps(req))
        for _ in range(30):
            raw = await ws.recv()
            msg = json.loads(raw)
            if msg.get("id") != 3:
                continue
            val = (msg.get("result") or {}).get("result", {}).get("value", "{}")
            return parse_participants_payload(val)
    return {
        "opened_dialog": dialog_name,
        "found_dialog": False,
        "participants": [],
        "messages_excerpt": "",
        "collected_count": 0,
        "time_window": time_window,
    }


def get_cdp_launch_hint(cdp_port: int = 9222) -> dict[str, Any]:
    """Return cross-platform command hint to launch user's normal browser with CDP enabled."""
    if sys.platform.startswith("win"):
        cmd = (
            f'chrome.exe --remote-debugging-port={cdp_port} '
            f'(или msedge.exe --remote-debugging-port={cdp_port})'
        )
    else:
        cmd = f"google-chrome --remote-debugging-port={cdp_port}"
    return {
        "port": cdp_port,
        "command_hint": cmd,
        "explanation": (
            "Запусти свой обычный Chrome/Edge с этим флагом (предварительно закрыв старые окна "
            "браузера) — тогда AIFriend сможет мгновенно читать текст уже открытых вкладок "
            "(MAX, Telegram, WhatsApp и др.) БЕЗ повторной авторизации и БЕЗ скриншотов!"
        ),
    }


def launch_browser_with_cdp(cdp_port: int = 9222) -> dict[str, Any]:
    """Launch user's Chrome/Edge with --remote-debugging-port enabled (Windows + Linux)."""
    exe: str | None = None
    if sys.platform.startswith("win"):
        bases = [
            os.environ.get("PROGRAMFILES", r"C:\Program Files"),
            os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
            os.environ.get("LOCALAPPDATA", ""),
        ]
        rels = (
            r"Google\Chrome\Application\chrome.exe",
            r"Microsoft\Edge\Application\msedge.exe",
            r"BraveSoftware\Brave-Browser\Application\brave.exe",
        )
        for base in bases:
            if not base:
                continue
            for rel in rels:
                cand = Path(base) / rel
                if cand.is_file():
                    exe = str(cand)
                    break
            if exe:
                break
    else:
        for cand_name in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
            found = shutil.which(cand_name)
            if found:
                exe = found
                break

    if not exe:
        raise RuntimeError("Не найден Chrome / Edge / Chromium для запуска с CDP.")

    subprocess.Popen(
        [exe, f"--remote-debugging-port={cdp_port}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return {
        "ok": True,
        "browser": Path(exe).name,
        "port": cdp_port,
        "message": (
            f"Запущен {Path(exe).name} с портом CDP {cdp_port}. "
            "Важно: если браузер уже был открыт ранее без этого флага, закрой старые окна "
            "браузера и нажми эту кнопку снова, чтобы порт 9222 активировался."
        ),
    }
