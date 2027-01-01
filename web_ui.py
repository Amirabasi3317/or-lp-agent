"""Lightweight zero-dependency local Web UI for OR LP Modeling Agent.

Styled with the Oxford Sapphire & Royal Cobalt (Light) / Midnight (Dark)
academic RTL Persian design system, with Phase 2 SciPy HiGHS solver output
and sensitivity analysis.

Run:
    python web_ui.py
Then open http://127.0.0.1:8000 (opens automatically in your browser).
"""

from __future__ import annotations

import base64
import json
import mimetypes
import re
import tempfile
import threading
import traceback
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from agnostic_agent import AgnosticLPAgent
from agnostic_agent.config import load_provider_configs
from core.formatter import format_lp_json

PROJECT_ROOT = Path(__file__).resolve().parent
EXAMPLES_DIR = PROJECT_ROOT / "examples"
OUTPUTS_DIR = PROJECT_ROOT / "agnostic_agent" / "outputs"

ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}


def _safe_stem(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_\-\u0600-\u06FF]+", "_", name).strip("_")
    return stem[:60] or "web_problem"


def _load_examples() -> list[dict]:
    if not EXAMPLES_DIR.exists():
        return []
    items = []
    for path in sorted(EXAMPLES_DIR.glob("*.txt")):
        items.append(
            {
                "name": path.name,
                "stem": path.stem,
                "text": path.read_text(encoding="utf-8"),
            }
        )
    return items


def _get_config_summary() -> dict:
    try:
        configs = load_provider_configs()
        return {
            "chain": [
                {
                    "label": c.label,
                    "provider": c.provider,
                    "model": c.model,
                    "timeout": c.timeout,
                    "supports_vision": c.supports_vision,
                    "max_iterations": c.max_iterations,
                }
                for c in configs
            ]
        }
    except Exception as exc:
        return {"chain": [], "error": str(exc)}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="fa" dir="rtl" data-theme="sapphire">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>OR LP Agent — مدل‌سازی و حل بهینه‌سازی خطی</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/vazirmatn@33.003/Vazirmatn-font-face.css" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
  <style>
    /* Oxford Sapphire & Royal Cobalt (Light Default) */
    :root, html[data-theme="sapphire"] {
      --bg: #DCE6F5;
      --rail: #D0DDF0;
      --surface: #EDF3FC;
      --card: #FFFFFF;
      --shell: #0F294A;
      --shell-ink: #EDF3FC;
      --cta: #1D4ED8;
      --cta-hover: #1E40AF;
      --ink: #0F1E33;
      --muted: #4E627D;
      --border: #C2D3EB;
      --code-bg: #0F1E33;
      --code-ink: #E2ECF8;
      --ok-bg: #E6F6EF;
      --ok-ink: #0E6B46;
      --ok-border: #A7DFC5;
      --warn-bg: #FEF4E2;
      --warn-ink: #9A5508;
      --warn-border: #F4D19B;
      --err-bg: #FDECEC;
      --err-ink: #B42318;
      --err-border: #F7C1C1;
      --pill-violet-bg: #EFEAFF;
      --pill-violet-ink: #5B21B6;
      --pill-teal-bg: #E6F4F6;
      --pill-teal-ink: #115E6B;
      --shadow: 0 2px 8px rgba(15, 41, 74, 0.08), 0 1px 2px rgba(15, 41, 74, 0.05);
    }

    /* Midnight Navy (Dark) */
    html[data-theme="midnight"] {
      --bg: #0B1220;
      --rail: #101B2E;
      --surface: #142238;
      --card: #16263F;
      --shell: #091324;
      --shell-ink: #ECF3FC;
      --cta: #2563EB;
      --cta-hover: #3B82F6;
      --ink: #ECF3FC;
      --muted: #9DB5D1;
      --border: #243855;
      --code-bg: #091324;
      --code-ink: #DCE8F7;
      --ok-bg: rgba(16, 185, 129, 0.14);
      --ok-ink: #6EE7B7;
      --ok-border: rgba(16, 185, 129, 0.35);
      --warn-bg: rgba(245, 158, 11, 0.14);
      --warn-ink: #FCD34D;
      --warn-border: rgba(245, 158, 11, 0.35);
      --err-bg: rgba(239, 68, 68, 0.15);
      --err-ink: #FCA5A5;
      --err-border: rgba(239, 68, 68, 0.38);
      --pill-violet-bg: rgba(139, 92, 246, 0.18);
      --pill-violet-ink: #C4B5FD;
      --pill-teal-bg: rgba(20, 184, 166, 0.16);
      --pill-teal-ink: #5EEAD4;
      --shadow: 0 4px 14px rgba(0, 0, 0, 0.32);
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Vazirmatn", "Segoe UI", Tahoma, Arial, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.65;
      min-height: 100vh;
    }
    .font-mono, code, pre {
      font-family: "Vazirmatn", "Consolas", "Courier New", monospace;
    }
    input::placeholder, textarea::placeholder {
      font-family: "Vazirmatn", "Segoe UI", Tahoma, sans-serif;
      unicode-bidi: plaintext;
    }
    .tabular-nums { font-variant-numeric: tabular-nums; }
    .ltr-tok {
      direction: ltr;
      display: inline-block;
      unicode-bidi: isolate;
      white-space: nowrap;
    }

    /* Shell Header */
    header {
      background: var(--shell);
      color: var(--shell-ink);
      padding: 12px 24px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      position: sticky;
      top: 0;
      z-index: 30;
      box-shadow: 0 2px 10px rgba(9, 19, 36, 0.25);
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .brand-icon {
      width: 34px;
      height: 34px;
      border-radius: 9px;
      background: var(--cta);
      display: grid;
      place-items: center;
      flex-shrink: 0;
    }
    .brand-title {
      margin: 0;
      font-size: 16px;
      font-weight: 700;
      line-height: 1.3;
    }
    .brand-sub {
      font-size: 11px;
      color: #9DB5D1;
      direction: ltr;
      text-align: right;
    }
    .header-actions {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    .chain-pill {
      font-size: 11px;
      color: #C7D8EE;
      background: rgba(255, 255, 255, 0.08);
      border: 1px solid rgba(255, 255, 255, 0.14);
      padding: 5px 12px;
      border-radius: 999px;
      direction: ltr;
      max-width: 440px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .theme-btn {
      background: rgba(255, 255, 255, 0.1);
      color: var(--shell-ink);
      border: 1px solid rgba(255, 255, 255, 0.18);
      border-radius: 8px;
      padding: 6px 11px;
      font-size: 12px;
      font-family: inherit;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }
    .theme-btn:hover { background: rgba(255, 255, 255, 0.18); }

    /* Layout */
    main {
      max-width: 1460px;
      margin: 20px auto;
      padding: 0 20px 44px;
      display: grid;
      grid-template-columns: minmax(340px, 440px) 1fr;
      gap: 20px;
      align-items: start;
    }
    @media (max-width: 980px) {
      main { grid-template-columns: 1fr; padding: 0 14px 36px; }
    }

    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      box-shadow: var(--shadow);
      overflow: hidden;
    }
    .card-header {
      padding: 13px 18px;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      font-weight: 700;
      font-size: 14px;
    }
    .card-body { padding: 18px; }

    /* Inputs */
    .field { margin-bottom: 15px; }
    .field:last-child { margin-bottom: 0; }
    label {
      display: block;
      font-size: 12.5px;
      font-weight: 600;
      margin-bottom: 6px;
      color: var(--ink);
    }
    select, textarea {
      width: 100%;
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 9px 12px;
      font-family: inherit;
      font-size: 13px;
      color: var(--ink);
      background: var(--card);
      transition: border-color 0.15s, box-shadow 0.15s;
    }
    select:focus, textarea:focus {
      outline: none;
      border-color: var(--cta);
      box-shadow: 0 0 0 3px rgba(29, 78, 216, 0.16);
    }
    textarea {
      min-height: 200px;
      resize: vertical;
      line-height: 1.7;
    }
    .ltr-input { direction: ltr; text-align: left; }

    .source-pills {
      display: flex;
      gap: 4px;
      margin-bottom: 14px;
      background: var(--rail);
      padding: 4px;
      border-radius: 10px;
      border: 1px solid var(--border);
    }
    .source-pill {
      flex: 1;
      text-align: center;
      padding: 7px 8px;
      border-radius: 7px;
      font-size: 12.5px;
      font-weight: 600;
      background: transparent;
      color: var(--muted);
      border: none;
      font-family: inherit;
      cursor: pointer;
    }
    .source-pill.active {
      background: var(--card);
      color: var(--cta);
      box-shadow: 0 1px 2px rgba(15, 41, 74, 0.1);
    }

    .btn-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    button {
      font-family: inherit;
      cursor: pointer;
      border: 1px solid transparent;
      border-radius: 9px;
      padding: 9px 16px;
      font-size: 13px;
      font-weight: 600;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      transition: background 0.15s, border-color 0.15s, opacity 0.15s;
    }
    .btn-primary { background: var(--cta); color: #fff; flex: 1; padding: 11px 18px; }
    .btn-primary:hover:not(:disabled) { background: var(--cta-hover); }
    .btn-primary:disabled { opacity: 0.6; cursor: not-allowed; }
    .btn-secondary {
      background: var(--surface);
      border-color: var(--border);
      color: var(--ink);
    }
    .btn-secondary:hover { background: var(--rail); }
    .btn-sm { padding: 5px 10px; font-size: 11.5px; border-radius: 7px; }

    .dropzone {
      border: 1.5px dashed var(--border);
      border-radius: 10px;
      padding: 14px;
      text-align: center;
      background: var(--surface);
      color: var(--muted);
      font-size: 12px;
      cursor: pointer;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 5px;
    }
    .dropzone:hover { border-color: var(--cta); color: var(--cta); }
    .preview-list { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
    .preview-item {
      position: relative;
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
      width: 78px;
      height: 78px;
      background: var(--surface);
    }
    .preview-item img { width: 100%; height: 100%; object-fit: cover; }
    .preview-remove {
      position: absolute;
      top: 3px;
      left: 3px;
      background: rgba(15, 30, 51, 0.85);
      color: #fff;
      border: none;
      border-radius: 999px;
      width: 20px;
      height: 20px;
      padding: 0;
      font-size: 12px;
    }

    .check-row {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 12.5px;
      color: var(--muted);
      margin-bottom: 10px;
      cursor: pointer;
    }
    .check-row input { width: auto; accent-color: var(--cta); }

    /* Tabs */
    .tabs {
      display: flex;
      gap: 4px;
      border-bottom: 1px solid var(--border);
      padding: 0 12px;
      background: var(--surface);
      overflow-x: auto;
    }
    .tab-btn {
      background: transparent;
      border: none;
      border-bottom: 2.5px solid transparent;
      border-radius: 0;
      padding: 12px 14px;
      font-size: 13px;
      color: var(--muted);
      white-space: nowrap;
    }
    .tab-btn.active {
      color: var(--cta);
      border-bottom-color: var(--cta);
    }

    /* Badges & Stamps */
    .meta-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 16px;
      align-items: center;
    }
    .stamp {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-size: 11.5px;
      font-weight: 700;
      padding: 4px 10px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--ink);
    }
    .stamp-ok { background: var(--ok-bg); color: var(--ok-ink); border-color: var(--ok-border); }
    .stamp-warn { background: var(--warn-bg); color: var(--warn-ink); border-color: var(--warn-border); }
    .stamp-err { background: var(--err-bg); color: var(--err-ink); border-color: var(--err-border); }
    .stamp-violet { background: var(--pill-violet-bg); color: var(--pill-violet-ink); border-color: transparent; }
    .stamp-teal { background: var(--pill-teal-bg); color: var(--pill-teal-ink); border-color: transparent; }

    /* Result Sections */
    .section-box {
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 15px 17px;
      margin-bottom: 14px;
      background: var(--card);
    }
    .section-box h3 {
      margin: 0 0 10px;
      font-size: 14px;
      font-weight: 700;
      color: var(--ink);
      border-bottom: 1px solid var(--border);
      padding-bottom: 7px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 10px;
      margin-bottom: 14px;
    }
    .kpi {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 13px;
    }
    .kpi-label { font-size: 11px; color: var(--muted); font-weight: 600; }
    .kpi-value { font-size: 18px; font-weight: 700; margin-top: 2px; direction: ltr; text-align: right; }

    .math-block {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 12px 14px;
      direction: ltr;
      text-align: left;
      overflow-x: auto;
      font-size: 13.5px;
      margin: 6px 0;
    }

    .table-wrap { overflow-x: auto; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12.5px;
    }
    th, td {
      border: 1px solid var(--border);
      padding: 8px 10px;
      text-align: right;
      vertical-align: top;
    }
    th {
      background: var(--surface);
      font-weight: 700;
      white-space: nowrap;
    }
    td.ltr, th.ltr { direction: ltr; text-align: left; }
    code {
      background: var(--surface);
      border: 1px solid var(--border);
      padding: 1px 6px;
      border-radius: 5px;
      font-size: 12px;
      direction: ltr;
      unicode-bidi: isolate;
    }
    pre.code-out {
      direction: ltr;
      text-align: left;
      background: var(--code-bg);
      color: var(--code-ink);
      padding: 16px;
      border-radius: 10px;
      overflow: auto;
      font-size: 12.5px;
      line-height: 1.55;
      max-height: 680px;
      white-space: pre-wrap;
      word-break: break-word;
      margin: 0;
    }

    .status-box {
      padding: 13px 16px;
      border-radius: 10px;
      font-size: 13px;
      margin-bottom: 14px;
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .status-loading {
      background: var(--surface);
      border: 1px solid var(--cta);
      color: var(--ink);
    }
    .status-error {
      background: var(--err-bg);
      border: 1px solid var(--err-border);
      color: var(--err-ink);
    }
    .spinner {
      width: 18px;
      height: 18px;
      border: 2.5px solid var(--border);
      border-top-color: var(--cta);
      border-radius: 50%;
      animation: spin 0.8s linear infinite;
      flex-shrink: 0;
    }
    @keyframes spin { to { transform: rotate(360deg); } }

    .empty-state {
      text-align: center;
      padding: 58px 20px;
      color: var(--muted);
    }
    .issue-item {
      padding: 9px 12px;
      border-radius: 8px;
      margin-bottom: 8px;
      font-size: 12.5px;
      border: 1px solid var(--border);
    }
    .issue-error { background: var(--err-bg); border-color: var(--err-border); color: var(--err-ink); }
    .issue-warning { background: var(--warn-bg); border-color: var(--warn-border); color: var(--warn-ink); }
    .hidden { display: none !important; }
    .toast {
      position: fixed;
      bottom: 20px;
      left: 20px;
      background: var(--shell);
      color: var(--shell-ink);
      padding: 9px 16px;
      border-radius: 9px;
      font-size: 12.5px;
      font-weight: 600;
      box-shadow: var(--shadow);
      z-index: 50;
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="brand-icon" aria-hidden="true">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M3 3v18h18"/>
          <path d="M7 15l4-5 4 3 5-7"/>
        </svg>
      </div>
      <div>
        <h1 class="brand-title">سامانه مدل‌سازی و حل برنامه‌ریزی خطی</h1>
        <div class="brand-sub">OR LP Agent · SciPy HiGHS Solver</div>
      </div>
    </div>
    <div class="header-actions">
      <div id="chainInfo" class="chain-pill">Loading...</div>
      <button id="btnTheme" class="theme-btn" type="button" aria-label="تغییر تم">
        <svg id="themeIcon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>
        </svg>
        <span id="themeLabel">حالت تیره</span>
      </button>
    </div>
  </header>

  <main>
    <!-- Input Panel -->
    <section class="card">
      <div class="card-header">
        <span>ورودی صورت‌مسئله</span>
        <button id="btnClear" class="btn-secondary btn-sm" type="button">پاک کردن</button>
      </div>
      <div class="card-body">
        <div class="source-pills">
          <button class="source-pill active" data-src="manual" type="button">متن / فایل</button>
          <button class="source-pill" data-src="examples" type="button">مثال‌های آماده</button>
        </div>

        <div id="srcExamples" class="field hidden">
          <label for="exampleSelect">انتخاب از پوشه examples/</label>
          <select id="exampleSelect"></select>
        </div>

        <div class="field">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; gap:6px;">
            <label for="problemText" style="margin:0;">صورت مسئله (فارسی یا انگلیسی)</label>
            <div style="display:flex; gap:6px;">
              <button id="btnDirToggle" class="btn-secondary btn-sm" type="button">RTL / LTR</button>
              <button id="btnLoadFile" class="btn-secondary btn-sm" type="button">فایل .md / .txt</button>
              <input id="textFileInput" type="file" accept=".txt,.md,.markdown" class="hidden" />
            </div>
          </div>
          <textarea id="problemText" placeholder="صورت مسئله بهینه‌سازی خطی را اینجا بنویس یا فایل Markdown/متنی یا تصویر آپلود کن..."></textarea>
        </div>

        <div class="field">
          <label>تصویر صورت‌مسئله (اختیاری — PNG / JPG / WEBP)</label>
          <div id="dropzone" class="dropzone">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
              <rect x="3" y="3" width="18" height="18" rx="2"/>
              <circle cx="8.5" cy="8.5" r="1.5"/>
              <path d="M21 15l-5-5L5 21"/>
            </svg>
            <span>کلیک کن یا تصویر را اینجا بکش و رها کن</span>
          </div>
          <input id="imageInput" type="file" accept=".png,.jpg,.jpeg,.webp,.gif,.bmp,image/*" multiple class="hidden" />
          <div id="previewList" class="preview-list"></div>
        </div>

        <label class="check-row">
          <input id="solveToggle" type="checkbox" checked />
          <span>اجرای حل عددی و تحلیل حساسیت (<code>SciPy HiGHS</code>)</span>
        </label>
        <label class="check-row">
          <input id="saveOutputs" type="checkbox" checked />
          <span>ذخیره خروجی در <code>agnostic_agent/outputs/</code></span>
        </label>

        <div class="btn-row" style="margin-top: 12px;">
          <button id="btnRun" class="btn-primary" type="button">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
              <polygon points="5 3 19 12 5 21 5 3"/>
            </svg>
            <span>مدل‌سازی و حل مسئله</span>
          </button>
        </div>
      </div>
    </section>

    <!-- Output Panel -->
    <section class="card">
      <div class="tabs">
        <button class="tab-btn active" data-tab="rendered" type="button">مدل و پاسخ نهایی</button>
        <button class="tab-btn" data-tab="solver" type="button">تحلیل حساسیت</button>
        <button class="tab-btn" data-tab="markdown" type="button">Markdown</button>
        <button class="tab-btn" data-tab="json" type="button">JSON</button>
      </div>

      <div class="card-body">
        <div id="statusBox" class="hidden"></div>

        <div id="tab-rendered">
          <div id="emptyState" class="empty-state">
            <svg width="42" height="42" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" style="opacity:0.6; margin-bottom:10px;">
              <path d="M12 2L2 7l10 5 10-5-10-5z"/>
              <path d="M2 17l10 5 10-5"/>
              <path d="M2 12l10 5 10-5"/>
            </svg>
            <div style="font-weight:700; margin-bottom:4px; color:var(--ink);">آماده دریافت صورت‌مسئله</div>
            <div style="font-size:12.5px;">متن فارسی یا انگلیسی وارد کن، فایل <code>.md</code> بارگذاری کن یا تصویر سوال را بکش و رها کن.</div>
          </div>
          <div id="renderedContent" class="hidden"></div>
        </div>

        <div id="tab-solver" class="hidden">
          <div id="solverContent" class="empty-state">هنوز پاسخی حل نشده است.</div>
        </div>

        <div id="tab-markdown" class="hidden">
          <div class="btn-row" style="margin-bottom: 10px;">
            <button id="btnCopyMd" class="btn-secondary btn-sm" type="button">کپی Markdown</button>
            <button id="btnDownloadMd" class="btn-secondary btn-sm" type="button">دانلود .md</button>
          </div>
          <pre id="rawMd" class="code-out"></pre>
        </div>

        <div id="tab-json" class="hidden">
          <div class="btn-row" style="margin-bottom: 10px;">
            <button id="btnCopyJson" class="btn-secondary btn-sm" type="button">کپی JSON</button>
            <button id="btnDownloadJson" class="btn-secondary btn-sm" type="button">دانلود .json</button>
          </div>
          <pre id="rawJson" class="code-out"></pre>
        </div>
      </div>
    </section>
  </main>

  <div id="toast" class="toast hidden"></div>

  <script>
    const CHECK_SVG = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>`;
    const X_SVG = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>`;
    const WARN_SVG = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`;

    const state = {
      examples: [],
      images: [],
      lastStem: "web_problem",
      isRtl: true,
    };
    const $ = (id) => document.getElementById(id);

    function esc(s) {
      return String(s ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function fmtNum(v) {
      if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
      return Number(v).toLocaleString("en-US", { maximumFractionDigits: 6 });
    }

    function showToast(msg) {
      const t = $("toast");
      t.textContent = msg;
      t.classList.remove("hidden");
      clearTimeout(showToast._timer);
      showToast._timer = setTimeout(() => t.classList.add("hidden"), 2200);
    }

    // Theme toggle (Oxford Sapphire / Midnight)
    function applyTheme(theme) {
      const next = theme === "midnight" ? "midnight" : "sapphire";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("or_lp_theme", next);
      $("themeLabel").textContent = next === "midnight" ? "حالت روشن" : "حالت تیره";
    }
    applyTheme(localStorage.getItem("or_lp_theme") || "sapphire");
    $("btnTheme").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme");
      applyTheme(cur === "midnight" ? "sapphire" : "midnight");
    });

    function setDir(rtl) {
      state.isRtl = rtl;
      $("problemText").classList.toggle("ltr-input", !rtl);
      $("problemText").dir = rtl ? "rtl" : "ltr";
    }

    function showStatus(type, html) {
      const box = $("statusBox");
      if (!type) { box.className = "hidden"; box.innerHTML = ""; return; }
      box.className = "status-box " + (type === "loading" ? "status-loading" : "status-error");
      box.innerHTML = html;
    }

    function switchTab(tab) {
      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.tab === tab);
      });
      ["rendered", "solver", "markdown", "json"].forEach((t) => {
        $("tab-" + t).classList.toggle("hidden", t !== tab);
      });
    }
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    document.querySelectorAll(".source-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        document.querySelectorAll(".source-pill").forEach((p) => p.classList.remove("active"));
        pill.classList.add("active");
        $("srcExamples").classList.toggle("hidden", pill.dataset.src !== "examples");
      });
    });

    $("btnDirToggle").addEventListener("click", () => setDir(!state.isRtl));

    $("btnClear").addEventListener("click", () => {
      $("problemText").value = "";
      state.images = [];
      state.lastStem = "web_problem";
      renderPreviews();
      showStatus(null, "");
    });

    $("btnLoadFile").addEventListener("click", () => $("textFileInput").click());
    $("textFileInput").addEventListener("change", (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        $("problemText").value = reader.result || "";
        state.lastStem = file.name.replace(/\.[^.]+$/, "");
        setDir(/[\u0600-\u06FF]/.test($("problemText").value));
      };
      reader.readAsText(file, "utf-8");
      e.target.value = "";
    });

    const dropzone = $("dropzone");
    dropzone.addEventListener("click", () => $("imageInput").click());
    dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.style.borderColor = "var(--cta)"; });
    dropzone.addEventListener("dragleave", () => { dropzone.style.borderColor = "var(--border)"; });
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.style.borderColor = "var(--border)";
      handleImageFiles(e.dataTransfer.files);
    });
    $("imageInput").addEventListener("change", (e) => {
      handleImageFiles(e.target.files);
      e.target.value = "";
    });

    function handleImageFiles(files) {
      Array.from(files || []).forEach((file) => {
        const reader = new FileReader();
        reader.onload = () => {
          state.images.push({ name: file.name, data_url: reader.result });
          if (state.images.length === 1 && state.lastStem === "web_problem") {
            state.lastStem = file.name.replace(/\.[^.]+$/, "");
          }
          renderPreviews();
        };
        reader.readAsDataURL(file);
      });
    }

    function renderPreviews() {
      const list = $("previewList");
      list.innerHTML = state.images
        .map(
          (img, idx) => `
          <div class="preview-item" title="${esc(img.name)}">
            <img src="${img.data_url}" alt="${esc(img.name)}" />
            <button class="preview-remove" type="button" data-idx="${idx}" aria-label="حذف">${X_SVG}</button>
          </div>`
        )
        .join("");
      list.querySelectorAll(".preview-remove").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.images.splice(Number(btn.dataset.idx), 1);
          renderPreviews();
        });
      });
    }

    function populateExamples(items) {
      state.examples = items;
      $("exampleSelect").innerHTML =
        `<option value="">-- یک مثال انتخاب کن --</option>` +
        items.map((x, i) => `<option value="${i}">${esc(x.name)}</option>`).join("");
    }
    $("exampleSelect").addEventListener("change", (e) => {
      if (e.target.value === "") return;
      const ex = state.examples[Number(e.target.value)];
      $("problemText").value = ex.text;
      state.lastStem = ex.stem;
      setDir(/[\u0600-\u06FF]/.test(ex.text));
    });

    function renderMath(el) {
      if (window.renderMathInElement) {
        try {
          window.renderMathInElement(el, {
            delimiters: [
              { left: "$$", right: "$$", display: true },
              { left: "$", right: "$", display: false },
            ],
            throwOnError: false,
          });
        } catch {}
      }
    }

    function renderSolverPanel(sol, objUnit) {
      if (!sol) {
        return `<div class="empty-state">حل عددی در این اجرا غیرفعال بود.</div>`;
      }
      const stMap = {
        optimal: { cls: "stamp-ok", icon: CHECK_SVG, label: "بهینه (Optimal)" },
        infeasible: { cls: "stamp-err", icon: X_SVG, label: "نشدنی (Infeasible)" },
        unbounded: { cls: "stamp-warn", icon: WARN_SVG, label: "بی‌کران (Unbounded)" },
        error: { cls: "stamp-err", icon: X_SVG, label: "خطای حل‌کننده" },
      };
      const st = stMap[sol.status] || stMap.error;

      let html = `
        <div class="kpi-grid">
          <div class="kpi">
            <div class="kpi-label">وضعیت حل‌کننده</div>
            <div style="margin-top:6px;"><span class="stamp ${st.cls}">${st.icon}<span>${st.label}</span></span></div>
          </div>
          <div class="kpi">
            <div class="kpi-label">مقدار بهینه تابع هدف (Z*)</div>
            <div class="kpi-value tabular-nums">${sol.objective_value !== null && sol.objective_value !== undefined ? fmtNum(sol.objective_value) : "—"}</div>
            ${objUnit ? `<div style="font-size:11px; color:var(--muted);">${esc(objUnit)}</div>` : ""}
          </div>
          <div class="kpi">
            <div class="kpi-label">نوع مدل / موتور حل</div>
            <div style="margin-top:6px;"><span class="stamp stamp-teal"><span class="ltr-tok">${esc(sol.is_milp ? "MILP" : "LP")} · ${esc(sol.solver)}</span></span></div>
          </div>
        </div>
      `;

      if (sol.message && sol.status !== "optimal") {
        html += `<div class="issue-item issue-error">${esc(sol.message)}</div>`;
      }

      if (sol.variables?.length) {
        html += `<div class="section-box"><h3>مقدار بهینه متغیرها و هزینه کاهش‌یافته</h3><div class="table-wrap"><table>
          <thead><tr><th>متغیر</th><th class="ltr">Optimal Value</th><th class="ltr">Reduced Cost</th></tr></thead><tbody>` +
          sol.variables
            .map(
              (v) => `<tr>
                <td class="ltr"><code>$${esc(v.symbol)}$</code></td>
                <td class="ltr tabular-nums"><strong>${fmtNum(v.value)}</strong></td>
                <td class="ltr tabular-nums">${v.reduced_cost !== null && v.reduced_cost !== undefined ? fmtNum(v.reduced_cost) : "—"}</td>
              </tr>`
            )
            .join("") +
          `</tbody></table></div></div>`;
      }

      if (sol.constraints?.length) {
        html += `<div class="section-box"><h3>وضعیت محدودیت‌ها و قیمت سایه‌ای (Shadow Price)</h3><div class="table-wrap"><table>
          <thead><tr><th>شناسه</th><th class="ltr">LHS</th><th class="ltr">Op</th><th class="ltr">RHS</th><th class="ltr">Slack / Surplus</th><th>فعال</th><th class="ltr">Shadow Price</th></tr></thead><tbody>` +
          sol.constraints
            .map(
              (c) => `<tr>
                <td class="ltr"><code>${esc(c.id)}</code></td>
                <td class="ltr tabular-nums">${fmtNum(c.lhs_value)}</td>
                <td class="ltr"><code>${esc(c.operator)}</code></td>
                <td class="ltr tabular-nums">${fmtNum(c.rhs_value)}</td>
                <td class="ltr tabular-nums">${fmtNum(c.slack)}</td>
                <td>${c.is_binding ? `<span class="stamp stamp-ok">${CHECK_SVG}<span>فعال</span></span>` : "—"}</td>
                <td class="ltr tabular-nums">${c.shadow_price !== null && c.shadow_price !== undefined ? fmtNum(c.shadow_price) : "—"}</td>
              </tr>`
            )
            .join("") +
          `</tbody></table></div></div>`;
      }
      return html;
    }

    function renderResult(data) {
      const m = data.model;
      const v = data.validation;
      const sol = data.solution;
      const isFa = m.language === "fa";

      $("emptyState").classList.add("hidden");
      const out = $("renderedContent");
      out.classList.remove("hidden");

      const validStamp = v.is_valid
        ? `<span class="stamp stamp-ok">${CHECK_SVG}<span>معتبر</span></span>`
        : `<span class="stamp stamp-err">${WARN_SVG}<span>نیازمند بازبینی</span></span>`;

      const solStamp = sol
        ? (sol.status === "optimal"
            ? `<span class="stamp stamp-ok">${CHECK_SVG}<span class="ltr-tok">Z* = ${fmtNum(sol.objective_value)}</span></span>`
            : `<span class="stamp stamp-warn">${WARN_SVG}<span class="ltr-tok">${esc(sol.status)}</span></span>`)
        : "";

      let html = `
        <div class="meta-bar">
          ${validStamp}
          ${solStamp}
          <span class="stamp stamp-teal"><span class="ltr-tok">${esc(data.model_name)}</span></span>
          <span class="stamp stamp-violet"><span class="ltr-tok">iter: ${esc(data.iterations)}</span></span>
          ${data.saved_md ? `<span class="stamp">${CHECK_SVG}<span>ذخیره شد</span></span>` : ""}
        </div>

        <div class="section-box" dir="${isFa ? "rtl" : "ltr"}">
          <h3 style="font-size:16.5px;">${esc(m.title)}</h3>
          <p style="margin:0; font-size:13.5px; color:var(--muted);">${esc(m.problem_summary)}</p>
        </div>

        <div class="section-box">
          <h3><span>تابع هدف</span><span class="stamp stamp-teal">${m.objective.sense === "maximize" ? "Maximize" : "Minimize"}</span></h3>
          <div class="math-block">$$\\text{${m.objective.sense === "maximize" ? "Maximize" : "Minimize"}} \\quad Z = ${esc(m.objective.expression_latex)}$$</div>
          <div style="font-size:13px; color:var(--muted);">
            ${esc(m.objective.description)}
            ${m.objective.unit ? ` <span class="stamp">${esc(m.objective.unit)}</span>` : ""}
          </div>
        </div>
      `;

      if (m.decision_variables?.length) {
        html += `<div class="section-box"><h3>متغیرهای تصمیم</h3><div class="table-wrap"><table>
          <thead><tr><th>نماد</th><th>نام</th><th>نوع</th><th class="ltr">Bounds</th><th>توضیح</th></tr></thead><tbody>` +
          m.decision_variables
            .map(
              (dv) => `<tr>
                <td class="ltr"><code>$${esc(dv.symbol)}$</code></td>
                <td>${esc(dv.name)}</td>
                <td class="ltr"><code>${esc(dv.var_type)}</code></td>
                <td class="ltr tabular-nums"><code>[${dv.lower_bound ?? "-∞"}, ${dv.upper_bound ?? "+∞"}]</code></td>
                <td>${esc(dv.description)}${dv.unit ? ` (${esc(dv.unit)})` : ""}</td>
              </tr>`
            )
            .join("") +
          `</tbody></table></div></div>`;
      }

      if (m.constraints?.length) {
        html += `<div class="section-box"><h3>محدودیت‌ها</h3><div class="table-wrap"><table>
          <thead><tr><th>شناسه</th><th>نام</th><th class="ltr">Formula</th><th>توضیح</th></tr></thead><tbody>` +
          m.constraints
            .map(
              (c) => `<tr>
                <td class="ltr"><code>${esc(c.id)}</code></td>
                <td>${esc(c.name)}</td>
                <td class="ltr">$${esc(c.lhs_latex)} ${c.operator === "<=" ? "\\le" : c.operator === ">=" ? "\\ge" : "="} ${esc(c.rhs_latex)}$</td>
                <td>${esc(c.description)}${c.unit ? ` (${esc(c.unit)})` : ""}</td>
              </tr>`
            )
            .join("") +
          `</tbody></table></div></div>`;
      }

      if (sol) {
        html += `<div class="section-box"><h3>خلاصه حل عددی (SciPy HiGHS)</h3>${renderSolverPanel(sol, m.objective.unit)}</div>`;
      }

      if (m.assumptions?.length) {
        html += `<div class="section-box"><h3>فرضیات مدل‌سازی</h3><ul style="margin:0; padding-right:18px; font-size:13px;">` +
          m.assumptions.map((a) => `<li>${esc(a)}</li>`).join("") + `</ul></div>`;
      }
      if (m.ambiguities?.length) {
        html += `<div class="section-box"><h3>ابهام‌های صورت‌مسئله</h3><ul style="margin:0; padding-right:18px; font-size:13px;">` +
          m.ambiguities.map((a) => `<li>${esc(a)}</li>`).join("") + `</ul></div>`;
      }

      html += `<div class="section-box"><h3>گزارش اعتبارسنجی</h3>
        <p style="margin:0 0 8px; font-size:13px; color:var(--muted);">${esc(v.summary || "")}</p>` +
        (v.issues?.length
          ? v.issues
              .map(
                (it) => `<div class="issue-item ${it.severity === "error" ? "issue-error" : "issue-warning"}">
                  <strong>[${esc(it.severity.toUpperCase())} / ${esc(it.category)}]</strong> ${esc(it.message)}
                  ${it.suggestion ? `<div style="margin-top:4px; opacity:0.9;">پیشنهاد: ${esc(it.suggestion)}</div>` : ""}
                </div>`
              )
              .join("")
          : `<span class="stamp stamp-ok">${CHECK_SVG}<span>هیچ خطا یا هشداری ثبت نشده است</span></span>`) +
        `</div>`;

      out.innerHTML = html;
      renderMath(out);

      const solverEl = $("solverContent");
      solverEl.classList.remove("empty-state");
      solverEl.innerHTML = renderSolverPanel(sol, m.objective.unit);
      renderMath(solverEl);

      $("rawMd").textContent = data.markdown || "";
      $("rawJson").textContent = JSON.stringify({ model: data.model, solution: data.solution }, null, 2);
      switchTab("rendered");
    }

    $("btnRun").addEventListener("click", async () => {
      const problemText = $("problemText").value.trim();
      if (!problemText && state.images.length === 0) {
        showStatus("error", "لطفاً صورت مسئله را وارد کن یا حداقل یک تصویر آپلود کن.");
        return;
      }

      const btn = $("btnRun");
      btn.disabled = true;
      showStatus("loading", `<div class="spinner"></div><span>در حال مدل‌سازی، اعتبارسنجی و حل عددی...</span>`);

      try {
        const res = await fetch("/api/model", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            problem_text: problemText,
            images: state.images,
            solve: $("solveToggle").checked,
            save_outputs: $("saveOutputs").checked,
            stem: state.lastStem,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "خطای نامشخص در سرور");
        showStatus(null, "");
        renderResult(data);
      } catch (err) {
        showStatus("error", `<strong>خطا:</strong> ${esc(err.message)}`);
      } finally {
        btn.disabled = false;
      }
    });

    function downloadText(filename, content, mime) {
      const blob = new Blob([content], { type: mime });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = filename;
      a.click();
      URL.revokeObjectURL(a.href);
    }

    $("btnCopyMd").addEventListener("click", () => {
      navigator.clipboard.writeText($("rawMd").textContent);
      showToast("Markdown کپی شد");
    });
    $("btnCopyJson").addEventListener("click", () => {
      navigator.clipboard.writeText($("rawJson").textContent);
      showToast("JSON کپی شد");
    });
    $("btnDownloadMd").addEventListener("click", () =>
      downloadText(`${state.lastStem}_model.md`, $("rawMd").textContent, "text/markdown;charset=utf-8")
    );
    $("btnDownloadJson").addEventListener("click", () =>
      downloadText(`${state.lastStem}_model.json`, $("rawJson").textContent, "application/json;charset=utf-8")
    );

    async function init() {
      const [cfgRes, exRes] = await Promise.all([
        fetch("/api/config"),
        fetch("/api/examples"),
      ]);
      const cfg = await cfgRes.json();
      $("chainInfo").textContent =
        cfg.chain && cfg.chain.length
          ? cfg.chain.map((c) => c.label).join(" -> ")
          : "Config error: " + (cfg.error || "no providers");
      populateExamples(await exRes.json());
    }
    init().catch((err) => showStatus("error", esc(err.message)));
  </script>
</body>
</html>
"""


class WebUIHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        print(f"[WebUI] {args[0]}")

    def _send_json(self, payload: object, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html: str) -> None:
        raw = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._send_html(HTML_PAGE)
        if path == "/api/config":
            return self._send_json(_get_config_summary())
        if path == "/api/examples":
            return self._send_json(_load_examples())
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path != "/api/model":
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return

        try:
            content_len = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(content_len).decode("utf-8"))
        except Exception as exc:
            return self._send_json({"error": f"Invalid JSON request: {exc}"}, status=HTTPStatus.BAD_REQUEST)

        problem_text = str(body.get("problem_text", "")).strip()
        images_payload = body.get("images") or []
        solve = bool(body.get("solve", True))
        save_outputs = bool(body.get("save_outputs", True))
        stem = _safe_stem(str(body.get("stem", "web_problem")))

        if not problem_text and not images_payload:
            return self._send_json(
                {"error": "Provide problem text or at least one image."},
                status=HTTPStatus.BAD_REQUEST,
            )

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_paths: list[Path] = []
                for idx, img in enumerate(images_payload):
                    data_url = str(img.get("data_url", ""))
                    orig_name = str(img.get("name", f"image_{idx}.png"))
                    if ";base64," not in data_url:
                        continue
                    header, b64_data = data_url.split(";base64,", 1)
                    mime = header.replace("data:", "", 1).strip()
                    ext = Path(orig_name).suffix.lower()
                    if ext not in ALLOWED_IMAGE_EXTS:
                        guessed = mimetypes.guess_extension(mime) or ".png"
                        ext = guessed if guessed in ALLOWED_IMAGE_EXTS else ".png"
                    img_path = Path(tmpdir) / f"upload_{idx}{ext}"
                    img_path.write_bytes(base64.b64decode(b64_data))
                    tmp_paths.append(img_path)

                agent = AgnosticLPAgent()
                result = agent.model_problem(
                    problem_text,
                    image_paths=tmp_paths or None,
                    solve=solve,
                    verbose=True,
                )

            saved_md = None
            saved_json = None
            if save_outputs:
                OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
                md_path = OUTPUTS_DIR / f"{stem}_model.md"
                json_path = OUTPUTS_DIR / f"{stem}_model.json"
                md_path.write_text(result.markdown, encoding="utf-8")
                json_path.write_text(format_lp_json(result.model), encoding="utf-8")
                saved_md = str(md_path)
                saved_json = str(json_path)

            return self._send_json(
                {
                    "model": result.model.model_dump(),
                    "validation": result.validation.model_dump(),
                    "solution": result.solution.model_dump() if result.solution else None,
                    "markdown": result.markdown,
                    "iterations": result.iterations,
                    "provider": result.provider,
                    "model_name": result.model_name,
                    "saved_md": saved_md,
                    "saved_json": saved_json,
                }
            )
        except Exception as exc:
            traceback.print_exc()
            return self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)


def main() -> None:
    host = "127.0.0.1"
    port = 8000
    server = ThreadingHTTPServer((host, port), WebUIHandler)
    url = f"http://{host}:{port}"
    print(f"OR LP Agent Web UI running at {url}")
    print("Press Ctrl+C to stop.")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Web UI...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
