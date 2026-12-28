"""Token-gated review UI served exclusively on localhost."""
from __future__ import annotations

import base64
import difflib
import hashlib
import html
import json
import re
import secrets
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlencode, urlsplit

from huggingface_hub import get_token

from . import __version__
from .adapters.history import check_history_consent, import_history
from .community import community_repo, prepare_contribution, submit_contribution
from .config import Config
from .consent import CONSENT_TEXT, CONSENT_VERSION, approve_capture, record_commercial_attestation
from .history_sources import HISTORY_SOURCES, SOURCES, history_files
from .models import ACTIVITY_PAYLOAD_FIELDS, TASK_OUTCOMES
from .pipeline.evidence import collect_task_evidence
from .pipeline.formatter import build_records
from .privacy import summarize_redactions
from .publisher import HF_ENDPOINT, PublishError, hub_token, prepare_private_chats, upload_hub_bundle
from .vault import Vault

STYLE = Path(__file__).with_name("review.css").read_text(encoding="utf-8")
SELECTION_SCRIPT = Path(__file__).with_name("review-selection.js").read_text(encoding="utf-8")
SELECTION_SCRIPT_HASH = base64.b64encode(hashlib.sha256(SELECTION_SCRIPT.encode()).digest()).decode()
UI_ASSETS = {
    "/mark.png": ("dem-mark.png", "image/png"),
    "/stack.svg": ("stack.svg", "image/svg+xml"),
    "/font.woff2": ("instrument-sans.woff2", "font/woff2"),
}
CHAT_STATES = {"": "Any status", "pending": "Needs review", "approved": "Approved pairs",
               "quarantined": "Quarantined", "on": "Enabled", "off": "Paused"}
SOURCE_NAMES = {key: source.name for key, source in SOURCES.items()}
SOURCE_LOGOS = Path(__file__).with_name("source-logos")
escape = html.escape
DISPLAY_CODE_FENCE = re.compile(
    r"^ {0,3}(?P<fence>(?P<marker>`|~)(?P=marker){2,})(?P<info>[^\r\n]*)\r?\n"
    r"(?P<body>[\s\S]*?)^ {0,3}(?P=fence)(?P=marker)*[ \t]*(?=\r?$)", re.MULTILINE,
)


def _message_text(text: str) -> str:
    parts = []
    end = 0
    for match in DISPLAY_CODE_FENCE.finditer(text):
        prose = text[end:match.start()].strip("\r\n")
        if prose:
            parts.append(f'<pre class="message-text">{escape(prose)}</pre>')
        info = match["info"].split(maxsplit=1)
        label = escape(info[0] if info else "Code")
        parts.append(f'<figure class="code-block"><figcaption>{label}</figcaption>'
                     f'<pre tabindex="0"><code>{escape(match["body"])}</code></pre></figure>')
        end = match.end()
    prose = text[end:].strip("\r\n")
    if prose:
        parts.append(f'<pre class="message-text">{escape(prose)}</pre>')
    return "".join(parts)


def _tool_anchor(event_id: str, index: int) -> str:
    return f"tool-{event_id}-{index}"


def _tool_status(step):
    code = step.get("exit_code")
    if step.get("status") in ("cancelled", "aborted", "rejected", "denied", "skipped", "declined"):
        return step["status"].capitalize()
    if code is not None:
        return f"Exit code {code}"
    if step.get("is_error") == "true":
        return "Failed"
    if step.get("is_error") == "false":
        return "Completed"
    if step.get("status"):
        return step["status"].capitalize()
    if "output" in step:
        return "Result saved"
    return "No result saved"


def _tool_step(step: dict[str, str], event_id: str, index: int, expand: bool) -> str:
    anchor = escape(_tool_anchor(event_id, index))
    status = escape(_tool_status(step))
    label = f'<code>{escape(step["text"])}</code> <span class="tool-status">{status}</span>'
    sections = []
    if step.get("model"):
        sections.append(f'<p class="tool-note">Model <code>{escape(step["model"])}</code></p>')
    for field in ACTIVITY_PAYLOAD_FIELDS:
        if field not in step:
            sections.append(f'<p class="tool-note">{field.capitalize()} was not saved in the transcript.</p>')
            continue
        hold = step.get(f"{field}_hold")
        note = f'<p class="tool-note">Kept local after privacy screening ({escape(hold)}).</p>' if hold else ""
        payload = escape(step[field]) if step[field] else "(empty)"
        sections.append(f'<h3>{field.capitalize()}</h3>{note}<pre tabindex="0">{payload}</pre>')
    return (f'<li class="tool-step"><details class="tool-detail"{" open" if expand else ""}>'
            f'<summary>{label}</summary><div id="{anchor}" class="tool-payload">{"".join(sections)}</div></details></li>')


def _visible_activity(event):
    return [] if event.quarantine_reason and event.consent == "rejected" else event.activity


def _model_anchor(event_id: str, index: int | None = None) -> str:
    return f"model-{event_id}" if index is None else f"model-{event_id}-{index}"


def _evidence_panel(evidence: dict | None, outcome: str | None, *, can_review: bool) -> str:
    if not evidence and not outcome:
        return ""
    content = []
    jump = '<a href="#task-outcome">Review task outcome</a>' if can_review else ""
    if outcome in TASK_OUTCOMES:
        content.append(f'<p>Contributor outcome <strong>{TASK_OUTCOMES[outcome]}</strong></p>')
    if evidence:
        if evidence["checks"]:
            checks = "".join(f'<li><code>{escape(check["name"])}</code> <strong>{escape(check["status"])}</strong></li>'
                             for check in evidence["checks"])
            content.append(f'<h3>Checks reported by tools</h3><ul class="evidence-checks">{checks}</ul>')
        if evidence["files_changed"]:
            files = "".join(f'<li><code>{escape(path)}</code></li>' for path in evidence["files_changed"])
            count = len(evidence["files_changed"])
            label = "file" if count == 1 else "files"
            content.append(f'<details><summary>{count} {label} changed</summary><ul>{files}</ul></details>')
        errors = evidence["tool_errors"]
        error_label = "error" if errors == 1 else "errors"
        if errors:
            content.append(f'<p>{errors} reported tool {error_label}</p>')
    return (f'<section class="message evidence"><div class="tool-overview-head"><h2>Task evidence</h2>{jump}</div>'
            f'{"".join(content)}</section>')


# Small monochrome interface icons inherit the user's text color.
ICONS = {
    "menu": '<path d="M3 5h18M3 12h18M3 19h18"/>',
    "guide": '<path d="M3 10 12 3l9 7v10H3zM9 20v-7h6v7"/>',
    "book": '<path d="M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14"/>',
    "arrow": '<path d="M4 12h16m-6-6 6 6-6 6"/>',
    "external": '<path d="M6 18 18 6M7 6h11v11"/>',
    "search": '<circle cx="10" cy="10" r="7"/><path d="m16 16 5 5"/>',
    "pending": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "approved": '<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
    "quarantined": '<path d="m12 2 8 3v6q0 7-8 11-8-4-8-11V5zM12 8v4m0 4h.01"/>',
    "shield": '<path d="m12 2 8 3v6q0 7-8 11-8-4-8-11V5zM8 11l3 3 5-6"/>',
    "history": '<path d="M5 4h14a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H9l-5 4V5a1 1 0 0 1 1-1zM8 8h8m-8 4h5"/>',
    "captures": '<path d="m3 12 3-7h12l3 7v6H3zM3 12h5l2 3h4l2-3h5"/>',
    "hub": '<path d="M12 15V3m-5 5 5-5 5 5M4 15v5h16v-5"/>',
    "lock": '<rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3m-4 5v2"/>',
    "import": '<path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4"/>',
    "review": '<path d="M4 5h11M4 10h7M4 15h4m4 1 6-6 3 3-6 6-4 1z"/>',
}


def _icon(name):
    return (f'<svg class="icon" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')


def _page(body, url, section, queue=""):
    destinations = (
        ("guide", "Getting started", url("/start")),
        ("import", "Import chats", url("/import")),
        ("history", "Chat history", url(view="library")),
        ("captures", "Other captures", url("/captures")),
        ("hub", "Hugging Face", url("/huggingface")),
    )
    queues = (
        ("pending", "Needs review", url(state="pending")),
        ("approved", "Approved pairs", url(state="approved")),
        ("quarantined", "Quarantined", url(state="quarantined")),
    )
    active = queue if section == "history" and queue in {k for k, _, _ in queues} else section

    def links(items):
        return "".join(f'<a href="{escape(target)}"'
                       + (' aria-current="page"' if active == name else "")
                       + f'>{_icon(name)}{label}</a>' for name, label, target in items)

    title = next(label for name, label, target in (*destinations, *queues) if name == active)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · Distill Every Model</title>
<style>@font-face {{font-family: Instrument; src: url("{escape(url('/font.woff2'))}") format("woff2");
font-weight: 400 700; font-display: swap;}}
{STYLE}</style></head>
<body><a class="skip-link" href="#main">Skip to content</a>
<aside class="sidebar">
  <a class="brand" href="{escape(url())}"><img src="{escape(url('/mark.png'))}" width="40" height="40" alt="">
    <span>DEM<small>Distill Every Model</small></span></a>
  <button class="menu" type="button" hidden aria-controls="navigation" aria-expanded="false">{_icon("menu")} Menu</button>
  <div id="navigation">
  <nav aria-label="Workspace"><span>Workspace</span>{links(destinations)}</nav>
  <nav aria-label="Review queues"><span>Review queues</span>{links(queues)}</nav></div>
  <div class="local">{_icon("shield")}<div>Encrypted local vault<small>Stored on this device</small></div></div>
  <small class="version">DEM v{__version__}</small>
</aside>
<main id="main" tabindex="-1"><div class="page-content">{body}</div></main>
<script>{SELECTION_SCRIPT}</script></body></html>"""


def make_handler(config: Config, vault: Vault, token: str):
    # The review server shares a SQLite connection between its request threads.
    lock = threading.Lock()
    session_hub_token = ""
    chat_batches: dict[str, tuple[str, ...]] = {}

    def url(path="/", **params):
        return path + "?" + urlencode({"token": token, **params})

    def source_logo(source: str) -> str:
        src = escape(url("/source-logo", source=source))
        return f'<img class="source-logo" src="{src}" alt="" width="20" height="20">'

    def source_badge(source: str) -> str:
        return f'<span class="source {source}">{source_logo(source)}{SOURCE_NAMES[source]}</span>'

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, body: str | bytes, status: int = 200, *, content_type="text/html; charset=utf-8"):
            data = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; img-src 'self'; font-src 'self'; "
                             f"script-src 'sha256-{SELECTION_SCRIPT_HASH}'; "
                             "form-action 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _route(self):
            request = urlsplit(self.path)
            self.query = {key: values[0] for key, values in parse_qs(request.query).items()}
            if not secrets.compare_digest(self.query.get("token", "").encode(), token.encode()):
                self._send("Unauthorized", 401)
                return None
            return request.path

        def do_GET(self):
            route = self._route()
            if route in UI_ASSETS:
                filename, content_type = UI_ASSETS[route]
                return self._send((Path(__file__).with_name("ui") / filename).read_bytes(), content_type=content_type)
            if route == "/source-logo":
                source = self._selected_source()
                if source:
                    return self._send((SOURCE_LOGOS / f"{source}.png").read_bytes(), content_type="image/png")
                return self._send("Not found", 404)
            with lock:
                if route == "/":
                    self._index()
                elif route == "/start":
                    self._welcome()
                elif route == "/import":
                    self._import_page()
                elif route == "/chat":
                    self._chat()
                elif route == "/captures":
                    self._captures()
                elif route == "/huggingface":
                    self._hub()
                elif route is not None:
                    self._send("Not found", 404)

        def do_POST(self):
            route = self._route()
            if route is None:
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self._send("Invalid form length", 400)
            if length < 0:
                return self._send("Invalid form length", 400)
            if route in ("/huggingface/upload", "/huggingface/community") and length > 16_384:
                return self._send("Upload form is too large", 413)
            form = parse_qs(self.rfile.read(length).decode("utf-8", "replace"))
            if route == "/huggingface/upload":
                return self._upload_dataset(form)
            if route == "/huggingface/community":
                return self._submit_community(form)
            with lock:
                if route == "/chat/activity":
                    return self._refresh_activity()
                if route == "/chat/approve":
                    chat_id = self.query.get("chat", "")
                    snapshot = form.get("snapshot", [""])[0]
                    outcome = form.get("task_outcome", [None])[0]
                    target = form.get("outcome_target", [""])[0]
                    if not vault.approve_history_chat(chat_id, snapshot, outcome=outcome, outcome_target=target):
                        return self._chat("This chat changed. Review the current text and try again.")
                    return self._redirect(self._chat_url("/huggingface"))
                if route in ("/chats/approve", "/huggingface/prepare"):
                    return self._chat_selection(form.get("chat_id", []), approve=route == "/chats/approve")
                if route == "/chat/toggle":
                    chat_id = self.query.get("chat", "")
                    if not chat_id:
                        return self._send("Chat not found", 404)
                    enabled = form.get("enabled", [""])[0]
                    if enabled not in ("0", "1"):
                        return self._send("Invalid chat setting", 400)
                    vault.set_history_chat_enabled(chat_id, enabled == "1")
                    return self._redirect(self._return_url())
                if route in ("/import", "/import/source"):
                    path = form.get("path", [""])[0].strip()
                    if route == "/import/source":
                        source = form.get("source", [""])[0]
                        if source not in SOURCES and source != "all":
                            return self._import_page("Choose a supported chat source.", path)
                        self.query["source"] = "" if source == "all" else source
                    return self._import(path)
                if route == "/import/consent":
                    path = form.get("path", [""])[0].strip()
                    if form.get("consent") != ["yes"]:
                        return self._consent("Confirm that you agree to import the local chats.", path)
                    current_config = Config(path=config.path)
                    if current_config.get("privacy", "consent_mode") != "default-deny":
                        return self._index("History import requires default-deny consent mode.")
                    current_config.set("capture", "capture_prompts", True)
                    record_commercial_attestation(current_config, vault)
                    if vault.latest_decision("onboard", CONSENT_VERSION) != "approved":
                        approve_capture(vault)
                    return self._import(path)
                if route in ("/approve", "/reject", "/edit"):
                    event = vault.get_capture(self.query.get("id", ""))
                    if event is None or event.role == "activity":
                        return self._send("Not found", 404)
                    if route == "/reject":
                        vault.update_consent(event.id, "rejected")
                    elif event.quarantine_reason:
                        return self._send("This message is quarantined.", 400)
                    elif route == "/approve":
                        vault.update_consent(event.id, "approved")
                    else:
                        text = form.get("text", [""])[0].strip()
                        if text:
                            vault.edit_capture(event.id, text)
                    target = url("/captures")
                    if event.source in HISTORY_SOURCES:
                        target = url("/chat", chat=event.conversation_id, **self._history_filters())
                        target += "#message-" + quote(event.id, safe="")
                    return self._redirect(target)
                if route == "/bulk-approve-clean":
                    for event in vault.list_captures("pending", include_history=False):
                        if event.source in ("ollama", "manual") and not event.quarantine_reason:
                            vault.update_consent(event.id, "approved")
                    return self._redirect(url("/captures"))
                self._send("Not found", 404)

        def _redirect(self, target):
            self.send_response(303)
            self.send_header("Location", target)
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()

        def _render(self, body, section="history"):
            self._send(_page(body, url, section, self.query.get("state")))

        def _upload_snapshot(self, records):
            payload = [(record.consent_token, record.prompt, record.response, record.activity,
                        record.task_outcome, record.metadata.get("model"))
                       for record in records]
            return vault.keys.tag(json.dumps(payload, sort_keys=True))

        def _history_filters(self):
            return {key: self.query[key] for key in ("source", "state", "q") if self.query.get(key)}

        def _hub_scope(self):
            if "batch" in self.query:
                return {"batch": self.query["batch"], **self._history_filters()}
            if self.query.get("chat"):
                return {"chat": self.query["chat"], **self._history_filters()}
            return {}

        def _hub_records(self, current_config):
            if "batch" in self.query:
                chat_ids = chat_batches.get(self.query["batch"], ())
                return build_records(vault, current_config, conversation_ids=chat_ids)
            return build_records(vault, current_config, conversation_id=self.query.get("chat"))

        def _hub(self, notice="", repo="", show_token=False, community_notice=""):
            current_config = Config(path=config.path)
            scope = self._hub_scope()
            batch = scope.get("batch")
            chat_id = scope.get("chat")
            records = self._hub_records(current_config)
            status = f'<p class="notice" role="status">{escape(notice)}</p>' if notice else ""
            header = '<header><div class="intro"><h1>Upload to Hugging Face</h1></div></header>'
            if batch:
                back = url(view="library", **scope)
                header = f'<a class="back" href="{escape(back)}">← Back to chat history</a>' + header
                if not records:
                    guidance = ("This export selection expired. Select the chats again." if batch not in chat_batches
                                else "The selected chats have no approved prompt and answer pairs.")
                    return self._render(f'{header}{status}<p class="notice" role="status">{guidance}</p>', "hub")
            elif chat_id:
                header = f'<a class="back" href="{escape(self._chat_url())}">← Back to chat</a>' + header
            if not records:
                return self._render(f"""{header}{status}
<article class="message hub-card"><h2>Approve a chat to get started</h2>
<p>Open a chat, review its prompts and answers, then choose <strong>Approve entire chat</strong>.</p>
<div class="actions">
<a class="button primary" href="{escape(url())}">Review chats</a>
<a href="{escape(url('/captures'))}">Other captures</a>
</div></article>""", "hub")

            snapshot = self._upload_snapshot(records)
            configured = current_config.get("publish", "repo")
            if configured == "dem/distill-every-model":
                configured = ""
            repo = repo or configured or f"dem-chats-{snapshot[:8]}"
            repo = str(repo)
            try:
                connected = session_hub_token or hub_token(config.data_dir / "keys")
            except OSError:
                connected = False
            token_field = f"""
<label>Hugging Face write token
<input name="hf_token" type="password" autocomplete="off" maxlength="512" placeholder="Paste your token">
</label>
<p><a href="{HF_ENDPOINT}/settings/tokens" target="_blank" rel="noopener noreferrer">Get a write token ↗</a></p>"""
            need_token = show_token or not connected
            count = len(records)
            pairs = "prompt and answer pair" if count == 1 else "prompt and answer pairs"
            selected = "from selected chats" if batch else "from this chat" if chat_id else "from all enabled captures"
            action = url("/huggingface/upload", **scope)
            community = self._community_form(current_config, records, scope, community_notice) if scope else ""
            private = f"""
  <h2>{count} approved {pairs} {selected}</h2>
  <p>Your prompts, answers, and any reviewed activity will go to a private dataset. DEM checks them for duplicates and sensitive information first.</p>
  <form class="hub-form" method="post" action="{escape(action)}">
    <input type="hidden" name="snapshot" value="{escape(snapshot)}">
    {token_field if need_token else ""}
    <p>By uploading, you confirm you have permission to upload these chats to Hugging Face.</p>
    <button class="primary">Upload to Hugging Face</button>
    <details>
      <summary>Dataset name and sign-in</summary>
      <label>Dataset name<input name="repo" value="{escape(repo)}" maxlength="193" required></label>
      {"" if need_token else token_field}
    </details>
  </form>"""
            if scope:
                private = f'<details{" open" if notice else ""}><summary>Upload to a private dataset</summary>{private}</details>'
            else:
                private = f'<p><a href="{escape(url())}">Choose a chat to contribute to a public dataset</a></p>{private}'
            self._render(f'{header}{community}{status}<article class="message hub-card">{private}</article>', "hub")

        def _community_form(self, current_config, records, scope, notice):
            contribution = prepare_contribution(records, current_config)
            configured = str(current_config.get("publish", "community_repo")).strip()
            status = f'<p class="notice" role="status">{escape(notice)}</p>' if notice else ""
            header = f'<h2>Contribute to the community</h2>{status}'
            if not contribution.count:
                return (f'<article class="message hub-card">{header}'
                        '<p>No approved pairs passed the community upload checks.</p></article>')

            destination = f'<p>Hugging Face dataset <strong>{escape(configured)}</strong></p>'
            review = escape(contribution.payload.decode("utf-8"))
            skipped = f'<p>Pairs left out by the upload checks {contribution.skipped}</p>' if contribution.skipped else ""
            token_field = "" if get_token() and not notice else f"""
<p>Use your Hugging Face account. Run <code>hf auth login</code> or enter a token that can open pull requests.</p>
<label>Your Hugging Face token
<input name="hf_token" type="password" autocomplete="off" maxlength="512">
</label>
<p><a href="{HF_ENDPOINT}/settings/tokens" target="_blank" rel="noopener noreferrer">Hugging Face tokens ↗</a></p>"""
            return f"""<article class="message hub-card">{header}
<p>{contribution.count} reviewed pairs will be public as soon as the pull request opens.</p>{skipped}
<details><summary>Review the exact upload</summary><pre class="message-text" tabindex="0">{review}</pre></details>
<form class="hub-form" method="post" action="{escape(url('/huggingface/community', **scope))}">
  <input type="hidden" name="snapshot" value="{contribution.review_token(configured)}">
  {destination}{token_field}
  <p>By sending, you confirm you have permission to share this content publicly under the dataset's terms.</p>
  <button class="primary">Send to community</button>
</form></article>"""

        def _submit_community(self, form):
            if not self._hub_scope():
                return self._send("Select approved chats to contribute.", 400)
            current_config = Config(path=config.path)
            configured = str(current_config.get("publish", "community_repo")).strip()
            with lock:
                records = self._hub_records(current_config)
                contribution = prepare_contribution(records, current_config)
                snapshot = form.get("snapshot", [""])[0]
                if not secrets.compare_digest(snapshot.encode(), contribution.review_token(configured).encode()):
                    return self._hub(community_notice="The selected chats or dataset changed. Review the updated upload.")
            try:
                repo = community_repo(current_config)
                result = submit_contribution(contribution, repo, token=form.get("hf_token", [""])[0])
            except (PublishError, OSError) as exc:
                with lock:
                    return self._hub(community_notice=str(exc))
            with lock:
                vault.add_publish(result["repo"], result["commit"], result["manifest_sha256"], result["count"])
            self._render(f"""
<header><div class="intro"><h1>Sent to the community</h1>
<p>{result['count']} chat pairs submitted for review on Hugging Face.</p></div></header>
<a class="button primary" href="{escape(result['destination'])}" target="_blank" rel="noopener noreferrer">
Open pull request ↗</a>""", "hub")

        def _upload_dataset(self, form):
            nonlocal session_hub_token
            repo = form.get("repo", [""])[0].strip()
            write_token = form.get("hf_token", [""])[0].strip()
            snapshot = form.get("snapshot", [""])[0]
            current_config = Config(path=config.path)
            with lock:
                records = self._hub_records(current_config)
                if not records or not secrets.compare_digest(snapshot.encode(), self._upload_snapshot(records).encode()):
                    return self._hub("Your approved chats changed. Review the updated selection and upload again.", repo)
                current_token = session_hub_token
            try:
                with tempfile.TemporaryDirectory(prefix="dem-huggingface-") as temp:
                    folder = Path(temp)
                    bundle = prepare_private_chats(records, folder, current_config)
                    result = upload_hub_bundle(folder, bundle, current_config, config.data_dir / "keys",
                                               repo=repo or f"dem-chats-{snapshot[:8]}",
                                               token=write_token or current_token)
            except PublishError as exc:
                with lock:
                    return self._hub(str(exc), repo, show_token=True)
            except (OSError, ValueError, KeyError, TypeError):
                with lock:
                    return self._hub("Could not complete the upload. Please try again.", repo)
            with lock:
                if write_token:
                    session_hub_token = write_token
                vault.add_publish(result["repo"], result["commit"], result["manifest_sha256"], result["count"])
            count = result["count"]
            pairs = "pair" if count == 1 else "pairs"
            self._render(f"""
<header><div class="intro"><h1>Dataset uploaded</h1>
<p>{count} {pairs} uploaded to your private dataset.</p></div></header>
<a class="button primary" href="{escape(result['destination'])}" target="_blank" rel="noopener noreferrer">
Open on Hugging Face ↗</a>""", "hub")

        def _selected_source(self):
            source = self.query.get("source", "")
            return source if source in SOURCES else ""

        def _import(self, path=""):
            source = self._selected_source()
            if path and (not source or len(path) > 4096):
                return self._import_page("Choose one tool when importing from a file or folder.", path)
            current_config = Config(path=config.path)
            try:
                check_history_consent(current_config, vault)
            except ValueError as exc:
                if current_config.get("privacy", "consent_mode") != "default-deny":
                    return self._import_page(str(exc), path)
                return self._consent(path=path)
            try:
                sources = (source,) if source else HISTORY_SOURCES
                results = [import_history(current_config, vault, key, path=path or None) for key in sources]
            except (OSError, ValueError) as exc:
                return self._import_page(str(exc), path)

            def total(key):
                return sum(result[key] for result in results)

            return self._redirect(url(source=source, files=total("files"), imported=total("imported"),
                                      activity=total("activity_updated"), activity_only=total("activity_only"),
                                      unreadable=total("unreadable_files"), duplicates=total("already_imported"),
                                      malformed=total("malformed_lines"), paused=total("disabled_skipped")))

        def _refresh_activity(self):
            chat_id = self.query.get("chat", "")
            chat = next(iter(vault.history_chats(chat_id)), None)
            if chat is None:
                return self._send("Chat not found", 404)
            if not chat["enabled"]:
                return self._chat("Turn this chat on to look for saved activity.")
            try:
                result = import_history(Config(path=config.path), vault, chat["source"], conversation_ids={chat_id})
            except ValueError as exc:
                return self._chat(str(exc))
            notices = []
            if result["imported"]:
                count = result["imported"]
                notices.append(f"Imported {count} new {'chat pair' if count == 1 else 'chat pairs'}.")
            if result["activity_updated"] or result["activity_only"]:
                notices.append("Added saved activity. Review it before uploading.")
            if result["unreadable_files"]:
                notices.append("DEM could not read some saved transcripts.")
            if not result["files"]:
                notices.append("No transcripts found in the usual location. Reimport custom files from Chat history.")
            return self._chat(" ".join(notices) or "The saved transcript has no additional activity for this chat.")

        def _consent(self, notice="", path=""):
            status = f'<p class="notice" role="status">{escape(notice)}</p>' if notice else ""
            source = self._selected_source()
            source_name = f'{source_logo(source)}{SOURCE_NAMES[source]}' if source else "All supported tools"
            self._render(f"""
<a class="back" href="{escape(url("/import", source=self._selected_source()))}">Back to chat sources</a>
<header><div class="intro"><h1>Allow local chat imports</h1>
<p>DEM will copy saved prompts, answers, and available activity into its encrypted local review queue.</p></div></header>
<article class="message consent-card"><h2>{source_name}</h2>
{f'<p class="local-path">{escape(path)}</p>' if path else ""}
<p>Each imported message waits for your review. Sharing is a separate step.</p>
{status}{self._consent_form(path)}</article>""", "import")

        def _consent_form(self, path=""):
            original_path = f'<input type="hidden" name="path" value="{escape(path)}">' if path else ""
            return f"""
<details><summary>Read the DEM consent policy</summary><pre>{escape(CONSENT_TEXT)}</pre></details>
<form method="post" action="{escape(url('/import/consent', source=self._selected_source()))}">
{original_path}
<label class="consent"><input type="checkbox" name="consent" value="yes" required>
<span>I agree to DEM’s consent policy and authorize local capture of my prompts and
responses, including outputs from paid models I use.</span></label>
<button class="primary">Agree and import chats</button>
</form>"""

        def _welcome(self):
            logos = "".join(f'<a href="{escape(url("/import", source=key))}" '
                            f'aria-label="Import from {SOURCE_NAMES[key]}" title="Import from {SOURCE_NAMES[key]}">'
                            f'{source_logo(key)}</a>' for key in ("claude-code", "codex", "gemini-cli", "cursor"))
            self._render(f"""
<header class="start-head"><h1>Getting started</h1>
<a href="https://github.com/raymondchiwaz/distill-every-model#readme" target="_blank" rel="noopener noreferrer">
{_icon("book")} Documentation {_icon("external")}</a></header>
<section class="welcome">
  <div class="welcome-copy">
    <h2>From chat<br>to <em>dataset.</em></h2>
    <p>Import conversations from your AI tools, review them locally, and choose what to share.</p>
    <a class="button primary" href="{escape(url('/import'))}">Choose a chat source {_icon("arrow")}</a>
  </div>
  <div class="stack-art"><img src="{escape(url('/stack.svg'))}" alt="">{logos}</div>
</section>
<section class="guide"><h2>How it works</h2>
<ol class="guide-steps">
<li>{_icon("import")}<h3>Import locally</h3><p>Pick one of {len(SOURCES)} supported tools or import a transcript from a file or folder.</p></li>
<li>{_icon("review")}<h3>Review the text</h3><p>Check automatic redactions. Edit, approve, or reject each message.</p></li>
<li>{_icon("hub")}<h3>Share when ready</h3><p>Keep chats private or share approved pairs on Hugging Face.</p></li>
</ol></section>""", "guide")

        def _import_page(self, notice="", path=""):
            source = self._selected_source()
            detected = {key: len(history_files(key, export_root=config.data_dir / "history")) for key in SOURCES}
            found = [key for key in SOURCES if detected[key]]
            chosen = source or (found[0] if len(found) == 1 else "")

            def option(key):
                count = detected.get(key, 0)
                name = SOURCE_NAMES.get(key, "All supported tools")
                logo = source_logo(key) if key in SOURCES else ""
                detail = f'<small>{count} {"file" if count == 1 else "files"} found</small>' if count else ""
                checked = " checked" if key == chosen else ""
                return (f'<label class="source-option"><input type="radio" name="source" value="{key}" required{checked}>'
                        f'{logo}<span>{name}{detail}</span></label>')

            groups = []
            for label, keys in (("Found on this device", found), ("Supported tools", [key for key in SOURCES if not detected[key]])):
                if keys:
                    groups.append(f'<div class="source-group" role="group" aria-label="{label}"><p>{label}</p>'
                                  f'<div class="source-options">{"".join(option(key) for key in keys)}</div></div>')
            all_tools = option("all") if found else ""
            status = f'<p class="notice" role="status">{escape(notice)}</p>' if notice else ""
            hint = ("DEM found saved sessions on this device. Select a source to import its conversations." if found
                    else "Choose the tool that created your transcript and enter its local file or folder path.")
            self._render(f"""
<a class="back" href="{escape(url())}">Back to workspace</a>
<header><div class="intro"><h1>Import chats</h1><p>{hint}</p></div></header>{status}
<form class="message import-form" action="{escape(url('/import/source'))}" method="post">
<fieldset class="source-picker"><legend>Chat source</legend>
<label class="search" hidden>{_icon("search")}<input type="search" id="source-search" placeholder="Find a tool" aria-label="Find a tool"></label>
<p id="source-result" role="status"></p>{"".join(groups)}{all_tools}</fieldset>
<label for="import-path">Local file or folder</label>
<input id="import-path" name="path" value="{escape(path)}" maxlength="4096" placeholder="/path/to/your/transcript" aria-describedby="path-hint">
<p id="path-hint">Leave blank to use the tool’s usual session folder.</p>
<div class="import-footer"><span>{_icon("lock")} Stored on this device</span><button class="primary">Import chats</button></div>
</form>""", "import")

        def _chat_url(self, path="/chat", **params):
            return url(path, chat=self.query["chat"], **self._history_filters(), **params)

        def _return_url(self):
            if self.query.get("view") == "chat":
                return self._chat_url()
            return url(**self._history_filters())

        def _switch(self, chat, **context):
            enabled = bool(chat["enabled"])
            state = "On" if enabled else "Off"
            checked = str(enabled).lower()
            action = escape(url("/chat/toggle", chat=chat["conversation_id"], **context))
            return (f'<form method="post" action="{action}" class="toggle">'
                    f'<button type="submit" role="switch" aria-checked="{checked}" '
                    f'aria-label="Include chat: {escape(self._title(chat))}" name="enabled" value="{int(not enabled)}">'
                    f'<span class="track" aria-hidden="true"><span></span></span><span aria-hidden="true">{state}</span>'
                    '</button></form>')

        @staticmethod
        def _title(chat):
            kind = "Subagent session" if chat.get("activity_origin") == "subagent" else "Conversation"
            return chat["title"] or f"{kind} {chat['conversation_id'][:8]}"

        def _visible_chats(self, chats, state, query):
            query = query.strip().casefold()

            def matches(chat):
                if state in ("pending", "approved"):
                    return chat["enabled"] and chat[state]
                if state == "quarantined":
                    return chat["quarantined"]
                if state in ("on", "off"):
                    return bool(chat["enabled"]) == (state == "on")
                return not state

            return [chat for chat in chats if matches(chat) and query in self._title(chat).casefold()]

        def _chat_selection(self, chat_ids, *, approve):
            filters = self._history_filters()
            source = filters.get("source", "")
            chats = (chat for chat in vault.history_chats() if not source or chat["source"] == source)
            visible = self._visible_chats(chats, filters.get("state", ""), filters.get("q", ""))
            chosen = set(chat_ids)
            selected = tuple(chat["conversation_id"] for chat in visible if chat["enabled"]
                             and (chat["conversation_id"] in chosen or (not approve and not chosen))
                             and (approve or chat["approved"]))
            batch = ""
            if selected:
                batch = secrets.token_urlsafe(18)
                chat_batches[batch] = selected
                if len(chat_batches) > 32:
                    del chat_batches[next(iter(chat_batches))]
            if approve:
                count = vault.approve_history_chats(selected, source=source)
                # Newly approved chats leave the pending queue. Keep the selection visible.
                if count and filters.get("state") == "pending":
                    filters.pop("state")
                return self._redirect(url(view="library", **filters, approved=count, batch=batch))
            if not batch:
                return self._index("Select approved chats to export.")
            return self._redirect(url("/huggingface", **filters, batch=batch))

        def _source_switcher(self, chats, source):
            links = []
            present = {chat["source"] for chat in chats} | {source}
            defaults = ("", "codex", "claude-code", "opencode")
            for key in (*defaults, *(key for key in SOURCES if key in present and key not in defaults)):
                name = f'{source_logo(key)}{SOURCE_NAMES[key]}' if key else "All chats"
                count = sum(not key or chat["source"] == key for chat in chats)
                current = ' aria-current="page"' if key == source else ""
                target = url(view="library", **(self._history_filters() | {"source": key}))
                links.append(f'<a href="{escape(target)}"{current}>{name} <span>{count}</span></a>')
            return f'<nav class="source-switcher" aria-label="Chat sources">{"".join(links)}</nav>'

        def _import_from_path(self, source, *, expanded):
            action = escape(url("/import", source=source))
            return f"""
<details class="message source-import"{" open" if expanded else ""}>
  <summary>Import from a file or folder</summary>
  <form class="filter" method="post" action="{action}">
    <label for="source-path">Local transcript path</label>
    <input id="source-path" name="path" maxlength="4096" placeholder="/path/to/transcript.jsonl" required>
    <button>Import</button>
  </form>
</details>"""

        def _index(self, notice=""):
            chats = vault.history_chats()
            source = self._selected_source()
            state = self.query.get("state", "")
            selected = [c for c in chats if not source or c["source"] == source]
            query = self.query.get("q", "").strip()
            visible = self._visible_chats(selected, state, query)
            approved = sum(c["approved"] for c in visible if c["enabled"])
            pending = sum(c["pending"] for c in visible if c["enabled"])
            if "approved" in self.query:
                count = self.query["approved"]
                notice = ("No pending messages to approve." if count == "0" else
                          f"Approved {count} {'message' if count == '1' else 'messages'}.")
            if "imported" in self.query:
                pairs = self.query["imported"]
                notice = f"Imported {pairs} new {'chat pair' if pairs == '1' else 'chat pairs'}."
                if self.query.get("files") == "0":
                    notice = "No local transcripts found."
                elif pairs == "0" and self.query.get("duplicates", "0") != "0":
                    notice = "No new pairs. These chats were already imported."
                elif pairs == "0" and not selected and self.query.get("unreadable", "0") == "0":
                    notice += " The files had no completed prompt and response pairs."
                if self.query.get("malformed", "0") != "0":
                    count = self.query["malformed"]
                    notice += f" Skipped {count} malformed {'line' if count == '1' else 'lines'}."
                if self.query.get("paused", "0") != "0":
                    notice += " Skipped turns from paused chats."
                if self.query.get("unreadable", "0") != "0":
                    count = self.query["unreadable"]
                    notice += f" Could not read {count} transcript {'file' if count == '1' else 'files'}."
                if self.query.get("activity", "0") != "0":
                    notice += " Added activity to previously imported chats. Review those chats before uploading."
                if self.query.get("activity_only", "0") != "0":
                    notice += " Saved additional local tool activity."
            status = f'<p class="notice" role="status">{escape(notice)}</p>' if notice else ""
            if not chats and not source and not notice and not self.query.get("view") and not query and not state:
                return self._welcome()
            if not chats and not source and not query and not state:
                return self._render(f"""
<header><div class="intro"><h1>Chat history</h1>
<p>Review saved prompts, answers, and chat activity before uploading.</p></div></header>
{status}<section class="message empty"><h2>Your chat history is empty</h2>
<p>Import a saved session to review its prompts and answers.</p>
<a class="button primary" href="{escape(url('/import'))}">Import chats</a></section>""")
            source_options = []
            for key, label in (("", "All sources"), *SOURCE_NAMES.items()):
                count = sum(not key or c["source"] == key for c in chats)
                option_selected = " selected" if source == key else ""
                source_options.append(f'<option value="{key}"{option_selected}>{label} ({count})</option>')
            options = "".join(
                f'<option value="{key}"{" selected" if state == key else ""}>{label}</option>'
                for key, label in CHAT_STATES.items()
            )
            can_approve = pending > 0
            can_export = approved > 0
            selectable = can_approve or can_export
            checked_ids = set(chat_batches.get(self.query.get("batch", ""), ()))
            cards = []
            for chat in visible:
                pending_count = chat["pending"]
                review = f'<span class="badge pending">{pending_count} to review</span>' if pending_count else ""
                if chat["approved"]:
                    pairs = chat["approved"]
                    review += f'<span class="badge approved">{pairs} approved {"pair" if pairs == 1 else "pairs"}</span>'
                if chat["quarantined"]:
                    review += f'<span class="badge quarantined">Quarantined · {chat["quarantined"]}</span>'
                chat_id = chat["conversation_id"]
                title = escape(self._title(chat))
                detail = escape(url("/chat", chat=chat_id, **self._history_filters()))
                checkbox = ""
                if selectable:
                    eligible = chat["enabled"] and (pending_count or chat["approved"])
                    flags = (" data-pending" if pending_count else "") + (" data-approved" if chat["approved"] else "")
                    if not eligible:
                        flags += " disabled"
                    elif chat_id in checked_ids:
                        flags += " checked"
                    checkbox = (f'<input class="chat-select" type="checkbox" form="chat-approval" name="chat_id" '
                                f'value="{escape(chat_id)}" aria-label="Select {title}"{flags}>')
                count = chat["messages"]
                message_count = f"{count} {'message' if count == 1 else 'messages'}"
                cards.append(
                    f'<li class="chat-row">{checkbox}<div class="chat-main">'
                    f'<div class="chat-meta">{source_badge(chat["source"])} {review}</div>'
                    f'<a class="chat-title" href="{detail}">{title}</a>'
                    f'<span class="chat-meta">{message_count}</span></div>'
                    f'{self._switch(chat, source=source, state=state, q=query)}</li>'
                )
            import_options = ""
            if source:
                source_name = SOURCE_NAMES[source]
                has_files = bool(selected) or bool(history_files(source, export_root=config.data_dir / "history"))
                import_options = self._import_from_path(source, expanded=not has_files)
            if cards:
                listing = f'<ul class="chat-list">{"".join(cards)}</ul>'
            elif source and not selected:
                explanation = ("Local transcripts are ready to import." if has_files
                               else "DEM found no saved transcripts on this device. You can import one from a local file or folder.")
                listing = f'<div class="empty"><h2>No {source_name} chats yet</h2><p>{explanation}</p></div>'
            else:
                listing = '<div class="empty"><h2>No chats match these filters</h2><p>Try a different source, title or status.</p></div>'
            import_icon = source_logo(source) if source else _icon("import")
            import_label = f"Import {SOURCE_NAMES[source]} chats" if source else "Import chats"
            approval = ""
            export_button = ""
            if can_export:
                export_action = escape(url("/huggingface/prepare", source=source, state=state, q=query))
                export_button = (f'<button id="chat-export" class="primary" form="chat-approval" '
                                 f'formaction="{export_action}">{_icon("hub")}Export to Hugging Face</button>')
            if selectable:
                action = escape(url("/chats/approve", source=source, state=state, q=query))
                approve_button = '<button id="approve-selected">Approve selected chats</button>' if can_approve else ""
                approval = f"""
    <form id="chat-approval" class="bulk-approval" method="post" action="{action}">
      <label class="select-all" hidden><input type="checkbox" id="select-all-chats"> Select all chats</label>
      <span id="selection-count" aria-live="polite"></span>{approve_button}
    </form>"""
            clear = (f'<a class="clear" href="{escape(url(view="library"))}">Clear filters</a>'
                     if query or state or source else "")
            self._render(f"""
<header><div class="intro"><h1>Chat history</h1></div>
<div class="actions history-actions">
  <a class="button{' primary' if not can_export else ''}" href="{escape(url('/import', source=source))}">{import_icon}{import_label}</a>
  {export_button}
</div></header>
{status}{self._source_switcher(chats, source)}
<div class="stats" aria-label="Chat summary">
  <div>{_icon("history")}<span>{"Matching chats" if query or state else "Total chats"}</span><strong>{len(visible)}</strong></div>
  <div>{_icon("pending")}<span>Messages to review</span><strong>{pending}</strong></div>
  <div>{_icon("approved")}<span>Approved pairs</span><strong>{approved}</strong></div>
</div>
<div class="section-intro"><h2>Conversations <span>{len(visible)}</span></h2>
<p>Turning a chat off pauses imports and excludes it from new releases.</p></div>
<section class="panel" aria-label="Conversations">
  <div class="toolbar">
    <form class="filter" action="/" method="get"><input type="hidden" name="token" value="{escape(token)}">
      <label class="search">{_icon("search")}<input type="search" name="q" aria-label="Search chat titles" placeholder="Search chat titles" value="{escape(query)}"></label>
      <select name="source" aria-label="History source">{"".join(source_options)}</select>
      <select name="state" aria-label="Chat status">{options}</select><button>Filter</button>{clear}
    </form>
    {approval}
  </div>
  {listing}
</section>{import_options}""")

        def _chat(self, notice=""):
            chat_id = self.query.get("chat", "")
            chat = next(iter(vault.history_chats(chat_id)), None)
            if chat is None:
                return self._send("Chat not found", 404)
            events = vault.history_messages(chat_id)
            first_activity = next((event.id for event in events if _visible_activity(event)), None)
            expand_tools = self.query.get("tools") == "open"
            messages = []
            model_history = []
            previous_model = ""
            tools = []
            pair_numbers = {}
            for event in events:
                switches = {}
                for index, step in enumerate(_visible_activity(event)):
                    model = step.get("model")
                    if model and model != previous_model:
                        model_history.append((model, _model_anchor(event.id, index)))
                        switches[index] = "Switched to" if previous_model or step["type"] == "model_change" else "Using"
                        previous_model = model
                    if step["type"] == "tool_call":
                        name = step["text"]
                        tools.append((name, _tool_anchor(event.id, index), _tool_status(step)))
                model = event.model_hint if event.role == "response" else ""
                response_switch = False
                if model and model != previous_model:
                    model_history.append((model, _model_anchor(event.id)))
                    response_switch = bool(previous_model)
                    previous_model = model
                turn = event.metadata.get("history_turn")
                pair = pair_numbers.setdefault(turn, len(pair_numbers) + 1) if turn else None
                messages.append(self._message(event, pair=pair, activity_anchor=event.id == first_activity,
                                              expand_tools=expand_tools, switches=switches,
                                              response_switch=response_switch))
            snapshot, pending_ids = vault.history_review_snapshot(events)
            outcome_target = vault.history_outcome_target(events)
            outcome = outcome_target.task_outcome if outcome_target else None
            evidence = collect_task_evidence(step for event in events
                                             if not event.quarantine_reason and event.consent != "rejected"
                                             for step in event.activity)
            if not messages:
                messages.append('<div class="empty"><h2>No saved messages</h2><p>Turn on this chat and import again.</p></div>')
            model_status = ""
            if model_history:
                names = "".join(f'<li><a href="#{escape(anchor)}"><code>{escape(model)}</code></a></li>'
                                for model, anchor in model_history)
                model_status = f'<section class="message chat-activity-status"><h2>Models used</h2><ol class="model-list">{names}</ol></section>'
            status = f'<p class="notice" role="status">{escape(notice)}</p>' if notice else ""
            activity_link = '<p><a href="#chat-activity">View chat activity</a></p>' if first_activity else ""
            refresh = ""
            if events and chat["enabled"]:
                refresh = (f'<form method="post" action="{escape(self._chat_url("/chat/activity"))}">'
                           '<button>Check saved chat for activity</button></form>')
            if tools:
                names = "".join(f'<li><a href="#{escape(anchor)}"><code>{escape(name)}</code> '
                                f'<span>{escape(state)}</span></a></li>' for name, anchor, state in tools)
                href = self._chat_url(tools="closed" if expand_tools else "open") + "#tool-calls"
                label = "Collapse all tool calls" if expand_tools else "Expand all tool calls"
                count = len(tools)
                title = f"{count} tool {'call' if count == 1 else 'calls'}"
                activity_status = f"""
<section class="message chat-activity-status" id="tool-calls">
<div class="tool-overview-head"><h2>{title}</h2><a href="{escape(href)}">{label}</a></div>
<ol class="tool-list" aria-label="Tool calls in transcript order" tabindex="0">{names}</ol>{refresh}</section>"""
            else:
                activity_status = (f'<div class="no-tools"><p>No saved tool calls</p>{refresh}</div>'
                                   if events else "")
            guidance = ("Review the prompts, answers, and activity below." if snapshot
                        else "Review the saved messages and tool activity below.")
            action = ""
            if chat["enabled"] and (snapshot or outcome_target):
                outcome_field = ""
                if outcome_target:
                    selected = outcome or "unspecified"
                    options = "".join(f'<option value="{key}"{" selected" if key == selected else ""}>{name}</option>'
                                      for key, name in (("unspecified", "Leave unspecified"), *TASK_OUTCOMES.items()))
                    outcome_field = f"""
  <input type="hidden" name="outcome_target" value="{escape(outcome_target.id)}">
  <div class="outcome-field"><label for="task-outcome">Did this solve the task? <span>Optional</span></label>
  <select id="task-outcome" name="task_outcome">{options}</select></div>"""
                label = "Approve entire chat" if snapshot else "Continue to upload"
                action = f"""
<form class="review-actions" method="post" action="{escape(self._chat_url("/chat/approve"))}">
  <input type="hidden" name="snapshot" value="{escape(snapshot)}">
  {outcome_field}
  <button class="primary">{label}</button>
</form>"""
            evidence_panel = _evidence_panel(evidence, outcome, can_review=bool(outcome_target and chat["enabled"]))
            filters = self._history_filters()
            jump = ""
            if pending_ids:
                count = len(pending_ids)
                jump = (f'<a class="button" href="#message-{escape(pending_ids[0])}">'
                        f'{_icon("pending")}{count} to review ↓</a>')
            self._render(f"""
<a class="back" href="{escape(url(view="library", **filters))}">← Back to chat history</a>
<header><div class="intro">{source_badge(chat["source"])}<h1>{escape(self._title(chat))}</h1>
<p>{guidance}</p>{activity_link}</div>
<div class="actions">{jump}{self._switch(chat, view="chat", **filters)}</div></header>
{status}{model_status}{evidence_panel}{activity_status}<div class="messages">{"".join(messages)}</div>
<div class="chat-approve">{action}</div>""")

        def _message(self, event, *, pair=None, activity_anchor=False, expand_tools=False, switches=(),
                     response_switch=False):
            role = "Prompt" if event.role == "prompt" else "Response"
            label = f"{role} · Pair {pair}" if pair else f"{escape(event.source)} · {role}"
            filters = self._history_filters()
            message_id = escape(event.id)
            reject = escape(url("/reject", id=event.id, **filters))
            model_badge = ""
            if event.role == "response" and event.model_hint:
                prefix = "Switched to " if response_switch else ""
                model_badge = (f'<span class="model-badge" id="{escape(_model_anchor(event.id))}">'
                               f'{prefix}<code>{escape(event.model_hint)}</code></span>')
            activity = ""
            if _visible_activity(event):
                steps = []
                for index, step in enumerate(_visible_activity(event)):
                    if index in switches:
                        anchor = escape(_model_anchor(event.id, index))
                        model = f'<strong>{switches[index]} <code>{escape(step["model"])}</code></strong>'
                        steps.append(f'<li class="model-switch" id="{anchor}">{model}</li>')
                    if step["type"] == "model_change":
                        continue
                    if step["type"] == "tool_call":
                        steps.append(_tool_step(step, event.id, index, expand_tools))
                    else:
                        title = "Rationale summary" if step["type"] == "rationale" else "Progress note"
                        steps.append(f'<li><strong>{title}</strong>{_message_text(step["text"])}</li>')
                anchor = ' id="chat-activity"' if activity_anchor else ""
                activity = (f'<details class="activity"{anchor} open><summary>Chat activity</summary>'
                            f'<ol>{"".join(steps)}</ol></details>')
            if event.role == "activity":
                preview = _message_text(event.redacted_text or "")
                title = ("Subagent tool activity" if event.metadata.get("history_activity_origin") == "subagent"
                         else "Tool activity without a final reply")
                return (f'<article class="message"><h2>{title}</h2>'
                        f'<p class="review-redactions">Stored locally for this conversation.</p>{preview}{activity}</article>')
            if event.quarantine_reason:
                discard = ('<p class="review-redactions">Discarded</p>' if event.consent == "rejected" else
                           f'<form method="post" action="{reject}"><button>Discard</button></form>')
                return (f'<article class="message" id="message-{message_id}"><div class="message-head"><h2>{label}</h2>{model_badge}</div>'
                        f'<p class="notice">{role} held locally ({escape(event.quarantine_reason)}).</p>{activity}'
                        f'{discard}</article>')
            redacted = event.redacted_text or ""
            final = escape(redacted)
            rendered_text = _message_text(redacted)
            counts = summarize_redactions(redacted)
            redaction_summary = " · ".join(f"{escape(category.replace('_', ' ').lower())} ({count})"
                                          for category, count in counts.items())
            redactions = f'<p class="review-redactions">Redacted {redaction_summary}</p>' if counts else ""
            changes = ""
            if event.text != redacted:
                diff = "".join(difflib.ndiff(event.text.splitlines(keepends=True), redacted.splitlines(keepends=True)))
                changes = f'<details><summary>Redaction diff</summary><pre>{escape(diff)}</pre></details>'
            approve = escape(url("/approve", id=event.id, **filters))
            edit = escape(url("/edit", id=event.id, **filters))
            return f"""<article class="message" id="message-{message_id}"><div class="message-head"><h2>{label}</h2>
{model_badge}<span class="badge {escape(event.consent)}">{escape(event.consent.capitalize())}</span></div>
{activity}
{rendered_text}
{redactions}
{changes}
<div class="actions">
<form method="post" action="{approve}"><button class="primary">Approve</button></form>
<form method="post" action="{reject}"><button>Reject</button></form></div>
<details><summary>Edit final text</summary>
<form method="post" action="{edit}">
<textarea name="text" aria-label="Final text" rows="5">{final}</textarea>
<button>Approve edited text</button></form></details></article>"""

        def _captures(self):
            events = vault.list_captures("pending", include_history=False)
            messages = "".join(self._message(event) for event in events)
            bulk = (f'<form method="post" action="{escape(url("/bulk-approve-clean"))}">'
                    '<button>Approve local captures</button></form>'
                    if any(event.source in ("ollama", "manual") and not event.quarantine_reason for event in events) else "")
            empty = (f'<section class="message empty"><h2>No pending captures</h2>'
                     f'<p>Captures from local models and proxies appear here. For a saved chat, import its transcript.</p>'
                     f'<a class="button" href="{escape(url("/import"))}">Import a chat</a></section>')
            self._render(f"""<header><div class="intro"><h1>Other captures</h1>
<p>Review pending captures from local models, proxies, and manual entry.</p></div>
{bulk}</header><div class="messages">{messages or empty}</div>""",
                         "captures")

    return Handler


def _start_review(config: Config, vault: Vault):
    token = config.get("review", "token") or secrets.token_urlsafe(24)
    config.set("review", "token", token)
    config.save()
    port = int(config.get("review", "port", 8787))
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(config, vault, token))
    return server, f"http://127.0.0.1:{server.server_port}/?{urlencode({'token': token})}"


def start_review(config: Config, vault: Vault) -> str:
    server, url = _start_review(config, vault)
    threading.Thread(target=server.serve_forever, name="dem-review", daemon=True).start()
    return url


def serve_blocking(config: Config, vault: Vault, *, open_browser: bool = False) -> None:
    server, url = _start_review(config, vault)
    with server:
        print("DEM review UI (localhost only):", url, flush=True)
        if open_browser:
            threading.Thread(target=webbrowser.open_new_tab, args=(url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nReview UI stopped.")
