# NIGHT CITY — MASTER PLAN & PROJECT MEMORY

> **Purpose:** this is the single living source of truth for the NIGHT CITY project across ChatGPT conversations, Codex/Astra sessions, and development windows.
>
> **Last updated:** 2026-12-13  
> **Document status:** initial baseline created; current implementation state must be re-verified against the repository and the user's latest Codex report.  
> **Repository:** https://github.com/vovikchuma7-ops/NIGHT_CITY_NEXT

---

## 0. Rules for maintaining this document

1. Before preparing any new development task, read this document first and reconcile it with the latest user decisions, current GitHub state, and the latest Codex/Astra report.
2. After each accepted project milestone, update this document in the same working session. Record what changed, evidence, tests, commit/PR, remaining defects, and the next step.
3. Never mark a feature **DONE** based only on an agent's claim. Require reproducible evidence: test output, screenshots from the running app, logs, artifact paths, install/launch results, or user confirmation where physical interaction is required.
4. Keep these states distinct: **PLANNED**, **IN_PROGRESS**, **IMPLEMENTED_UNVERIFIED**, **VERIFIED**, **BLOCKED**, **NOT_TESTED**, **ACCEPTED_BY_USER**.
5. Preserve decisions and history. Do not silently overwrite an earlier decision; add a dated decision/change-log entry and explain what supersedes it.
6. Do not invent current branch names, commits, test counts, installed models, tool counts, file paths, or working capabilities. Re-check them.
7. Do not reset, force-push, rewrite history, merge PRs, change `main`, delete user data, replace models, or perform other irreversible/high-risk actions without the user's explicit approval.
8. Preserve existing project data, models, settings, credentials, generated media, and backups. Back up before substantial changes.
9. Development priority is **correct completion and quality over speed**. Prefer sequential execution of heavy tasks; do not overload the user's PC by loading multiple large models at once.
10. The user is not a programmer. Instructions for manual actions must be explicit, minimal, and step-by-step. Prefer Codex/Astra automation when safe and available.
11. ChatGPT acts as project architect, reviewer, and continuity keeper. Codex/Astra are implementation agents. ChatGPT must independently assess their reports against this document.
12. After every milestone, append an entry to **Section 15 — Change log** and update the status tables.

## 1. Product vision

Build **NIGHT CITY**: a fully local-first, capable, extensible AI desktop complex for Windows. It must become a real everyday Windows application, not merely a web page opened in a browser. It combines a central AI brain, task orchestration, agents, tools, memory/knowledge, supervised learning and self-improvement, multimodal capabilities, and an integrated Video Studio.

The project must be developed by improving and integrating the existing NIGHT_CITY_NEXT codebase. Do not rewrite everything from scratch unless a documented audit proves that a specific component must be replaced.

The finished product must be genuinely usable, stable, safe, visually coherent, and honest about what is and is not implemented.

## 2. User-approved foundational decisions

| Area | Approved decision |
|---|---|
| Core deployment | **Fully local** core and local models |
| Capability scope | **ALL** — broad capability scope |
| Autonomy | **SUPERVISED** — autonomous work within approved limits; confirmation for risky actions |
| Execution priority | Completion, correctness, and quality over speed |
| Heavy workloads | Sequential queue/resource management; avoid unnecessary parallel model loading |
| Product shell | Native-feeling Windows desktop application |
| Existing codebase | Continue and integrate existing project; no unjustified rewrite |
| Video Studio | Integrated dedicated workspace; mature engines/libraries may be used underneath |
| Main development order | Stabilize/finish main AI brain and desktop product; expand advanced Video Studio and learning capabilities in a controlled sequence |
| Design | Follow the user's supplied visual references; original NIGHT CITY identity, not a JARVIS clone |

### 2.1 Local-first boundary

The central brain, orchestrator, local model runtime, memory, knowledge base, agents, permissions, and ordinary local workflows must work without mandatory cloud services. Internet access may be used for research, downloads, and optional external services. Gmail, GitHub, Drive, Calendar, and similar integrations require their own explicit OAuth/API/MCP authorization. Access granted to ChatGPT does not automatically grant access to NIGHT CITY.

### 2.2 Supervised autonomy and safety

- Safe, reversible, low-risk actions may run automatically within configured permissions.
- External, destructive, irreversible, financial, privacy-sensitive, or system-critical actions require explicit confirmation.
- The permission manager must enforce policy at execution time, not merely display a warning.
- Maintain audit logs, evidence, backups, rollback, and a hard denylist for catastrophic actions.
- The CRITIC must evaluate actual execution evidence and outputs, not just model-generated claims.

## 3. Windows Desktop Application — mandatory acceptance target

The user expects a real Windows application:
- Own application window and identity; packaged `.exe` installer (and/or `.msi`) plus uninstaller.
- Desktop and Start Menu shortcuts.
- System tray, Windows notifications, minimize-to-tray and restore.
- Persistent chat history, settings, and project data.
- Optional Windows startup.
- Safe update process with backup and rollback.
- Local backend and models launched/managed as part of the application lifecycle.
- Normal use must not require manually opening Chrome/Edge, PowerShell, or a backend server.
- All workspaces — main chat, agents, research, settings, Video Studio — live inside one desktop shell.
- A browser-based diagnostic interface may remain as a secondary developer tool, not the primary product.

**Final acceptance condition:** an ordinary user can install NIGHT CITY, launch it from its shortcut, use its core functions, close it, and launch it again without manual server/browser steps. Installation, upgrade, uninstall, reinstall, persistence, and recovery must be tested.

## 4. Design and visual references — mandatory, not optional

The user supplied four visual references and earlier concept images. These are binding visual/functional guidance:
1. **AI Developer Workspace:** main AI conversation with contextual data/development panels.
2. **Professional Video Studio:** preview, multi-track timeline, scopes, editing controls.
3. **AI Agents Management:** agents, task execution, progress, evidence, and approval requests.
4. **Minimal Main Chat:** clean main conversation with left navigation/sidebar.

Design requirements:
- Create a distinct NIGHT CITY visual identity. Do not copy JARVIS/Iron Man HUD or substitute an arbitrary Cyberpunk theme for the actual references.
- Match the references' composition, hierarchy, panel placement, density, and workflow as closely as practical.
- Use real interactive UI components and live data, not static screenshots pretending to be working controls.
- Main chat should remain clean and conversational. Agents are coordinated by the main AI, not exposed as unrelated chatbots.
- Left slide-out sidebar for chats, agents, workspaces, and navigation; support multiple chats/tabs.
- Separate detailed research/reasoning trace view while keeping the main conversation readable.
- Persistent input and send control, stop-generation, copy/paste.
- Remove radio-mode behavior and the separate “speak answer” button.
- Optional real-time voice conversation toggle; preferred female voice, with waveform/ECG animation only while the assistant is speaking.
- Test Windows display scaling at 100%, 125%, and 150%, long messages, scrolling, empty/error/loading states, and resizing.

**Reference asset warning:** the full technical assignment previously contained placeholders for images 1–4, not the actual image files. If Codex cannot access the original images independently, the user must attach them to the task or they must be added to the repository. Do not claim exact visual matching without comparing against the actual originals.

## 5. Main AI Brain — target architecture

The central system should contain clearly separated, testable components:
- Main Chat / conversation state.
- Model Router and model profiles.
- Task Orchestrator and Planner.
- MANAGER / delegation coordinator.
- Executor with bounded execution and cancellation.
- Specialized agents (research, code, files, system, memory, vision, voice, media, etc.).
- Tool Registry with capability metadata.
- Permission Manager with supervised approval gates.
- Memory and Knowledge Base.
- Evidence Store / execution receipts.
- CRITIC / independent quality gate.
- Resource Manager for CPU, RAM, VRAM, disk, model loading/unloading, and task queue.
- Logging, diagnostics, recovery, and rollback.

A registered tool is not necessarily usable. Track tool lifecycle separately:
**registered → enabled → available → executed → verified**.
Never report a tool as working merely because it appears in a registry.

Complex tasks should follow a traceable lifecycle:
**understand → plan → permission check → execute → collect evidence → CRITIC review → deliver result → record learning**.
Long tasks need progress reporting, cancellation, checkpoint/recovery, and clear final status.

## 6. Local models and Model Router

The user selected a **multi-model system** for maximum practical capability on this PC, rather than relying on one model for every task.

Known hardware baseline:
- NVIDIA RTX 3060, 12 GB VRAM.
- 16 GB system RAM.
- HDD.
- Windows 10/11.

Historical model candidates and components to benchmark (not pre-approved winners):
- Qwen3:4b and Qwen3.5:4b.
- Qwen2.5-Coder:7b and other coding models.
- Gemma family, including compact multimodal variants where available.
- DeepSeek distilled reasoning variants.
- Llama compact variants.
- Mistral/Ministral compact variants.
- Microsoft Phi family.
- OCR models such as GLM-OCR and embedding models such as BGE-M3 where useful.
- Runtimes to compare: Ollama, llama.cpp, LM Studio, and other genuinely useful free/local options.

Historical reports (must be re-run on the current code and hardware before making decisions):
- Qwen3:4b reportedly scored 0/12 on a strict direct-task battery, about 83.75 tok/s, cold load 28.22 s, VRAM 2.96 GB, peak RAM 12.30 GB.
- Qwen3.5:4b reportedly scored 12/12 on that battery, about 60.10 tok/s, cold load 40 s, VRAM 2.93 GB, peak RAM 11.18 GB.
- Qwen3.5 strict chat test reportedly passed CRITIC, but Qwen3:4b was still active in the main configuration at that time.

These are historical claims, not current verified facts. Repeat benchmarks on the current build: Russian quality, reasoning, long context, tool calling, agent delegation, code, vision, reliability, cold/warm load, RAM/VRAM, speed, fallback, restart, and long dialogues. Keep the current fallback until a replacement demonstrates clear measured benefit. Load specialist models on demand and unload them when appropriate. Never assume all models can remain resident simultaneously.

## 7. Learning Core — ALL + SUPERVISED

The system's long-term development should include:
1. **Memory:** user-approved preferences, project context, task history, successful procedures, and error/fix history.
2. **Knowledge Base:** ingest and retrieve relevant documents, code, images, video, and other materials with provenance.
3. **Skill acquisition:** discover, inspect, sandbox, practice, evaluate, version, and reuse skills.
4. **Model adaptation:** prepare datasets and evaluate local LoRA/fine-tuning only where it yields measurable improvement and fits hardware.
5. **Self-improvement:** analyze failures, propose code/tool/workflow improvements, implement in an isolated branch or copy, test, compare, and roll back if worse.

Important distinctions:
- Memory/knowledge/skills are not the same as changing LLM weights.
- Reading a skill description is not proof of mastery; practice and evaluation are required.
- The system may investigate and test safe improvements autonomously, but replacement of the primary model, architecture changes, destructive changes, and important code changes require user approval.
- Track measurable progress, evaluation datasets, versions, provenance, CRITIC results, and rollback points.

## 8. Skills, agents, MCP, plugins, and integrations

Future capability expansion should evaluate reusable open skills, agent frameworks, MCP servers, plugins, and external APIs rather than reinventing every integration.
- Candidate skill format: portable skill folders with `SKILL.md`, scripts, examples, and resources.
- Candidate orchestration/framework directions: LangGraph, CrewAI, Microsoft Agent Framework, and the existing orchestrator; choose only after compatibility and value review.
- MCP is a candidate protocol for connecting local tools and external services.
- Candidate integrations include GitHub, browser automation, filesystem, databases, Gmail, Calendar, Drive, and selected local Windows applications.

Security requirements:
- Verify source, license, dependencies, and maintenance.
- Inspect scripts and manifests before enabling.
- Run untrusted code in a sandbox with minimal permissions.
- Require explicit consent for external account authorization and risky actions.
- Record tool origin, granted scopes, execution logs, and revocation path.
- Do not introduce a framework merely for its name; first assess whether it can be integrated cleanly into the current architecture.

This expansion is a later workstream; do not distract Codex from the currently active final technical assignment unless the user changes priorities.

## 9. Video Studio — integrated workspace

The goal is a NIGHT CITY-owned Video Studio UI and workflow, using mature engines/libraries underneath rather than writing a complete editing engine from scratch or simply embedding another editor unchanged.

Technology candidates to assess:
- FFmpeg / ffprobe — processing, encoding, export, validation.
- MLT — editing engine and effects.
- OpenTimelineIO — timeline/project representation and interchange.
- ComfyUI and suitable local models — AI post-production workflows.

Core editing acceptance:
- Multi-track timeline, preview, import, trim, split, move/reorder clips.
- Audio tracks, transitions, titles/subtitles.
- Save/open editable projects.
- MP4 export; validate with ffprobe and full decode, not just file existence.
- Preserve source media; use checkpoints and non-destructive operations.

Advanced AI post-production goals:
- Face/skin retouching; hair/clothing/color/lighting changes while preserving identity.
- Temporal consistency across frames; no flicker, face drift, color jumps, or unstable masks.
- AI color grading / cinematic LUTs.
- Object removal, inpainting, background replacement.
- Segmentation, masks, tracking.
- Denoising, sharpening, face restoration, upscale toward 4K.
- Stabilization, frame interpolation, audio enhancement.
- Main-chat orchestration of editing tasks, with preview, original/result comparison, per-operation undo, and versions.

Never present single-frame processing as full temporally consistent video processing. State limitations honestly until the entire video pipeline has been validated.

## 10. Image, vision, voice, and media capabilities

- Vision: image understanding, OCR, document/image analysis, and screen/image workflows with clear privacy boundaries.
- Voice: local speech-to-text and text-to-speech, with clear recording/permission controls.
- Historical voice stack: faster-whisper and Piper; a Russian female Irina voice model was previously installed/generated in tests. Physical playback by the user was not confirmed; microphone/Whisper testing was not confirmed.
- Media generation: connect through resource-managed workers and queueing. Validate generated files and report exact limits.
- Do not mark microphone, speaker, camera, or physical-device functionality as verified unless the user or a reliable hardware test confirms it.

## 11. Historical media-generation / resource warning

A previous report described a Wan 2.1 T2V 1.3B + ComfyUI test on the RTX 3060:
- 17 frames at 256×256 were produced and packaged as an MP4 reported as 1280×720 H.264/AAC, approximately 0.7 seconds.
- A previous run reportedly took roughly 325 seconds.
- VRAM peaked around 10.8 GB; system RAM around 14.7–15.5 GB on a 16 GB machine.
- Earlier attempts encountered a HostBuffer.read_file_slice error before a later successful run.

These results demonstrate only a basic pipeline proof, not production-quality video generation. Re-check the frame-count/duration discrepancy, full decode, output quality, memory pressure, and queue/resource management. Reuse verified model files; do not re-download large assets without checking hashes and local availability.

## 12. External integrations and privacy

Potential integrations: GitHub, Gmail, Google Drive, Calendar, browser, and other useful services. Use official APIs/OAuth/MCP where appropriate. Each service needs explicit authorization, least-privilege scopes, clear connection status, revocation, and audit logging. Never imply that a ChatGPT connector automatically authorizes NIGHT CITY.

## 13. Development and Git safety workflow

Before substantial work, Codex must report:
- Repository root, active branch, HEAD, remote, dirty/clean state.
- Open PRs and CI status relevant to the task.
- Existing backups and data locations.
- Exact files and components it intends to change.
- Risks and rollback plan.

Rules:
- Work on a dedicated repair/feature branch.
- Do not change `main`, force-push, or merge without explicit permission.
- Do not discard dirty/uncommitted work.
- Make backups before risky changes.
- Avoid duplicate downloads and unnecessary model reinstalls.
- Keep changes small enough to test and revert.
- Preserve logs and evidence.
- The user must approve destructive or irreversible actions.

## 14. Current work status and next actions

### 14.1 Active assignment

The current active task is the user's **“NIGHT CITY — ЕДИНОЕ ФИНАЛЬНОЕ ТЕХНИЧЕСКОЕ ЗАДАНИЕ ДЛЯ CODEX”** (FINAL; 21 sections and appendices A/B/C), supplied in the conversation on 2026-12-13 and discussed in detail.

It covers:
- Full audit and repair of the existing project.
- Windows desktop application and installer.
- Four-reference UI implementation.
- Main AI Brain, orchestration, agents, tools, permissions, memory, evidence, CRITIC.
- Model and runtime benchmarking.
- Learning Core ALL/SUPERVISED.
- Video Studio and ComfyUI/Wan integration.
- Voice, vision, external integrations.
- Full regression, acceptance scenarios, severity-based defect handling, and final report.

**Status: IN_PROGRESS / awaiting Codex completion report.** The user reported that Codex's token limit was reached before it completed all requested work. Do not assume the assignment is complete. Do not replace it with a new broad task. First let Codex finish this exact assignment, then audit its final evidence against the complete original specification.

### 14.2 Historical repository references — verify before use

Earlier project notes mentioned:
- Repository: `vovikchuma7-ops/NIGHT_CITY_NEXT`.
- A historical working branch: `repair/windows-local-acceptance-2026-12`.
- Historical HEAD: `5c6d21f`.
- Another README instruction referenced `repair/capability-fastpath-priority-2026-12`.

These are historical references only. The actual current branch, HEAD, local dirty state, and Codex working copy must be checked before further implementation. Never reset to the historical SHA simply because it appears here.

### 14.3 Reported implementation evidence from earlier sessions — not current acceptance

Previous Codex reports described:
- Electron desktop shell and NSIS installer.
- Backend/frontend tests (counts varied between reports, including 101 backend and 8 frontend tests).
- Backend startup, UI HTTP 200, WebSocket checks, persistence, and installer tests.
- A first functional Video Studio version and basic Wan/ComfyUI generation.
- Piper WAV generation and local voice packages.
- Agent/tool counts varying across reports (including 69 and 70 tools).

All of these are historical claims. Re-verify against the latest branch and final Codex artifacts. Physical microphone and speaker tests were not confirmed. Exact visual matching to the four references and full professional multitrack editing were not yet proven.

### 14.4 Immediate sequence

1. **Finish the existing FINAL Codex assignment** without adding the future skills/model-expansion task.
2. Obtain Codex's complete report, changed-file list, commit/PR references, test logs, screenshots, installer artifacts, known defects, and NOT_TESTED list.
3. Audit every requirement against evidence. Separate VERIFIED, IMPLEMENTED_UNVERIFIED, NOT_TESTED, BLOCKED, and FAILED.
4. Fix P0/P1 defects and repeat regression/acceptance tests.
5. Ask the user to physically test device-dependent functions where necessary.
6. Update this document with accepted milestone results and remaining work.
7. Only then prepare the next scoped plan: model/runtime benchmark refresh, reusable skills/agents/MCP/plugins, and remaining Learning Core / Video Studio improvements.

### 14.5 Repository documentation debt — discovered 2026-12-13

The README.md on the inspected `repair/windows-local-acceptance-2026-12` branch still presents the project as **J.A.R.V.I.S.**, describes an Iron-Man HUD/British-butler persona, and contains claims and setup instructions that may not match the user's approved NIGHT CITY direction or current implementation. This is a documentation/product-identity inconsistency to audit and correct in a later scoped task. It was not changed while creating this master plan. Do not treat README claims as verified feature evidence.

## 15. Milestone ledger

| Milestone | Status | Acceptance evidence / next action |
|---|---|---|
| Existing project audit and final repair | IN_PROGRESS | Await Codex completion report; audit against the 21-section FINAL assignment |
| Windows desktop packaging and lifecycle | IMPLEMENTED_UNVERIFIED | Re-check clean install, shortcut launch, tray, persistence, update/rollback, uninstall/reinstall |
| Main AI Brain and orchestration | IMPLEMENTED_UNVERIFIED | Re-check real task execution, delegation, permissions, evidence, CRITIC, long tasks |
| Four reference-based workspaces | IMPLEMENTED_UNVERIFIED | Compare running-app screenshots with the original four references |
| Model Router and model benchmark | IN_PROGRESS | Repeat controlled benchmark on current code and hardware; preserve fallback |
| Learning Core ALL/SUPERVISED | PLANNED / PARTIAL | Verify memory, knowledge, skill practice, safe self-improvement, optional LoRA evaluation |
| Video Studio core editing | IMPLEMENTED_UNVERIFIED | Prove real multitrack editing, project save/open, export and full decode |
| AI video post-production | PARTIAL / NOT_ACCEPTED | Verify temporal consistency per capability; do not overclaim |
| Wan/ComfyUI generation | IMPLEMENTED_UNVERIFIED | Re-run resource-controlled end-to-end pipeline and investigate duration discrepancy |
| Voice playback and microphone | NOT_TESTED by user | User physical playback and microphone test required |
| Skills, agent frameworks, MCP, plugin expansion | PLANNED | Defer until active FINAL assignment is audited |
| Final user acceptance | NOT_STARTED | Clean install, real workflows, persistence, recovery, device tests, user approval |

## 16. Evidence and reporting standard

For every milestone, record:
- Date and exact scope.
- Branch, commit SHA, PR, and changed files.
- Tests run, exact command/workflow, pass/fail counts, and logs.
- Real screenshots or videos for UI acceptance.
- Installer/artifact names and verified paths.
- Model/runtime versions, quantization, configuration, RAM/VRAM measurements.
- Actual tool execution evidence and outputs.
- Defects found, severity P0–P3, fixes, and regression results.
- What remains untested and why.
- User confirmation required.
- Final milestone status and next action.

A summary such as “all works” is not sufficient. A test passing does not prove unrelated features.

## 17. Definition of done

NIGHT CITY is not complete merely because it builds or a demo works. Completion requires:
- Stable Windows desktop installation and ordinary shortcut launch.
- Main chat and core AI tasks work end-to-end.
- Agents, tools, permissions, evidence, and CRITIC work in practice.
- Offline/local core works without mandatory cloud dependencies.
- Memory and persistent data survive restarts and upgrades.
- Model routing and resource management are reliable on the user's actual PC.
- The four required workspaces match the supplied references and their controls are functional.
- Video Studio meets the agreed core editing acceptance; advanced AI features are individually validated.
- Voice, vision, and integrations are truthfully marked verified or not tested.
- P0/P1 defects are resolved; remaining P2/P3 issues are documented.
- Backup, update, rollback, uninstall/reinstall, and recovery are tested.
- The user confirms ordinary use is satisfactory.

## 18. Change log

### 2026-12-13 — Initial master plan created and repository documentation issue logged
- Consolidated durable product vision, approved architecture decisions, UI requirements, desktop requirements, Learning Core, model strategy, Video Studio, security rules, historical implementation notes, and active Codex assignment.
- Explicitly marked historical reports as unverified until re-tested.
- Set the immediate priority: finish and audit the existing FINAL Codex assignment before adding new expansion tasks.
- Created this document on a dedicated documentation branch so `main` and the active implementation branch are not changed.

---

## Appendix: quick context for a new ChatGPT/Codex session

Read this document first. The most important current facts:
1. The user wants a fully local NIGHT CITY Windows desktop AI complex, not a browser-only app.
2. Approved architecture: ALL capability scope + SUPERVISED autonomy.
3. Quality/completion is more important than speed; heavy tasks should run sequentially.
4. The design must follow the four user-supplied visual references; do not copy JARVIS.
5. The main AI Brain and desktop application are core priorities; Video Studio is integrated and must become genuinely functional.
6. Use the existing repository; preserve data; do not change `main`, force-push, or merge without approval.
7. The active 21-section FINAL Codex assignment is still awaiting completion/report. Do not start a competing broad task.
8. After each accepted milestone, update this file with evidence and the next step.
