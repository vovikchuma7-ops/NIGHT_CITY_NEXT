import { useEffect, useRef, useState } from "react";
import ChatPanel from "./components/Chat/ChatPanel";
import CommandBar from "./components/Chat/CommandBar";
import ToolFeed from "./components/Tools/ToolFeed";
import { nextId, useStore } from "./lib/store";
import { wsClient } from "./lib/ws";
import "./workspaces.css";

const tabs = ["Чат", "Разработка", "Агенты", "Video Studio"] as const;
type Agent = { name: string; description: string; available_tools: string[] };

type Clip = { file: string; start: number; end: number; duration: number; title: string; effect: string };
type Timeline = { revision: number; clips: Clip[]; undo: boolean; redo: boolean };
const timelineUrl = "/api/studio/timeline";

function Studio({ send, active }: { send: (message: string) => void; active: boolean }) {
  const video = useRef<HTMLVideoElement>(null);
  const [timeline, setTimeline] = useState<Timeline>({ revision: -1, clips: [], undo: false, redo: false });
  const [index, select] = useState(0);
  const [busy, setBusy] = useState(false);
  const clip = timeline.clips[index];
  const duration = clip?.duration ?? 0;
  const [title, setTitle] = useState("");
  const [start, setStart] = useState(0);
  const [end, setEnd] = useState(0);
  const [scene, setScene] = useState("");
  const [error, setError] = useState("");
  const connected = useStore(s => s.connected);
  useEffect(() => {
    if (!active || !connected) { video.current?.pause(); return; }
    const controller = new AbortController();
    async function sync() {
      try {
        const r = await fetch(timelineUrl, { signal: controller.signal, cache: "no-store" });
        if (!r.ok) throw Error();
        const state: Timeline = await r.json();
        setTimeline(old => state.revision > old.revision ? state : old);
      } catch { if (!controller.signal.aborted) setError("Нет связи с таймлайном"); }
    }
    void sync();
    const timer = window.setInterval(sync, 1500);
    return () => { window.clearInterval(timer); controller.abort(); };
  }, [active, connected]);
  useEffect(() => {
    if (!clip) { select(0); setStart(0); setEnd(0); setTitle(""); return; }
    setStart(clip.start); setEnd(clip.end); setTitle(clip.title);
    if (video.current) { video.current.pause(); video.current.currentTime = clip.start; }
  }, [clip]);
  async function edit(action: string, fields: Record<string, unknown> = {}, file?: File) {
    setBusy(true); setError("");
    try {
      if (file) {
        const data = new FormData(); data.append("file", file);
        const upload = await fetch("/api/upload", { method: "POST", body: data });
        if (!upload.ok) throw Error("Ошибка импорта");
        fields.file = (await upload.json()).url.replace("/api/files/", "data/");
      }
      const r = await fetch(timelineUrl, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, revision: timeline.revision, index, ...fields }) });
      const state = await r.json();
      if (!r.ok) throw Error(typeof state.detail === "string" ? state.detail : "Проверьте границы клипа");
      setTimeline(old => state.revision > old.revision ? state : old);
      if (action === "add_clip") select(state.clips.length - 1);
      if (typeof fields.position === "number") select(fields.position);
    } catch (e) { setError(e instanceof Error ? e.message : "Ошибка изменения проекта"); }
    finally { setBusy(false); }
  }
  const locked = busy || timeline.revision < 0 || !connected;
  return <section className="nc-studio">
    <aside><h2>Медиатека</h2>
      <label className="nc-action">+ Импорт медиа<input hidden type="file" disabled={locked} accept="video/*,audio/*" onChange={e => {
        const selected = e.target.files?.[0];
        if (selected) void edit("add_clip", {}, selected);
        e.target.value = "";
      }} /></label>
      <small>{busy ? "Сохранение…" : timeline.revision >= 0 ? "Версия " + timeline.revision : "Открытие…"}</small>
      {timeline.clips.map((c, i) => <button key={i} aria-pressed={index === i} onClick={() => select(i)}>
        {i + 1}. {c.file.split("/").pop()} · {(c.end - c.start).toFixed(2)} с</button>)}
      <div>
        <button disabled={locked || !timeline.undo} onClick={() => edit("undo")}>Отменить</button>
        <button disabled={locked || !timeline.redo} onClick={() => edit("redo")}>Вернуть</button>
      </div>
      <button disabled={locked || !clip} onClick={() => send(
        "Вызови render_video только с revision=" + timeline.revision + ". Проверь результат и верни путь MP4."
      )}>Экспорт MP4 через чат</button>
      <h2>Wan 2.1</h2>
      <textarea placeholder="Опишите сцену" value={scene} onChange={e => setScene(e.target.value)} />
      <button disabled={!scene.trim() || !connected} onClick={() => send(
        "Вызови generate_wan_video один раз. Описание сцены: " + scene.trim() +
        ". Верни пути к MP4 и проекту Video Studio."
      )}>Создать через чат</button>
    </aside>
    <div className="nc-monitor">
      <video ref={video} controls playsInline src={clip ? "/api/studio/media?file=" + encodeURIComponent(clip.file) : undefined}
        onError={() => setError("Не удалось воспроизвести файл")}
        onLoadedMetadata={e => { e.currentTarget.currentTime = start; }}
        onTimeUpdate={e => { if (end && e.currentTarget.currentTime >= end) e.currentTarget.pause(); }} />
      {error && <p role="alert">{error}</p>}
      <div className="nc-track">
        <h2>Фрагмент · {start.toFixed(2)} – {end.toFixed(2)} с</h2>
        <input type="range" aria-label="Начало" min={0} max={duration} step="0.01" value={start}
          onChange={e => { const t = Math.min(end, +e.target.value); setStart(t); if (video.current) video.current.currentTime = t; }} />
        <input type="range" aria-label="Конец" min={0} max={duration} step="0.01" value={end}
          onChange={e => setEnd(Math.max(start, +e.target.value))} />
        <button disabled={end <= start} onClick={() => {
          if (video.current) { video.current.currentTime = start; void video.current.play(); }
        }}>▶ Просмотреть фрагмент</button>
        {clip && <fieldset disabled={locked} className="nc-edits">
          <button disabled={start >= end} onClick={() => edit("trim_clip", { start, end })}>Обрезать</button>
          <button onClick={() => edit("split_clip", { at: video.current?.currentTime })}>Разрезать</button>
          <button disabled={!index} onClick={() => edit("move_clip", { position: index - 1 })}>← Раньше</button>
          <button disabled={index === timeline.clips.length - 1} onClick={() => edit("move_clip", { position: index + 1 })}>Позже →</button>
          <select aria-label="Эффект" value={clip.effect} onChange={e => edit("set_effect", { effect: e.target.value })}>
            <option value="none">Без эффекта</option><option value="mono">Чёрно-белый</option><option value="fade">Затемнение</option>
          </select>
          <input aria-label="Титр" placeholder="Титр" maxLength={256} value={title} onChange={e => setTitle(e.target.value)} />
          <button onClick={() => edit("add_title", { title })}>Применить титр</button>
        </fieldset>}
      </div>
    </div>
  </section>;
}

export default function Workspaces({ onClassic }: { onClassic: () => void }) {
  const [tab, setTab] = useState<typeof tabs[number]>("Чат");
  const [agents, setAgents] = useState<Agent[]>([]);
  const [failure, setFailure] = useState(false);
  const [name, setName] = useState("manager");
  const [code, setCode] = useState("");
  const [filename, setFilename] = useState("Заметки");
  const health = useStore(s => s.health);
  const online = useStore(s => s.connected);
  const stats = useStore(s => s.stats);
  const tools = useStore(s => s.tools);
  const requests = useStore(s => s.confirmQueue);
  const hasConversation = useStore(s => s.chat.some(entry =>
    entry.role === "user" || entry.role === "error" || entry.streaming ||
    (entry.role === "assistant" && !entry.text.includes("NIGHT CITY на связи. Чем займёмся?"))
  ));
  useEffect(() => {
    if (tab !== "Агенты") return;
    const controller = new AbortController();
    setFailure(false);
    fetch("/api/agents", { signal: controller.signal }).then(r => {
      if (!r.ok) throw Error();
      return r.json();
    }).then(data => setAgents(data.agents)).catch(() => {
      if (!controller.signal.aborted) setFailure(true);
    });
    return () => controller.abort();
  }, [tab, online]);
  const agent = agents.find(a => a.name === name) ?? agents[0];
  function send(message: string) {
    const store = useStore.getState();
    if (!store.connected) return;
    store.pushChat({ id: nextId(), role: "user", text: message, ts: Date.now() });
    wsClient.send({ type: "chat", text: message });
    setTab("Чат");
  }
  return <div className="nc-shell">
    <nav><strong>NIGHT <em>CITY</em></strong>
      {tabs.map(t => <button key={t} aria-pressed={t === tab} onClick={() => setTab(t)}>{t}</button>)}
      <button className="nc-classic" onClick={onClassic}>Панели HUD ↗</button>
      <small>{online ? "● Подключено" : "○ Нет связи"}<br/>{health?.routing ? health.routing.active ?? "Model Router" : health?.model.model}</small>
    </nav>
    <main>
      <section hidden={tab !== "Чат" && tab !== "Разработка"} className="nc-dialog">
        {!hasConversation && tab === "Чат" ? <div className="nc-welcome"><h1>Чем займёмся?</h1></div> :
          <div className="nc-messages"><ChatPanel /></div>}
        <div className="nc-input"><CommandBar /></div>
      </section>
      {tab === "Разработка" && <section className="nc-dev">
        <header><h2>{filename}</h2><label className="nc-action">Открыть код<input hidden type="file"
          accept=".py,.ts,.tsx,.js,.json,.md,.css,.txt" onChange={async e => {
            const f = e.target.files?.[0];
            if (f) { setCode(await f.text()); setFilename(f.name); }
          }}/></label></header>
        <textarea aria-label="Редактор кода" spellCheck={false} value={code} onChange={e => setCode(e.target.value)} />
        <button disabled={!code.trim() || !online} onClick={() => send("Проведи ревью кода без выполнения:\n" + code)}>Проверить в чате</button>
        {stats && <p>CPU {stats.cpu}%　 RAM {stats.ram.used_gb} / {stats.ram.total_gb} ГБ　 {stats.gpu?.name}</p>}
        <div className="nc-feed"><ToolFeed /></div>
      </section>}
      {tab === "Агенты" && <section className="nc-agents">
        <header><h1>Агенты</h1><span>{agents.length} ролей · {health?.tools ?? "—"} инструментов · {requests.length} подтверждений</span></header>
        {failure && <p role="alert">Не удалось загрузить список агентов</p>}
        <div className="nc-columns"><aside>{agents.map(a => <button key={a.name} aria-pressed={agent === a} onClick={() => setName(a.name)}>{a.name.toUpperCase()}</button>)}</aside>
          {agent && <article><h2>{agent.name.toUpperCase()}</h2><p>{agent.description}</p>
            <h2>Доступные инструменты · {agent.available_tools.length}</h2>
            {agent.available_tools.map(tool => <code key={tool}>{tool}</code>)}</article>}
        </div>
        <h2>Последние вызовы в сеансе</h2>
        {tools.slice(-5).reverse().map(t => <p key={t.id}>{t.tool} · {t.status}</p>)}
      </section>}
      <div hidden={tab !== "Video Studio"} className="nc-video"><Studio send={send} active={tab === "Video Studio"} /></div>
    </main>
  </div>;
}
