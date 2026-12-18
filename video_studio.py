"""Local sequential timeline editor for NIGHT CITY."""
import json
import math
import os
import queue
import subprocess
import tempfile
import threading
from pathlib import Path


def run(*args, cwd=None):
    result = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, cwd=cwd,
                            encoding="utf-8", errors="replace", timeout=3600)
    if result.returncode:
        raise ValueError(result.stderr.strip()[-1800:] or f"{args[0]} failed")
    return result.stdout


def probe(path, input_options=()):
    path = Path(path).resolve(strict=True)
    data = json.loads(run("ffprobe", "-v", "error", "-show_format", "-show_streams",
                          "-of", "json", *input_options, str(path)))
    duration = float(data["format"]["duration"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Не удалось определить длительность")
    return duration, {stream["codec_type"] for stream in data["streams"]}


def validate(clip, input_options=()):
    duration, streams = probe(clip["file"], input_options)
    start, end = float(clip["start"]), float(clip["end"])
    if not (0 <= start < end <= duration + 0.001 and streams & {"video", "audio"}):
        raise ValueError(f"Проверьте границы клипа: {clip['file']}")
    return start, end, streams


def render(clips, target, progress, *, input_options=()):
    if not clips or target.exists():
        raise ValueError("Добавьте клипы и выберите новое имя для MP4")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp)
        segments = []
        expected = 0
        for index, clip in enumerate(clips):
            progress(f"Клип {index + 1} из {len(clips)}")
            start, end, streams = validate(clip, input_options)
            source = ["-ss", str(start), "-threads", "2", *input_options, "-i", str(Path(clip["file"]).resolve())]
            video, audio = "0:v:0", "0:a:0"
            if "video" not in streams:
                source += ["-f", "lavfi", "-i", "color=black:s=1280x720:r=25"]
                video = "1:v:0"
            if "audio" not in streams:
                source += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
                audio = "1:a:0"
            segment = folder / f"clip{index}.mp4"
            filters = ["scale=1280:720:force_original_aspect_ratio=decrease",
                       "pad=1280:720:(ow-iw)/2:(oh-ih)/2", "setsar=1", "fps=25"]
            effect = clip.get("effect", "none")
            if effect == "mono":
                filters.append("hue=s=0")
            elif effect == "fade":
                fade = min(0.35, (end - start) / 2)
                filters.extend([f"fade=t=in:d={fade}", f"fade=t=out:st={end-start-fade}:d={fade}"])
            elif effect != "none":
                raise ValueError("Неизвестный эффект")
            title = clip.get("title", "")
            if title:
                # A fixed relative filename keeps paths and user text out of the filter grammar.
                (folder / "title.txt").write_text(title, encoding="utf-8")
                filters.append("drawtext=textfile=title.txt:expansion=none:fontsize=44:"
                               "fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=10:"
                               "x=(w-text_w)/2:y=h-text_h-55")
            run("ffmpeg", "-nostdin", "-v", "error", *source, "-map", video, "-map", audio,
                "-t", str(end-start), "-vf", ",".join(filters),
                "-filter_threads", "1", "-threads", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "48000", "-ac", "2", str(segment.resolve()), cwd=folder)
            segments.append(f"file '{segment.name}'")
            expected += end-start
        listing = folder / "segments.txt"
        listing.write_text("\n".join(segments)+"\n", encoding="ascii")
        result = folder / "result.mp4"
        # The concat demuxer resolves segment names relative to the list URL.
        # Keep parent directory characters such as '#' out of that URL.
        run("ffmpeg", "-nostdin", "-v", "error", "-f", "concat", "-safe", "1", "-i",
            listing.name, "-c", "copy", "-movflags", "+faststart", result.name, cwd=folder)
        duration, streams = probe(result)
        if not {"audio", "video"} <= streams or abs(duration-expected) > 0.15+0.06*len(clips):
            raise ValueError("Проверка дорожек или длительности не прошла")
        run("ffmpeg", "-nostdin", "-xerror", "-v", "error", "-threads", "2", "-i",
            str(result), "-map", "0:v", "-map", "0:a", "-f", "null", "-")
        progress("Проверка MP4 завершена")
        if os.name == "nt":
            os.rename(result, target)  # Windows refuses to overwrite an existing destination.
        else:
            os.link(result, target)
        return duration


def main(project_path=None):
    import tkinter as tk
    from tkinter import filedialog as fd, messagebox, simpledialog
    root = tk.Tk()
    root.title("NIGHT CITY · Video Studio")
    root.geometry("900x450")
    clips = []
    events = queue.Queue()
    status = tk.StringVar(value="Добавьте видео или аудио в монтажную последовательность")
    listing = tk.Listbox(root, font=("Segoe UI", 13), bg="#112830", fg="#bafcff")
    listing.pack(fill="both", expand=True, padx=14, pady=14)
    bar = tk.Frame(root)
    bar.pack(fill="x")
    tk.Label(root, textvariable=status, anchor="w", wraplength=800).pack(fill="x")

    def draw(index=0):
        listing.delete(0, "end")
        for c in clips:
            listing.insert("end", f"{Path(c['file']).name}    {c['start']:.2f} – {c['end']:.2f} сек    {c.get('effect', 'none')}    {c.get('title', '')}")
        if clips:
            listing.selection_set(min(index, len(clips)-1))

    def selected():
        if not listing.curselection():
            raise ValueError("Выберите клип")
        return listing.curselection()[0]

    def add():
        for path in fd.askopenfilenames():
            duration, _ = probe(path)
            clips.append(dict(file=path, start=0, end=duration))
            draw(len(clips)-1)

    def trim():
        i = selected()
        clip = dict(clips[i])
        for key, label in [("start","Начало"), ("end","Конец")]:
            value = simpledialog.askfloat("Границы", label+" в секундах", initialvalue=clip[key])
            if value is None:
                return
            clip[key] = value
        validate(clip)
        clips[i] = clip
        draw(i)

    def split():
        i = selected()
        clip = clips[i]
        point = simpledialog.askfloat("Разрез", "Время в исходном клипе, сек",
                                      initialvalue=(clip["start"] + clip["end"]) / 2)
        if point is None:
            return
        if not clip["start"] < point < clip["end"]:
            raise ValueError("Точка разреза должна быть внутри клипа")
        clips[i:i+1] = [dict(clip, end=point), dict(clip, start=point)]
        draw(i+1)

    def set_title():
        i = selected()
        value = simpledialog.askstring("Титр", "Текст на экране в течение клипа",
                                       initialvalue=clips[i].get("title", ""))
        if value is not None:
            clips[i]["title"] = value
            draw(i)

    def set_effect(value):
        i = selected()
        clips[i]["effect"] = value
        draw(i)

    def move():
        i = selected()
        if i:
            clips[i-1], clips[i] = clips[i], clips[i-1]
            draw(i-1)

    def remove():
        clips.pop(selected())
        draw()

    def save():
        path = fd.asksaveasfilename(defaultextension=".json", filetypes=[("Проект","*.json")])
        if path:
            target = Path(path)
            if target in [Path(c["file"]) for c in clips]:
                raise ValueError("Выберите отдельный файл проекта")
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as out:
                json.dump({"version":1,"clips":clips}, out, ensure_ascii=False, indent=2)
            Path(out.name).replace(target)
            status.set("Проект сохранён")

    def load(path=None):
        if path is None:
            path = fd.askopenfilename(filetypes=[("Проект", "*.json")])
        if path:
            obj=json.loads(Path(path).read_text(encoding="utf-8"))
            if obj.get("version")!=1 or not isinstance(obj.get("clips"), list):
                raise ValueError("Неизвестный формат проекта")
            for c in obj["clips"]:
                c["start"], c["end"], _ = validate(c)
            clips[:]=obj["clips"]
            draw()

    def guarded(fn):
        try:
            fn()
        except Exception as exc:
            messagebox.showerror("Video Studio", str(exc))

    def export():
        if not clips:
            raise ValueError("Добавьте клипы")
        path = fd.asksaveasfilename(defaultextension=".mp4", filetypes=[("MP4","*.mp4")])
        if not path:
            return
        menu.entryconfigure("Эффект клипа", state="disabled")
        for button in bar.winfo_children():
            button.configure(state="disabled")

        def job():
            try:
                duration=render(clips,Path(path),lambda text:events.put((False,text)))
                events.put((True,f"Проверен MP4 · {duration:.2f} сек · {path}"))
            except Exception as exc:
                events.put((True,str(exc)))

        threading.Thread(target=job,daemon=False).start()
        poll()

    def poll():
        while not events.empty():
            done,text=events.get()
            status.set(text)
            if done:
                menu.entryconfigure("Эффект клипа", state="normal")
                for button in bar.winfo_children():
                    button.configure(state="normal")
                return
        root.after(100,poll)

    menu = tk.Menu(root)
    effects = tk.Menu(menu, tearoff=False)
    for title, effect in [("Исходный цвет", "none"), ("Чёрно-белый", "mono"), ("Из чёрного и в чёрный", "fade")]:
        effects.add_command(label=title, command=lambda e=effect: guarded(lambda: set_effect(e)))
    menu.add_cascade(label="Эффект клипа", menu=effects)
    root.configure(menu=menu)
    for label, fn in [("Добавить",add),("Границы",trim),("Разрез",split),("Титр",set_title),("Выше",move),("Убрать",remove),
                      ("Открыть",load),("Сохранить",save),("Экспорт MP4",export)]:
        tk.Button(bar,text=label,command=lambda f=fn:guarded(f)).pack(side="left",padx=2)
    if project_path is not None:
        load(project_path)
    root.mainloop()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="NIGHT CITY Video Studio")
    parser.add_argument("project", nargs="?", help="Open a Video Studio project")
    main(parser.parse_args().project)
