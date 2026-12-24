import { useEffect, useRef, useState, type ClipboardEvent, type DragEvent, type KeyboardEvent } from "react";
import { toast } from "../components/toasts";
import type { SendInput } from "./streams";

const IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp", "image/gif"];
export const MAX_CHAT_IMAGES = 8; // openapi: a chat holds at most 8 images

interface Props {
  busy: boolean;
  disabled?: string | undefined;
  imagesInChat: number;
  /** The served model reads images (capabilities.vision). */
  vision?: boolean | undefined;
  /** Most tokens one image takes (settings vision.max_image_tokens). */
  imageTokens?: number | undefined;
  /** The think-harder effort; null: the model has no reasoning control, so no toggle. */
  thinkHarder?: string | null | undefined;
  onSend: (input: SendInput) => void;
  onCancel: () => void;
}

export function Composer({ busy, disabled, imagesInChat, vision = true, imageTokens, thinkHarder: harderEffort = "", onSend, onCancel }: Props) {
  const [text, setText] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [previews, setPreviews] = useState<string[]>([]);
  const [thinkHarder, setThinkHarder] = useState(false);
  const [dragging, setDragging] = useState(false);
  const area = useRef<HTMLTextAreaElement>(null);
  const picker = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const urls = files.map((f) => URL.createObjectURL(f));
    setPreviews(urls);
    return () => urls.forEach((u) => URL.revokeObjectURL(u));
  }, [files]);

  useEffect(() => {
    const el = area.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 280)}px`;
  }, [text]);

  const room = MAX_CHAT_IMAGES - imagesInChat - files.length;

  function addFiles(list: Iterable<File>) {
    if (!vision) return;
    const incoming = [...list].filter((f) => IMAGE_TYPES.includes(f.type));
    if (!incoming.length) return;
    if (incoming.length > room) toast(`A chat holds at most ${MAX_CHAT_IMAGES} images; ${Math.max(room, 0)} more can be added.`, "warn");
    setFiles((f) => [...f, ...incoming.slice(0, Math.max(room, 0))]);
  }

  function send() {
    const content = text.trim();
    if (busy || disabled || (!content && !files.length)) return;
    onSend({ content, files, options: thinkHarder && harderEffort !== null ? { think_harder: true } : {} });
    setText("");
    setFiles([]);
    setThinkHarder(false);
  }

  function onKey(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      send();
    }
  }
  function onPaste(e: ClipboardEvent) {
    if (e.clipboardData.files.length) {
      addFiles(e.clipboardData.files);
    }
  }
  function onDrop(e: DragEvent) {
    e.preventDefault();
    setDragging(false);
    addFiles(e.dataTransfer.files);
  }

  return (
    <div
      className={`composer panel${busy ? " spectrum-border" : ""}${dragging ? " dragging" : ""}`}
      onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
      onDragLeave={() => setDragging(false)}
      onDrop={onDrop}
    >
      {previews.length ? (
        <div className="attachments">
          {previews.map((u, i) => (
            <div key={u} className="attachment">
              <img src={u} alt={files[i]?.name ?? ""} />
              <button type="button" aria-label={`Remove ${files[i]?.name ?? "image"}`} onClick={() => setFiles((f) => f.filter((_, j) => j !== i))}>✕</button>
            </div>
          ))}
        </div>
      ) : null}
      <textarea
        ref={area}
        className="composer-input"
        rows={1}
        placeholder={disabled ?? "Message Doli…  (Enter to send, Shift+Enter for a new line)"}
        value={text}
        disabled={!!disabled}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={onKey}
        onPaste={onPaste}
        aria-label="Message"
      />
      <div className="composer-bar">
        <input ref={picker} type="file" accept={IMAGE_TYPES.join(",")} multiple hidden onChange={(e) => { if (e.target.files) addFiles(e.target.files); e.target.value = ""; }} />
        {vision ? (
          <button type="button" className="btn ghost" onClick={() => picker.current?.click()} disabled={room <= 0 || !!disabled}
            title={room <= 0 ? "This chat has no room for more images" : `Attach images${imageTokens ? ` (each scaled to at most ${imageTokens} tokens)` : ""}`}>
            Attach image
          </button>
        ) : null}
        {harderEffort !== null ? (
          <label className="toggle" title={`Use the think-harder effort${harderEffort ? ` (${harderEffort})` : ""} for this message only`}>
            <input type="checkbox" checked={thinkHarder} onChange={(e) => setThinkHarder(e.target.checked)} />
            Think harder
          </label>
        ) : null}
        <span className="spacer" />
        {busy ? (
          <button type="button" className="btn danger" onClick={onCancel}>Stop</button>
        ) : (
          <button type="button" className="btn primary" onClick={send} disabled={!!disabled || (!text.trim() && !files.length)}>Send</button>
        )}
      </div>
    </div>
  );
}
