import { create } from "zustand";

export type ToastKind = "info" | "warn" | "error";
interface Toast { id: number; text: string; kind: ToastKind }
const useToasts = create<{ items: Toast[] }>(() => ({ items: [] }));
let n = 0;

export function toast(text: string, kind: ToastKind = "info") {
  const id = ++n;
  useToasts.setState((s) => ({ items: [...s.items, { id, text, kind }] }));
  setTimeout(() => useToasts.setState((s) => ({ items: s.items.filter((t) => t.id !== id) })), 5000);
}

export function Toasts() {
  const items = useToasts((s) => s.items);
  return (
    <div className="toasts" role="status" aria-live="polite">
      {items.map((t) => (
        <div key={t.id} className={`toast panel raised ${t.kind}`}>{t.text}</div>
      ))}
    </div>
  );
}
