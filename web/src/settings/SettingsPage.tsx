import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { api, type Schemas } from "../api/client";
import { modelLabel, useModel } from "../api/model";
import { keys } from "../api/queries";
import { toast } from "../components/toasts";
import { Evaluation } from "./Evaluation";
import { diffPatch, EFFORTS, fieldError, generalGroups, getPath, RETRIEVAL, setPath, WEB, type Field, type Group } from "./fields";
import { Prompts } from "./Prompts";
import "./settings.css";

type Obj = Record<string, unknown>;

export const settingsKey = ["settings"] as const;

const TABS = [
  ["general", "General"],
  ["retrieval", "Retrieval and tools"],
  ["web", "Web search"],
  ["prompts", "Prompts"],
  ["evaluation", "Evaluation"],
] as const;

export function SettingsPage() {
  const [params, setParams] = useSearchParams();
  const tab = params.get("tab") ?? "general";
  const model = useModel();
  const general = useMemo(() => generalGroups(model), [model]);
  return (
    <section className="page wide settings-page">
      <div className="page-head"><h1>Settings</h1></div>
      <div className="tabs" role="tablist">
        {TABS.map(([k, label]) => (
          <button key={k} role="tab" aria-selected={tab === k} className={`tab${tab === k ? " active" : ""}`} onClick={() => setParams({ tab: k }, { replace: true })}>
            {label}
          </button>
        ))}
      </div>
      {tab === "general" ? (
        <>
          {model ? <p className="muted small">Sampling, output length, context mode, KV precision, reasoning effort and images are <strong>{modelLabel(model, model.id)}</strong>'s; the other model keeps its own.</p> : null}
          <SettingsForm groups={general} />
        </>
      ) : null}
      {tab === "retrieval" ? <SettingsForm groups={RETRIEVAL} /> : null}
      {tab === "web" ? <><WebKey /><SettingsForm groups={WEB} /></> : null}
      {tab === "prompts" ? <Prompts /> : null}
      {tab === "evaluation" ? <Evaluation /> : null}
    </section>
  );
}

function useSettings() {
  return useQuery({ queryKey: settingsKey, queryFn: ({ signal }) => api("get", "/api/settings", { signal }) });
}

function describeApplied(applied: unknown[]): string[] {
  return applied.map((a) =>
    a === "live_fps" ? "the live frame rate changed at once"
      : typeof a === "object" && a && "set_mode_job" in a ? `a mode switch is queued (job ${String((a as Obj).set_mode_job)})`
        : typeof a === "object" && a && "restart_job" in a ? `an engine restart is queued (job ${String((a as Obj).restart_job)})`
          : JSON.stringify(a));
}

function SettingsForm({ groups }: { groups: Group[] }) {
  const qc = useQueryClient();
  const settings = useSettings();
  const [draft, setDraft] = useState<Obj | null>(null);
  useEffect(() => { if (settings.data && !draft) setDraft(settings.data as unknown as Obj); }, [settings.data, draft]);
  const orig = settings.data as unknown as Obj | undefined;
  const fields = useMemo(() => groups.flatMap((g) => g.fields), [groups]);
  const patch = orig && draft ? diffPatch(orig, draft, fields.map((f) => f.path)) : {};
  const changed = fields.filter((f) => getPath(patch, f.path) !== undefined);
  const errors = draft ? fields.map((f) => [f, fieldError(f, getPath(draft, f.path))] as const).filter(([, e]) => e) : [];
  const effects = [...new Set(changed.map((f) => f.effect).filter(Boolean))];
  const save = useMutation({
    mutationFn: () => api("put", "/api/settings", { body: patch as Schemas["SettingsPatch"] }),
    onSuccess: (res) => {
      const { applied, ...rest } = res;
      qc.setQueryData(settingsKey, rest);
      setDraft(rest as unknown as Obj);
      const what = describeApplied(applied);
      toast(what.length ? `Saved; ${what.join(", ")}` : "Saved");
      void qc.invalidateQueries({ queryKey: keys.system });
    },
    onError: (e) => toast(e.message, "error"),
  });
  if (settings.isError) return <p className="danger">{settings.error.message}</p>;
  if (!draft || !orig) return <div className="skeleton" style={{ height: 200 }} />;
  return (
    <form className="settings-groups" onSubmit={(e) => { e.preventDefault(); if (changed.length && !errors.length) save.mutate(); }}>
      {groups.map((g) => (
        <fieldset key={g.title} className="card settings-group">
          <legend>{g.title}</legend>
          {g.note ? <p className="muted small">{g.note}</p> : null}
          <div className="fields">
            {g.fields.map((f) => (
              <FieldInput key={f.path} f={f} value={getPath(draft, f.path)} orig={getPath(orig, f.path)}
                error={errors.find(([x]) => x === f)?.[1] ?? null} onChange={(v) => setDraft(setPath(draft, f.path, v))} />
            ))}
          </div>
        </fieldset>
      ))}
      <div className={`save-bar${changed.length ? " dirty" : ""}`}>
        <span className="small">
          {changed.length ? `${changed.length} unsaved change${changed.length > 1 ? "s" : ""}` : <span className="muted">No changes</span>}
          {effects.includes("mode switch") ? <span className="warn"> · saving switches the context mode (the engine reloads)</span> : null}
          {effects.includes("engine restart") ? <span className="warn"> · saving restarts the LLM engine</span> : null}
          {effects.includes("reindex") ? <span className="muted"> · applies to documents indexed from now on</span> : null}
        </span>
        <span className="spacer" />
        <button type="button" className="btn" disabled={!changed.length || save.isPending} onClick={() => setDraft(orig)}>Discard</button>
        <button type="submit" className="btn primary" disabled={!changed.length || !!errors.length || save.isPending}>{save.isPending ? "Saving…" : "Save"}</button>
      </div>
    </form>
  );
}

function FieldInput({ f, value, orig, error, onChange }: { f: Field; value: unknown; orig: unknown; error: string | null; onChange: (v: unknown) => void }) {
  const id = `f-${f.path}`;
  const dirty = value !== orig;
  let input: React.ReactNode;
  if (f.kind === "number" || f.kind === "int") {
    input = (
      <input id={id} className="input mono" type="number" min={f.min} max={f.max} step={f.kind === "int" ? 1 : f.step ?? "any"}
        value={typeof value === "number" && Number.isFinite(value) ? value : ""}
        onChange={(e) => onChange(e.target.value === "" ? Number.NaN : Number(e.target.value))} />
    );
  } else if (f.kind === "select") {
    input = (
      <select id={id} className="input" value={String(value)} onChange={(e) => onChange(e.target.value)}>
        {(f.options.includes(String(value)) ? f.options : [...f.options, String(value)]).map((o) => <option key={o}>{o}</option>)}
      </select>
    );
  } else if (f.kind === "effort") {
    const names = f.options ?? EFFORTS;
    const opts = names.includes(String(value)) ? names : [...names, String(value)];
    input = (
      <select id={id} className="input" value={String(value)} onChange={(e) => onChange(names.includes(e.target.value) || Number.isNaN(Number(e.target.value)) ? e.target.value : Number(e.target.value))}>
        {opts.map((o) => <option key={o}>{o}</option>)}
      </select>
    );
  } else if (f.kind === "drafter") {
    input = (
      <select id={id} className="input" value={value === null ? "default" : value ? "on" : "off"} onChange={(e) => onChange(e.target.value === "default" ? null : e.target.value === "on")}>
        <option value="default">mode default</option><option value="on">on</option><option value="off">off</option>
      </select>
    );
  } else if (f.kind === "bool") {
    input = <input id={id} type="checkbox" checked={!!value} onChange={(e) => onChange(e.target.checked)} />;
  } else if (f.kind === "text") {
    input = <textarea id={id} className="input" rows={2} value={String(value ?? "")} onChange={(e) => onChange(e.target.value)} />;
  } else {
    input = <input id={id} className="input mono" value={String(value ?? "")} onChange={(e) => onChange(e.target.value)} />;
  }
  return (
    <div className={`field${f.kind === "text" ? " wide" : ""}${dirty ? " dirty" : ""}${f.kind === "bool" ? " check" : ""}`}>
      <label htmlFor={id}>{f.label}{f.help ? <span className="muted small"> · {f.help}</span> : null}</label>
      {input}
      {error ? <span className="danger small">{error}</span> : dirty ? <span className="muted small mono">was {orig === null ? "default" : String(orig)}</span> : null}
    </div>
  );
}

function WebKey() {
  const qc = useQueryClient();
  const settings = useSettings();
  const [key, setKey] = useState("");
  const set = useMutation({
    mutationFn: (k: string) => api("put", "/api/settings", { body: { web_search: { api_key: k } } }),
    onSuccess: (res, k) => {
      const { applied: _a, ...rest } = res;
      qc.setQueryData(settingsKey, rest);
      setKey("");
      toast(k ? "Web search key saved" : "Web search key removed");
    },
    onError: (e) => toast(e.message, "error"),
  });
  const isSet = settings.data?.web_search.api_key_set;
  return (
    <section className="card settings-group web-key" aria-label="Web search key">
      <h2 className="section-title">API key</h2>
      <p className="small">
        {isSet === undefined ? "…" : isSet ? <span className="ok">A key is set.</span> : <span className="muted">No key is set, so web search is off for every chat.</span>}{" "}
        <span className="muted">The server never sends the key back; you can replace or remove it.</span>
      </p>
      <form className="row" onSubmit={(e) => { e.preventDefault(); if (key.trim()) set.mutate(key.trim()); }}>
        <input className="input mono" type="password" autoComplete="off" aria-label="Web search API key" placeholder={isSet ? "new key" : "key"} value={key} onChange={(e) => setKey(e.target.value)} />
        <button className="btn primary" disabled={!key.trim() || set.isPending}>{isSet ? "Replace key" : "Save key"}</button>
        {isSet ? <button type="button" className="btn danger" disabled={set.isPending} onClick={() => window.confirm("Remove the web search key?") && set.mutate("")}>Remove</button> : null}
      </form>
    </section>
  );
}
