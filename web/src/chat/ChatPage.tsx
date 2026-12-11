import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect } from "react";
import { useNavigate, useParams, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import { keys } from "../api/queries";
import { toast } from "../components/toasts";
import { ChatList } from "./ChatList";
import { Conversation } from "./Conversation";
import { chatKeys } from "./streams";
import "./chat.css";

export function ChatPage() {
  const { chatId } = useParams();
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const projects = useQuery({ queryKey: keys.projects, queryFn: ({ signal }) => api("get", "/api/projects", { signal }) });
  const list = projects.data?.projects ?? [];

  const create = useMutation({
    mutationFn: (projectId: number | null) => api("post", "/api/chats", { body: projectId !== null ? { project_id: projectId } : {} }),
    onSuccess: (c) => {
      qc.setQueryData(chatKeys.chat(c.id), c);
      void qc.invalidateQueries({ queryKey: ["chats"] });
      navigate(`/chat/${c.id}`);
    },
    onError: (e) => toast(e.message, "error"),
  });

  // /chat?new=1[&project=<id>] creates a chat (used by "start a new chat" links).
  useEffect(() => {
    if (params.get("new") && !create.isPending) {
      const p = params.get("project");
      setParams({}, { replace: true });
      create.mutate(p && /^\d+$/.test(p) ? Number(p) : null);
    }
  }, [params, setParams, create]);

  const id = chatId && /^\d+$/.test(chatId) ? Number(chatId) : null;

  return (
    <div className="chat-page">
      <ChatList projects={list} onNew={(p) => create.mutate(p)} />
      {id !== null ? (
        <Conversation key={id} chatId={id} projects={list} />
      ) : (
        <div className="conversation empty-state">
          <h1>Chat</h1>
          <p className="muted">Pick a chat, or start one.</p>
          <div className="row" style={{ justifyContent: "center" }}>
            <button className="btn primary" onClick={() => create.mutate(null)}>New ad hoc chat</button>
            {list.map((p) => (
              <button key={p.id} className="btn" onClick={() => create.mutate(p.id)}>New chat in {p.name}</button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
