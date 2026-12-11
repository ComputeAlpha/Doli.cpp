import { createBrowserRouter, Navigate, RouterProvider } from "react-router-dom";
import { Shell } from "./components/Shell";
import { lazy } from "react";

// One chunk per screen, loaded on first visit.
const ChatPage = lazy(() => import("./chat/ChatPage").then((m) => ({ default: m.ChatPage })));
const DesignPage = lazy(() => import("./pages/DesignPage").then((m) => ({ default: m.DesignPage })));
const LibraryPage = lazy(() => import("./library/LibraryPage").then((m) => ({ default: m.LibraryPage })));
const ProjectPage = lazy(() => import("./projects/ProjectPage").then((m) => ({ default: m.ProjectPage })));
const ProjectsPage = lazy(() => import("./projects/ProjectsPage").then((m) => ({ default: m.ProjectsPage })));
import {
  DashboardPage, NotFoundPage, RunsPage, SettingsPage, SystemPage,
} from "./pages/screens";

export const routes = [
  {
    path: "/",
    element: <Shell />,
    children: [
      { index: true, element: <Navigate to="/chat" replace /> },
      { path: "chat/:chatId?", element: <ChatPage /> },
      { path: "projects", element: <ProjectsPage /> },
      { path: "projects/:projectId", element: <ProjectPage /> },
      { path: "library/:documentId?", element: <LibraryPage /> },
      { path: "dashboard", element: <DashboardPage /> },
      { path: "runs/:runId?", element: <RunsPage /> },
      { path: "system", element: <SystemPage /> },
      { path: "settings", element: <SettingsPage /> },
      { path: "design", element: <DesignPage /> },
      { path: "*", element: <NotFoundPage /> },
    ],
  },
];

const router = createBrowserRouter(routes);

export function App() {
  return <RouterProvider router={router} />;
}
