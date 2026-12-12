import { lazy } from "react";
import { createBrowserRouter, Navigate, RouterProvider } from "react-router-dom";
import { RouteError } from "./components/RouteError";
import { Shell } from "./components/Shell";
import { NotFoundPage } from "./pages/screens";

// One chunk per screen, loaded on first visit.
const ChatPage = lazy(() => import("./chat/ChatPage").then((m) => ({ default: m.ChatPage })));
const DashboardPage = lazy(() => import("./dashboard/DashboardPage").then((m) => ({ default: m.DashboardPage })));
const DesignPage = lazy(() => import("./pages/DesignPage").then((m) => ({ default: m.DesignPage })));
const LibraryPage = lazy(() => import("./library/LibraryPage").then((m) => ({ default: m.LibraryPage })));
const ProjectPage = lazy(() => import("./projects/ProjectPage").then((m) => ({ default: m.ProjectPage })));
const ProjectsPage = lazy(() => import("./projects/ProjectsPage").then((m) => ({ default: m.ProjectsPage })));
const RunsPage = lazy(() => import("./runs/RunsPage").then((m) => ({ default: m.RunsPage })));
const SettingsPage = lazy(() => import("./settings/SettingsPage").then((m) => ({ default: m.SettingsPage })));
const SystemPage = lazy(() => import("./system/SystemPage").then((m) => ({ default: m.SystemPage })));

export const routes = [
  {
    path: "/",
    element: <Shell />,
    errorElement: <RouteError />,
    children: [
      {
        // A screen that fails shows its error inside the shell.
        errorElement: <RouteError />,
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
    ],
  },
];

const router = createBrowserRouter(routes);

export function App() {
  return <RouterProvider router={router} />;
}
