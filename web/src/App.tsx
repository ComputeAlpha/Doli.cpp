import { createBrowserRouter, Navigate, RouterProvider } from "react-router-dom";
import { Shell } from "./components/Shell";
import { ChatPage } from "./chat/ChatPage";
import { DesignPage } from "./pages/DesignPage";
import {
  DashboardPage, LibraryPage, NotFoundPage, ProjectsPage, RunsPage, SettingsPage, SystemPage,
} from "./pages/screens";

export const routes = [
  {
    path: "/",
    element: <Shell />,
    children: [
      { index: true, element: <Navigate to="/chat" replace /> },
      { path: "chat/:chatId?", element: <ChatPage /> },
      { path: "projects/:projectId?", element: <ProjectsPage /> },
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
