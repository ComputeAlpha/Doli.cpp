import { fireEvent, render, screen } from "@testing-library/react";
import { readFileSync } from "node:fs";
import path from "node:path";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import type { Schemas } from "../api/client";
import { Citations } from "./Markdown";
import { TurnBlock } from "./TurnBlock";
import { fromMessages } from "./turn";

const fx = path.resolve(import.meta.dirname, "../../../docs/contracts/fixtures/rest");
const msgs = (JSON.parse(readFileSync(path.join(fx, "messages-project.json"), "utf8")) as { messages: Schemas["Message"][] }).messages;

describe("TurnBlock", () => {
  it("shows tool cards, the answer and citation chips that open their source", () => {
    const first = fromMessages(msgs)[0]!;
    if (first.kind !== "turn") throw new Error("expected a turn");
    const open = vi.fn();
    render(
      <MemoryRouter>
        <Citations.Provider value={{ passages: first.turn.passages, open }}>
          <TurnBlock turn={first.turn} />
        </Citations.Provider>
      </MemoryRouter>,
    );
    expect(screen.getByText("Automatic retrieval")).toBeInTheDocument();
    expect(screen.getAllByText("Search documents").length).toBeGreaterThan(0);
    const { container } = { container: document.body };
    expect(container.querySelector(".answer")?.textContent).toMatch(/€96\.12/);
    const chips = screen.getAllByRole("button", { name: /service-menu\.md|board-minutes\.md/ });
    expect(chips.length).toBeGreaterThan(0);
    fireEvent.click(chips[0]!);
    expect(open).toHaveBeenCalledWith(expect.objectContaining({ document_id: expect.any(Number) }));
    // A tool card expands to show its arguments and passages.
    fireEvent.click(screen.getByText("Automatic retrieval"));
    expect(screen.getByText("Arguments")).toBeInTheDocument();
    expect(screen.getByText("Passages")).toBeInTheDocument();
  });
});
