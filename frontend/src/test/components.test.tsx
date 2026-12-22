import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { FeatureBars } from "../components/FeatureBars";
import { Gauge } from "../components/Gauge";
import { KssDialog } from "../components/Kss";
import { DataTable, Failure } from "../components/ui";
import { ApiError } from "../api/client";
import type { LiveTick } from "../live/protocol";
import { markup } from "../pages/Experiments";
import { useUi } from "../store";
import { catalogue, serve, show } from "./helpers";

// Charts need a real canvas; they are checked in the browser.
vi.mock("echarts-for-react/lib/core", () => ({ default: () => <div data-testid="chart" /> }));

class FakeSocket {
  static OPEN = 1;
  static last: FakeSocket | null = null;
  readyState = 1;
  binaryType = "";
  sent: string[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((e: { data: unknown }) => void) | null = null;
  onclose: (() => void) | null = null;
  constructor() {
    FakeSocket.last = this;
    setTimeout(() => this.onopen?.());
  }
  send(text: string) {
    this.sent.push(text);
  }
  close() {
    /* nothing to close */
  }
}

beforeAll(() => {
  HTMLDialogElement.prototype.showModal = function () {
    this.open = true;
  };
  HTMLDialogElement.prototype.close = function () {
    this.open = false;
  };
});
beforeEach(() => {
  vi.stubGlobal("WebSocket", FakeSocket);
  useUi.setState({ language: "de", theme: "dark" });
});

const recording = {
  id: "seq_A",
  dataset: "baseline",
  subject: "P1",
  scenario: "alert",
  label_kind: "staged",
  duration_s: 125,
  frames: 10,
  has_video: true,
  has_truth: true,
  cached: true,
};
const routes = {
  "/api/fusers": catalogue,
  "/api/recordings": [recording, { ...recording, id: "seq_B", scenario: "yawns" }],
  "/api/datasets": [{ name: "baseline", recordings: 2, cached: 2, label_kind: "staged" }],
  "/api/live/status": { message: null, history: [], fusers: [] },
};

describe("gauge", () => {
  it("names value and level in words", () => {
    show(<Gauge index={64.4} level="red" yellowFrom={31} redFrom={61} />);
    expect(screen.getByRole("img", { name: "Müdigkeitsindex: 64, deutlich müde" })).toBeInTheDocument();
    expect(screen.getByText("deutlich müde")).toBeInTheDocument();
  });
  it("says why there is no value", () => {
    show(<Gauge index={null} level="unknown" yellowFrom={31} redFrom={61} reason="Kalibrierung" />);
    expect(screen.getByText("Kalibrierung")).toBeInTheDocument();
    expect(screen.queryByText("0", { selector: "text[font-size='50']" })).toBeNull();
  });
  it("still shows red when a long closure overrides a missing index", () => {
    show(<Gauge index={null} level="red" yellowFrom={31} redFrom={61} reason="x" />);
    expect(screen.getByText("deutlich müde")).toBeInTheDocument();
  });
});

it("shows an unknown feature as a dash", () => {
  const tick = { values: { perclos: 0.25, yawn: null }, coverage: { perclos: 1, yawn: 0.1 } } as unknown as LiveTick;
  show(<FeatureBars features={catalogue.features} windows={catalogue.windows} tick={tick} />);
  expect(screen.getByText("25,0")).toBeInTheDocument();
  expect(screen.getByText("–")).toBeInTheDocument();
});

it("counts events in their window and shows nothing before the calibration ends", () => {
  const tick = { values: { perclos: 0, yawn: 3 }, coverage: {} } as unknown as LiveTick;
  const windows = [{ name: "yawn_s", default: 300, min: 30, max: 600 }];
  const { unmount } = show(<FeatureBars features={catalogue.features} windows={windows} tick={tick} />);
  expect(screen.getByText("3 in 5 min")).toBeInTheDocument();
  unmount();
  show(<FeatureBars features={catalogue.features} windows={windows} tick={tick} waiting />);
  expect(screen.queryByText("3 in 5 min")).toBeNull();
});

it("renders the emphasis of generated findings", () => {
  show(<p>{markup("**R1** is `minor` *(same)* at 2 * 3")}</p>);
  expect(screen.getByText("R1").tagName).toBe("STRONG");
  expect(screen.getByText("minor").tagName).toBe("CODE");
  expect(screen.getByText("(same)").tagName).toBe("EM");
});

it("explains errors in the reader's language", () => {
  const error = new ApiError(409, { code: "x", message_de: "Deutsch", message_en: "English" });
  show(<Failure error={error} />);
  expect(screen.getByRole("alert")).toHaveTextContent("Deutsch");
  show(<Failure error={new ApiError(0, null)} />);
  expect(screen.getByText(/Server antwortet nicht/)).toBeInTheDocument();
});

it("cuts long tables and says so", () => {
  show(<DataTable table={{ columns: ["a"], rows: Array.from({ length: 5 }, (_, i) => [i + 0.5]) }} limit={3} />);
  expect(screen.getByText("3 von 5 Zeilen")).toBeInTheDocument();
  expect(screen.getByText("0,500")).toBeInTheDocument();
});

describe("sleepiness question", () => {
  it("sends the chosen answer only after it was confirmed", async () => {
    const calls = serve({ "/api/live/kss": { t: 1, value: 7 } });
    const done = vi.fn();
    show(<KssDialog open onDone={done} onLater={vi.fn()} />);
    fireEvent.keyDown(window, { key: "2" });
    fireEvent.keyDown(window, { key: "7" });
    expect(calls).toEqual([]);
    await userEvent.click(screen.getByRole("button", { name: "Bestätigen" }));
    await waitFor(() => expect(done).toHaveBeenCalled());
    expect(calls).toEqual([{ path: "/api/live/kss", body: { value: 7 } }]);
  });
});

describe("application", () => {
  it("switches the language and remembers the page title", async () => {
    serve(routes);
    show(<App />, "/about");
    expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent("Über dieses Werkzeug");
    await userEvent.click(screen.getByRole("button", { name: "English" }));
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("About this tool");
    expect(document.documentElement.lang).toBe("en");
    expect(document.title).toBe("About · DrowsyFusion");
  });

  it("filters recordings", async () => {
    serve(routes);
    show(<App />, "/recordings");
    expect(await screen.findByRole("link", { name: "seq_A" })).toBeInTheDocument();
    await userEvent.selectOptions(screen.getByLabelText("Szenario"), "yawns");
    expect(screen.queryByRole("link", { name: "seq_A" })).toBeNull();
    expect(screen.getByRole("link", { name: "seq_B" })).toHaveAttribute("href", "/recordings/baseline/seq_B");
  });

  it("starts a recording as live source, never a camera by itself", async () => {
    const calls = serve(routes);
    show(<App />, "/");
    await userEvent.click(await screen.findByRole("radio", { name: "Aufnahme" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Messung starten" })).toBeEnabled());
    await userEvent.click(screen.getByRole("button", { name: "Messung starten" }));
    expect(JSON.parse(FakeSocket.last?.sent[0] ?? "{}")).toEqual({
      action: "start",
      dataset: "baseline",
      recording: "seq_A",
    });
    expect(calls.some((c) => c.path.includes("cameras"))).toBe(false);
  });

  it("recomputes in the lab with the changed weight", async () => {
    const series = {
      name: "linear",
      index: [1],
      confidence: [1],
      level: ["green"],
      override: [false],
      contributions: {},
    };
    const summary = { scored_share: 1, median: 1, p90: 1, share_yellow: 0, share_red: 0, mean_abs_difference: 0 };
    const calls = serve({
      ...routes,
      "/api/fuse": {
        recording: "seq_A",
        t: [0],
        result: series,
        baseline: series,
        summary,
        baseline_summary: summary,
        monotone: true,
        fitted_on: 0,
        elapsed_ms: 5,
      },
    });
    show(<App />, "/lab?recording=seq_A");
    fireEvent.change(await screen.findByLabelText("PERCLOS", { selector: "input[max='60']" }), {
      target: { value: "0" },
    });
    await waitFor(() => {
      const last = calls.filter((c) => c.path === "/api/fuse").pop()?.body as
        { fuser: { weights: Record<string, number> } } | undefined;
      expect(last?.fuser.weights).toEqual({ perclos: 0, yawn: 15 });
    });
  });

  it("has a page for unknown addresses", async () => {
    serve(routes);
    show(<App />, "/nowhere");
    expect(await screen.findByText("Diese Seite gibt es nicht.")).toBeInTheDocument();
  });
});
