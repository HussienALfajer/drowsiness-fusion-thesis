import { type RefObject, useCallback, useEffect, useRef, useState } from "react";
import { api, type Schemas } from "../api/client";
import { decode, type LiveCommand, type LiveMessage, type LiveReply, type LiveTick } from "./protocol";

const HISTORY_S = 300;
/** The image is drawn at full rate, numbers change at most this often. */
const TEXT_EVERY_MS = 120;

export type Connection = "connecting" | "open" | "lost";

export interface Live {
  connection: Connection;
  message: LiveMessage | null;
  history: LiveTick[];
  error: Schemas["ErrorDetail"] | null;
  busy: boolean;
  send: (command: LiveCommand) => void;
  dismiss: () => void;
  canvas: RefObject<HTMLCanvasElement>;
}

/** Appends a tick; a lower number means that a new measurement began. */
export function extend(history: LiveTick[], tick: LiveTick): LiveTick[] {
  const last = history[history.length - 1];
  if (last && tick.number === last.number) return history;
  const kept = last && tick.number > last.number ? history.filter((h) => tick.t - h.t <= HISTORY_S) : [];
  return [...kept, tick];
}

export function useLive(): Live {
  const [connection, setConnection] = useState<Connection>("connecting");
  const [message, setMessage] = useState<LiveMessage | null>(null);
  const [history, setHistory] = useState<LiveTick[]>([]);
  const [error, setError] = useState<Schemas["ErrorDetail"] | null>(null);
  const [busy, setBusy] = useState(false);
  const canvas = useRef<HTMLCanvasElement>(null);
  const socket = useRef<WebSocket | null>(null);

  useEffect(() => {
    let closed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let attempt = 0;
    let shown = { at: 0, state: "", tick: -1, recording: "" };

    const draw = async (jpeg: Blob) => {
      const bitmap = await createImageBitmap(jpeg).catch(() => null);
      const target = canvas.current;
      if (bitmap && target) {
        if (target.width !== bitmap.width || target.height !== bitmap.height) {
          target.width = bitmap.width;
          target.height = bitmap.height;
        }
        target.getContext("2d")?.drawImage(bitmap, 0, 0);
      }
      bitmap?.close();
    };

    const connect = () => {
      const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/live`);
      ws.binaryType = "arraybuffer";
      socket.current = ws;
      ws.onopen = () => {
        attempt = 0;
        setConnection("open");
        api<Schemas["LiveStatus"]>("/api/live/status")
          .then((s) => {
            if (closed) return;
            // Frames may arrive before this answer: put what is missing in front of them.
            setHistory((h) => {
              const first = h[0]?.number ?? Infinity;
              return [...s.history.slice(-2 * HISTORY_S).filter((x) => x.number < first), ...h];
            });
          })
          .catch(() => undefined);
      };
      ws.onmessage = (event: MessageEvent<ArrayBuffer | string>) => {
        if (typeof event.data === "string") {
          const reply = JSON.parse(event.data) as LiveReply;
          setBusy(false);
          setError(reply.type === "error" ? (reply.error ?? null) : null);
          return;
        }
        const { message: m, jpeg } = decode(event.data);
        if (jpeg) void draw(jpeg);
        const tick = m.tick?.number ?? -1;
        const now = performance.now();
        const recording = m.recording?.id ?? "";
        const same = m.state === shown.state && tick === shown.tick && recording === shown.recording;
        if (same && now - shown.at < TEXT_EVERY_MS) return;
        shown = { at: now, state: m.state, tick, recording };
        setMessage(m);
        const latest = m.tick;
        if (latest) setHistory((h) => extend(h, latest));
        else if (m.state === "starting") setHistory([]);
      };
      ws.onclose = () => {
        if (closed) return;
        setConnection("lost");
        setBusy(false);
        attempt += 1;
        timer = setTimeout(connect, Math.min(8000, 500 * 2 ** attempt));
      };
    };
    connect();
    return () => {
      closed = true;
      clearTimeout(timer);
      socket.current?.close();
    };
  }, []);

  const send = useCallback((command: LiveCommand) => {
    if (socket.current?.readyState !== WebSocket.OPEN) return;
    setBusy(true);
    setError(null);
    socket.current.send(JSON.stringify(command));
  }, []);

  return { connection, message, history, error, busy, send, dismiss: () => setError(null), canvas };
}
