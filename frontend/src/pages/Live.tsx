import { useMutation, useQuery } from "@tanstack/react-query";
import { CircleDot, Play, RefreshCw, Square } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { api, post, type Schemas } from "../api/client";
import { FUSERS, type Tokens } from "../colors";
import { axis, base, limits, type Option, Plot } from "../components/Chart";
import { FeatureBars } from "../components/FeatureBars";
import { Gauge } from "../components/Gauge";
import { KssDialog } from "../components/Kss";
import {
  Button,
  Card,
  Dialog,
  Failure,
  LevelChip,
  Notice,
  PageTitle,
  Segmented,
  Select,
  Slider,
} from "../components/ui";
import { useFormat, useLocal, useT } from "../i18n";
import type { LiveCommand, LiveTick } from "../live/protocol";
import { type Live as LiveState, useLive } from "../live/useLive";

type Kind = "camera" | "recording";

function SourcePicker({ live }: { live: LiveState }) {
  const t = useT();
  const [kind, setKind] = useState<Kind>("camera");
  const [camera, setCamera] = useState("");
  const [recording, setRecording] = useState("");
  const cameras = useMutation({
    mutationFn: () => post<Schemas["CameraModel"][]>("/api/live/cameras"),
    onSuccess: (found) => setCamera(found[0] ? String(found[0].index) : ""),
  });
  const recordings = useQuery({
    queryKey: ["recordings", "baseline"],
    queryFn: () => api<Schemas["RecordingInfo"][]>("/api/recordings?dataset=baseline"),
  });
  const playable = recordings.data?.filter((r) => r.has_video) ?? [];
  const chosen = recording || playable[0]?.id || "";
  const ready = kind === "camera" ? camera !== "" : chosen !== "";
  return (
    <div className="flex flex-wrap items-end gap-3">
      <Segmented
        label={t.live.source}
        value={kind}
        onChange={setKind}
        options={[
          { value: "camera", label: t.live.camera },
          { value: "recording", label: t.live.recording },
        ]}
      />
      {kind === "camera" ? (
        <>
          {cameras.data && cameras.data.length > 0 && (
            <Select
              label={t.live.camera}
              value={camera}
              onChange={setCamera}
              options={cameras.data.map((c) => ({
                value: String(c.index),
                label: t.live.cameraOption(c.index, c.width, c.height),
              }))}
            />
          )}
          <Button onClick={() => cameras.mutate()} disabled={cameras.isPending}>
            <RefreshCw aria-hidden className="size-4" />
            {cameras.isPending ? t.live.findingCameras : t.live.findCameras}
          </Button>
        </>
      ) : (
        <Select
          label={t.live.recording}
          value={chosen}
          onChange={setRecording}
          options={playable.map((r) => ({ value: r.id, label: r.id }))}
          className="w-56"
        />
      )}
      <Button
        look="primary"
        disabled={!ready || live.busy || live.connection !== "open"}
        onClick={() =>
          live.send(
            kind === "camera"
              ? { action: "start", camera: Number(camera) }
              : { action: "start", dataset: "baseline", recording: chosen },
          )
        }
      >
        <Play aria-hidden className="size-4" />
        {t.live.start}
      </Button>
      <div className="w-full empty:hidden">
        {kind === "camera" && cameras.error && <Failure error={cameras.error} />}
        {kind === "camera" && cameras.data?.length === 0 && <Notice tone="warn">{t.live.noCameras}</Notice>}
        {kind === "camera" && cameras.isIdle && <p className="text-soft text-sm">{t.live.chooseCamera}</p>}
        {kind === "recording" && recordings.error && (
          <Failure error={recordings.error} onRetry={() => void recordings.refetch()} />
        )}
      </div>
    </div>
  );
}

function RecordDialog({ open, onClose, send }: { open: boolean; onClose: () => void; send: (c: LiveCommand) => void }) {
  const t = useT();
  const [participant, setParticipant] = useState("");
  const [video, setVideo] = useState(true);
  const [study, setStudy] = useState(false);
  const [interval, setInterval] = useState(5);
  const [consent, setConsent] = useState(false);
  const valid = /^[A-Za-z0-9][A-Za-z0-9_-]{0,15}$/.test(participant);
  return (
    <Dialog open={open} title={t.live.recordTitle} onClose={onClose}>
      <form
        className="space-y-4 text-sm"
        onSubmit={(e) => {
          e.preventDefault();
          send({ action: "record", participant, video, study, consent, kss_interval_min: study ? interval : null });
          setConsent(false);
          onClose();
        }}
      >
        <p className="text-soft">{t.live.recordHint}</p>
        <label className="block">
          <span className="text-soft">{t.live.participant}</span>
          <input
            autoFocus
            value={participant}
            onChange={(e) => setParticipant(e.target.value.trim())}
            aria-invalid={participant !== "" && !valid}
            aria-describedby="participant-hint"
            maxLength={16}
            autoComplete="off"
            className="border-line bg-raised mt-1 min-h-9 w-full rounded-md border px-2"
          />
          <span
            id="participant-hint"
            className={`text-xs ${participant !== "" && !valid ? "text-danger" : "text-soft"}`}
          >
            {t.live.participantHint}
          </span>
        </label>
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={video} onChange={(e) => setVideo(e.target.checked)} />
          {t.live.withVideo}
        </label>
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={study} onChange={(e) => setStudy(e.target.checked)} />
          {t.live.study}
        </label>
        {study && <Slider label={t.live.interval} value={interval} min={1} max={30} step={1} onChange={setInterval} />}
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
          {t.live.consent}
        </label>
        <div className="flex justify-end gap-2">
          <Button onClick={onClose}>{t.common.cancel}</Button>
          <Button type="submit" look="primary" disabled={!valid || !consent}>
            {t.live.startRecord}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}

/** Asks at the start of a study recording, once the calibration no longer needs
 * the person, and then every interval. */
function useKssPrompt(recording: Schemas["LiveRecording"] | null, ready: boolean) {
  const [snoozedUntil, setSnoozed] = useState(0);
  const [forced, setForced] = useState(false);
  const id = recording?.id;
  useEffect(() => {
    setSnoozed(0);
    setForced(false);
  }, [id]);
  const seconds = recording?.seconds ?? 0;
  const due =
    ready &&
    !!recording?.study &&
    seconds >= snoozedUntil &&
    (recording.last_kss_s === null || seconds - recording.last_kss_s >= 60 * (recording.kss_interval_min ?? 5));
  return {
    open: !!recording && (due || forced),
    ask: () => setForced(true),
    done: () => {
      // The server reports the new answer with the next frame.
      setSnoozed(seconds + 5);
      setForced(false);
    },
    later: () => {
      setSnoozed(seconds + 60);
      setForced(false);
    },
  };
}

function Trajectory({
  name,
  history,
  yellow,
  red,
}: {
  name: string;
  history: LiveTick[];
  yellow: number;
  red: number;
}) {
  const t = useT();
  const f = useFormat();
  const now = history[history.length - 1];
  const out = now?.fusers.find((x) => x.name === name);
  const option = useCallback(
    (k: Tokens): Option => {
      const end = history[history.length - 1]?.t ?? 0;
      return {
        ...base(k),
        legend: { show: false },
        grid: { left: 28, right: 6, top: 6, bottom: 20 },
        tooltip: { ...base(k).tooltip, trigger: "axis", valueFormatter: (v: number | null) => f.num(v, 1) },
        xAxis: axis(k, undefined, {
          type: "value",
          min: Math.max(0, end - 300),
          max: Math.max(60, end),
          splitLine: { show: false },
        }),
        yAxis: axis(k, undefined, { min: 0, max: 100, interval: 50 }),
        series: [
          {
            type: "line",
            name: t.fusers[name],
            showSymbol: false,
            data: history.map((h) => [Math.round(10 * h.t) / 10, h.fusers.find((x) => x.name === name)?.index ?? null]),
            lineStyle: { width: 2, color: k.fusers[name] ?? k.ink },
            itemStyle: { color: k.fusers[name] ?? k.ink },
            markLine: limits(k, [
              { value: yellow, label: String(yellow) },
              { value: red, label: String(red) },
            ]),
          },
        ],
      };
    },
    [history, name, yellow, red, t, f],
  );
  return (
    <div className="min-w-0">
      <p className="text-sm">{t.fusers[name] ?? name}</p>
      <div className="mt-1 flex items-center gap-2 text-sm">
        <span className="w-8 text-lg font-medium">{f.num(out?.index)}</span>
        {out && <LevelChip level={out.level} />}
      </div>
      <Plot option={option} height={104} label={`${t.fusers[name]}: ${f.num(out?.index)}`} />
    </div>
  );
}

const PHASES = ["EYES", "MOUTH_CLOSED", "MOUTH_OPEN"] as const;

function Calibration({ metrics }: { metrics: Schemas["LiveMetrics"] }) {
  const t = useT();
  const local = useLocal();
  const phase = metrics.calibration_phase;
  const at = PHASES.findIndex((p) => p === phase);
  return (
    <div className="absolute inset-x-3 bottom-3 rounded-md bg-black/75 p-3 text-white" role="status">
      <p className="mb-2 font-medium">{local(metrics, "message") || t.live.calibration}</p>
      <ol className="grid grid-cols-3 gap-2 text-xs">
        {PHASES.map((p, i) => (
          <li key={p} className={i === at ? "" : "opacity-60"}>
            <div className="mb-1 h-1.5 rounded-sm bg-white/25">
              <div
                className="h-1.5 rounded-sm bg-white"
                style={{
                  width: `${i < at || phase === "DONE" ? 100 : i === at ? 100 * metrics.calibration_progress : 0}%`,
                }}
              />
            </div>
            {t.live.calibrationSteps[p]}
          </li>
        ))}
      </ol>
    </div>
  );
}

export default function Live() {
  const t = useT();
  const f = useFormat();
  const local = useLocal();
  const live = useLive();
  const { message, history } = live;
  const [main, setMain] = useState<string>("linear");
  const [dialog, setDialog] = useState(false);
  const [saved, setSaved] = useState(false);
  const info = useQuery({ queryKey: ["fusers"], queryFn: () => api<Schemas["FusersResponse"]>("/api/fusers") });
  const kss = useKssPrompt(message?.recording ?? null, !message?.metrics?.calibrating);

  // A failed save must not be announced as saved.
  useEffect(() => {
    if (live.error) setSaved(false);
  }, [live.error]);

  const running = message?.state === "running";
  const active = running || message?.state === "starting";
  const metrics = running ? message.metrics : null;
  const tick = message && message.state !== "idle" ? message.tick : null;
  const names = useMemo(() => tick?.fusers.map((x) => x.name) ?? [...FUSERS], [tick]);
  const shown = names.includes(main) ? main : (names[0] ?? "linear");
  const out = tick?.fusers.find((x) => x.name === shown);
  const yellow = info.data?.yellow_from ?? 31;
  const red = info.data?.red_from ?? 61;
  // The participant must not see the index before answering.
  const hidden = !!message?.recording?.study;
  const events = [...(message?.events ?? [])].reverse();

  return (
    <>
      <PageTitle
        aside={
          active && (
            <div className="flex flex-wrap items-center gap-2">
              <Segmented
                label={t.live.overlay}
                value={(message.overlay as "none" | "eyes" | "mesh") ?? "eyes"}
                onChange={(overlay) => live.send({ action: "overlay", overlay })}
                options={(["none", "eyes", "mesh"] as const).map((v) => ({ value: v, label: t.live.overlays[v] }))}
              />
              <Button onClick={() => live.send({ action: "calibrate" })} disabled={!running}>
                {t.live.calibrate}
              </Button>
              {message.recording ? (
                <>
                  <Button onClick={kss.ask}>{t.live.kssNow}</Button>
                  <Button
                    look="danger"
                    onClick={() => {
                      live.send({ action: "stop_recording" });
                      setSaved(true);
                    }}
                  >
                    <Square aria-hidden className="size-4" />
                    {t.live.stopRecord}
                  </Button>
                </>
              ) : (
                <Button
                  disabled={!running}
                  onClick={() => {
                    setSaved(false);
                    setDialog(true);
                  }}
                >
                  <CircleDot aria-hidden className="size-4" />
                  {t.live.record}
                </Button>
              )}
              <Button
                onClick={() => {
                  if (message.recording) setSaved(true);
                  live.send({ action: "stop" });
                }}
              >
                <Square aria-hidden className="size-4" />
                {t.live.stop}
              </Button>
            </div>
          )
        }
      >
        {t.live.title}
      </PageTitle>

      <div className="mb-4 space-y-3 empty:hidden">
        {live.connection === "lost" && <Notice tone="warn">{t.live.disconnected}</Notice>}
        {live.error && (
          <div
            role="alert"
            className="border-danger/50 text-danger flex justify-between gap-3 rounded-md border px-3 py-2 text-sm"
          >
            {local(live.error, "message")}
            <button type="button" className="underline" onClick={live.dismiss}>
              {t.common.close}
            </button>
          </div>
        )}
        {message?.state === "error" && message.error && (
          <div role="alert" className="border-danger/50 text-danger rounded-md border px-3 py-2 text-sm">
            {local(message.error, "message")}
          </div>
        )}
        {saved && !live.busy && message?.state !== "error" && !message?.recording && <Notice>{t.live.saved}</Notice>}
        {!!message?.unavailable.length && (
          <Notice>{t.live.unavailable(message.unavailable.map((n) => t.fusers[n] ?? n).join(", "))}</Notice>
        )}
        {!active && (
          <Card>
            <SourcePicker live={live} />
          </Card>
        )}
      </div>

      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)_minmax(0,1fr)]">
        <section className="border-line relative overflow-hidden rounded-lg border bg-black" aria-label={t.live.image}>
          <canvas
            ref={live.canvas}
            className={`aspect-[4/3] max-h-[26rem] w-full object-contain ${active || message?.state === "ended" ? "" : "invisible"}`}
          />
          {!active && message?.state !== "ended" && (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 p-6 text-center text-white">
              <p className="font-medium">{message ? t.live.idle : t.live.connecting}</p>
              {message && <p className="max-w-sm text-sm text-white/75">{t.live.idleHint}</p>}
            </div>
          )}
          {message?.state === "starting" && (
            <p className="absolute inset-0 flex items-center justify-center text-white" role="status">
              {t.live.starting}
            </p>
          )}
          {active && (
            <div className="absolute inset-x-3 top-3 flex items-center gap-2 text-xs text-white">
              <span className="rounded bg-black/70 px-2 py-1">{message.source}</span>
              <span className="rounded bg-black/70 px-2 py-1">
                {f.num(message.fps)} {t.live.fps}
              </span>
              {message.recording && (
                <span className="ml-auto flex items-center gap-1.5 rounded bg-black/70 px-2 py-1">
                  <CircleDot aria-hidden className="size-3.5 text-[#ff6f61]" />
                  {t.live.recording_} {message.recording.participant} · {f.duration(message.recording.seconds)} · KSS{" "}
                  {message.recording.kss}
                </span>
              )}
            </div>
          )}
          {metrics?.calibrating ? (
            <Calibration metrics={metrics} />
          ) : (
            metrics &&
            !metrics.face && (
              <p role="status" className="absolute inset-x-3 bottom-3 rounded-md bg-black/75 p-3 text-sm text-white">
                {t.live.noFace}
              </p>
            )
          )}
          {message?.state === "ended" && (
            <p role="status" className="absolute inset-x-3 bottom-3 rounded-md bg-black/75 p-3 text-sm text-white">
              {t.live.ended}
            </p>
          )}
        </section>

        {hidden && (
          <Card title={t.live.study.split(":")[0]} className="lg:col-span-2">
            <p className="text-soft text-sm">{t.live.studyHidden}</p>
          </Card>
        )}
        {!hidden && (
          <>
            <Card title={t.live.mainIndex}>
              <Gauge
                index={out?.index ?? null}
                level={out?.level ?? "unknown"}
                yellowFrom={yellow}
                redFrom={red}
                reason={!tick ? t.live.idle : metrics?.calibrating ? t.live.unknownCalibrating : t.live.unknownData}
              />
              <p className="text-soft min-h-5 text-center text-sm">{out?.override ? t.live.override : ""}</p>
              <div className="mt-2 grid grid-cols-[minmax(0,1fr)_auto] items-end gap-4">
                <Select
                  label={t.live.method}
                  value={shown}
                  onChange={setMain}
                  options={names.map((n) => ({ value: n, label: t.fusers[n] ?? n }))}
                />
                <div title={t.live.confidenceHint} className="text-right text-sm">
                  <div className="text-soft">{t.live.confidence}</div>
                  <div className="flex min-h-9 items-center justify-end text-lg font-medium">
                    {f.percent(out?.confidence)}
                  </div>
                </div>
              </div>
            </Card>

            <Card title={t.live.features}>
              {info.data ? (
                <FeatureBars
                  features={info.data.features}
                  windows={info.data.windows}
                  tick={tick}
                  waiting={!!metrics?.calibrating}
                />
              ) : (
                info.error && <Failure error={info.error} onRetry={() => void info.refetch()} />
              )}
            </Card>
          </>
        )}
      </div>

      {!hidden && (
        <div className="mt-4 grid gap-4 lg:grid-cols-[minmax(0,2.5fr)_minmax(0,1fr)]">
          <Card title={t.live.comparison} hint={t.live.comparisonHint}>
            {out?.override && <p className="mb-3 text-sm">{t.live.overrideAll}</p>}
            <div className="grid gap-x-6 gap-y-3 sm:grid-cols-2 xl:grid-cols-3">
              {names.map((n) => (
                <Trajectory key={n} name={n} history={history} yellow={yellow} red={red} />
              ))}
            </div>
          </Card>
          <Card title={t.live.events}>
            {events.length === 0 ? (
              <p className="text-soft text-sm">{t.live.noEvents}</p>
            ) : (
              <ul className="max-h-72 overflow-y-auto text-sm" tabIndex={0} aria-label={t.live.events}>
                {events.map((e) => (
                  <li
                    key={e.id}
                    className="border-line/60 grid grid-cols-[3.5rem_1fr_auto] gap-2 border-b py-1 last:border-0"
                  >
                    <span className="text-soft">{f.duration(e.t)}</span>
                    <span className={e.kind === "blink" ? "text-soft" : ""}>{t.events[e.kind] ?? e.kind}</span>
                    <span className="text-soft">
                      {e.duration_ms !== null ? `${f.num(e.duration_ms)} ${t.live.ms}` : e.value}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </Card>
        </div>
      )}

      <RecordDialog open={dialog} onClose={() => setDialog(false)} send={live.send} />
      <KssDialog open={kss.open} onDone={kss.done} onLater={kss.later} />
    </>
  );
}
