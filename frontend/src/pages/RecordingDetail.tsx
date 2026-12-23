import { useMutation, useQueries, useQuery, useQueryClient } from "@tanstack/react-query";
import type { ECharts } from "echarts/core";
import { ArrowLeft, SlidersHorizontal, Trash2 } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, nearest, post, q, type Schemas } from "../api/client";
import { FUSERS, type Tokens } from "../colors";
import { axis, base, ChartCard, localNumber, type Option } from "../components/Chart";
import { Button, Card, Dialog, Failure, Loading, PageTitle } from "../components/ui";
import { useFormat, useT } from "../i18n";

const KINDS = ["blink", "long_closure", "yawn", "head_drop"];
const LEFT = 112;
const TRACKS = [
  { key: "ear", top: 74, height: 84 },
  { key: "mar", top: 186, height: 60 },
  { key: "pitch", top: 274, height: 60 },
  { key: "index", top: 362, height: 130 },
  { key: "events", top: 520, height: 96 },
] as const;
const HEIGHT = 664;

export default function RecordingDetail() {
  const t = useT();
  const f = useFormat();
  const { dataset = "baseline", id = "" } = useParams();
  const navigate = useNavigate();
  const client = useQueryClient();
  const video = useRef<HTMLVideoElement>(null);
  const chart = useRef<ECharts | null>(null);
  const cursor = useRef<HTMLDivElement>(null);
  const [videoFailed, setVideoFailed] = useState(false);
  const [released, setReleased] = useState(false);
  const [confirm, setConfirm] = useState(false);

  const list = useQuery({
    queryKey: ["recordings", dataset],
    queryFn: () => api<Schemas["RecordingInfo"][]>(`/api/recordings?dataset=${q(dataset)}`),
  });
  const info = list.data?.find((r) => r.id === id);
  const series = useQuery({
    queryKey: ["series", dataset, id],
    queryFn: () =>
      api<Schemas["SeriesResponse"]>(
        `/api/recordings/${q(id)}/series?dataset=${q(dataset)}&fields=ear_mean,mar,dpitch&step=0.1`,
      ),
  });
  const truth = useQuery({
    queryKey: ["truth", dataset, id],
    queryFn: () => api<Schemas["TruthResponse"]>(`/api/recordings/${q(id)}/truth?dataset=${q(dataset)}`),
  });
  const fused = useQueries({
    queries: FUSERS.map((type) => ({
      queryKey: ["fuse", dataset, id, type],
      queryFn: () =>
        post<Schemas["FuseResponse"]>("/api/fuse", { dataset, recording: id, fuser: { type }, step_s: 0.5 }),
      staleTime: Infinity,
    })),
    combine: useCallback((results: { data?: Schemas["FuseResponse"]; error: unknown }[]) => {
      return { data: results.map((r) => r.data), error: results.find((r) => r.error)?.error };
    }, []),
  });
  const remove = useMutation({
    mutationFn: () => {
      // Windows cannot delete a file that the player still holds open.
      video.current?.pause();
      setReleased(true);
      return api(`/api/sessions/${q(id)}`, { method: "DELETE" });
    },
    onError: () => setReleased(false),
    onSuccess: async () => {
      await client.invalidateQueries({ queryKey: ["recordings", "own"] });
      navigate("/recordings?dataset=own");
    },
  });

  const s = series.data;
  const tr = truth.data;
  const last = s?.t[s.t.length - 1] ?? 0;

  const option = useCallback(
    (c: Tokens): Option => {
      if (!s) return {};
      const line = (key: string, track: number): Option => ({
        type: "line",
        name: t.recordings.tracks[track === 0 ? "ear" : track === 1 ? "mar" : "pitch"],
        xAxisIndex: track,
        yAxisIndex: track,
        showSymbol: false,
        sampling: "minmax",
        lineStyle: { width: 1.2, color: c.soft },
        itemStyle: { color: c.soft },
        data: s.t.map((x, i) => [x, s.fields[key]?.[i] ?? null]),
      });
      // Calibration parts are shaded, because no index can exist there.
      const shade: [Option, Option][] = [];
      s.in_segment.forEach((inside, i) => {
        const at = s.t[i] ?? 0;
        const open = shade[shade.length - 1];
        if (!inside && (i === 0 || s.in_segment[i - 1]))
          shade.push([{ xAxis: at, name: t.recordings.calibrating }, { xAxis: last }]);
        else if (inside && i > 0 && !s.in_segment[i - 1] && open) open[1] = { xAxis: at };
      });
      const rows = KINDS.flatMap((k) => [
        `${t.events[k]} · ${t.recordings.truth}`,
        `${t.events[k]} · ${t.recordings.detected}`,
      ]);
      const marks: [number, number, number, number][] = [];
      if (tr) {
        for (const b of tr.blinks) marks.push([0, b, b, 0]);
        for (const x of tr.intervals) marks.push([2 * KINDS.indexOf(x.kind), x.start, x.end, 0]);
        for (const x of tr.detected) marks.push([2 * KINDS.indexOf(x.kind) + 1, x.start, x.end, 1]);
      }
      return {
        ...base(c),
        legend: {
          ...base(c).legend,
          data: [...FUSERS.map((n) => t.fusers[n] ?? n), t.recordings.truth, t.recordings.detected],
          left: LEFT,
          itemWidth: 10,
          itemGap: 8,
          textStyle: { color: c.ink, fontSize: 11 },
        },
        tooltip: {
          ...base(c).tooltip,
          trigger: "axis",
          axisPointer: { type: "line", lineStyle: { color: c.ink, opacity: 0.4 } },
          valueFormatter: (v: unknown) => (typeof v === "number" ? f.num(v, 2) : "–"),
        },
        axisPointer: { link: [{ xAxisIndex: "all" }] },
        grid: TRACKS.map(({ top, height }) => ({ left: LEFT, right: 12, top, height })),
        title: TRACKS.map(({ key, top }) => ({
          text: t.recordings.tracks[key],
          left: LEFT,
          top: top - 17,
          padding: 0,
          textStyle: { color: c.soft, fontSize: 11, fontWeight: 400 },
          show: key !== "ear",
        })).concat([
          {
            text: t.recordings.tracks.ear,
            left: LEFT,
            top: 57,
            padding: 0,
            textStyle: { color: c.soft, fontSize: 11, fontWeight: 400 },
            show: true,
          },
        ]),
        xAxis: TRACKS.map((_, i) =>
          axis(c, i === 4 ? t.common.time : undefined, {
            type: "value",
            gridIndex: i,
            min: 0,
            max: last,
            axisLabel: { show: i === 4, color: c.soft, formatter: localNumber, showMaxLabel: false },
            splitLine: { show: false },
          }),
        ),
        yAxis: [
          axis(c, undefined, { gridIndex: 0, splitNumber: 2, scale: true }),
          axis(c, undefined, { gridIndex: 1, splitNumber: 2 }),
          axis(c, undefined, { gridIndex: 2, splitNumber: 2 }),
          axis(c, undefined, { gridIndex: 3, min: 0, max: 100, interval: 50 }),
          axis(c, undefined, {
            gridIndex: 4,
            type: "category",
            inverse: true,
            data: rows,
            axisLabel: {
              color: c.ink,
              fontSize: 11,
              interval: (i: number) => i % 2 === 0,
              formatter: (v: string) => v.split(" · ")[0],
            },
            splitLine: { show: false },
          }),
        ],
        dataZoom: [
          {
            type: "inside",
            zoomOnMouseWheel: "ctrl",
            moveOnMouseWheel: false,
            xAxisIndex: [0, 1, 2, 3, 4],
            filterMode: "none",
          },
        ],
        series: [
          {
            ...line("ear_mean", 0),
            markArea: {
              silent: true,
              itemStyle: { color: c.raised },
              label: { color: c.soft, fontSize: 10, position: "insideTopLeft" },
              data: shade,
            },
          },
          line("mar", 1),
          line("dpitch", 2),
          ...FUSERS.map((n, i) => ({
            type: "line",
            name: t.fusers[n],
            xAxisIndex: 3,
            yAxisIndex: 3,
            showSymbol: false,
            lineStyle: { width: n === "linear" ? 2.2 : 1.4, color: c.fusers[n] },
            itemStyle: { color: c.fusers[n] },
            data: (fused.data[i]?.t ?? []).map((x, k) => [x, fused.data[i]?.result.index[k] ?? null]),
          })),
          ...[t.recordings.truth, t.recordings.detected].map((label, which) => ({
            type: "custom",
            name: label,
            itemStyle: { color: which ? c.blue : c.ink },
            xAxisIndex: 4,
            yAxisIndex: 4,
            clip: true,
            data: marks.filter((m) => m[3] === which),
            encode: { x: [1, 2], y: 0 },
            tooltip: { show: false },
            renderItem: (
              _: unknown,
              a: { value: (i: number) => number; coord: (p: number[]) => number[]; size: (p: number[]) => number[] },
            ) => {
              const from = a.coord([a.value(1), a.value(0)]);
              const to = a.coord([a.value(2), a.value(0)]);
              const h = (a.size([0, 1])[1] ?? 12) * 0.72;
              const width = Math.max(1.5, (to[0] ?? 0) - (from[0] ?? 0));
              return {
                type: "rect",
                shape: { x: from[0], y: (from[1] ?? 0) - h / 2, width, height: h },
                style: { fill: which ? c.blue : c.ink },
              };
            },
          })),
        ],
      };
    },
    [s, tr, fused.data, t, f, last],
  );

  // The time cursor follows the video without redrawing the chart.
  useEffect(() => {
    let frame = 0;
    const follow = () => {
      const c = chart.current;
      const mark = cursor.current;
      if (c && mark && video.current && !c.isDisposed()) {
        const x = c.convertToPixel({ xAxisIndex: 0 }, video.current.currentTime) as unknown as number;
        const inside = Number.isFinite(x) && x >= LEFT && x <= c.getWidth() - 12;
        mark.style.display = inside ? "block" : "none";
        mark.style.transform = `translateX(${x}px)`;
      }
      frame = requestAnimationFrame(follow);
    };
    frame = requestAnimationFrame(follow);
    return () => cancelAnimationFrame(frame);
  }, []);

  const ready = useCallback((c: ECharts) => {
    chart.current = c;
    c.getZr().on("click", (e: { offsetX: number; offsetY: number }) => {
      const at = c.convertFromPixel({ xAxisIndex: 0 }, e.offsetX) as unknown as number;
      if (video.current && e.offsetX >= LEFT && Number.isFinite(at)) video.current.currentTime = Math.max(0, at);
    });
  }, []);

  const noIndex =
    fused.data.every((d) => d !== undefined) && fused.data.every((d) => d?.result.index.every((v) => v === null));
  const unknownKinds = useMemo(
    () => (tr ? KINDS.filter((k) => !tr.annotated.includes(k)).map((k) => t.events[k] ?? k) : []),
    [tr, t],
  );
  const error = list.error ?? series.error ?? truth.error ?? fused.error;

  return (
    <>
      <PageTitle
        aside={
          <div className="flex gap-2">
            {dataset === "own" && (
              <Button look="danger" onClick={() => setConfirm(true)}>
                <Trash2 aria-hidden className="size-4" />
                {t.recordings.delete}
              </Button>
            )}
            <Link
              to={`/lab?dataset=${q(dataset)}&recording=${q(id)}`}
              className="bg-raised hover:bg-line inline-flex min-h-9 items-center gap-2 rounded-md px-3 text-sm"
            >
              <SlidersHorizontal aria-hidden className="size-4" />
              {t.recordings.openLab}
            </Link>
          </div>
        }
      >
        <Link
          to={`/recordings?dataset=${q(dataset)}`}
          className="text-soft hover:text-ink mr-3 inline-flex align-middle"
          aria-label={t.recordings.back}
          title={t.recordings.back}
        >
          <ArrowLeft aria-hidden className="size-5" />
        </Link>
        <span className="font-mono">{id}</span>
      </PageTitle>
      {error && <Failure error={error} />}
      <div className="grid items-start gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,2.2fr)]">
        <Card title={t.recordings.video} className="xl:sticky xl:top-4">
          {info && !info.has_video ? (
            <p className="text-soft text-sm">{t.recordings.noVideo}</p>
          ) : videoFailed ? (
            <p role="alert" className="text-danger text-sm">
              {t.recordings.videoFailed}
            </p>
          ) : (
            <video
              ref={video}
              controls
              muted
              preload="auto"
              aria-label={`${t.recordings.video} ${id}`}
              className="aspect-[4/3] w-full rounded bg-black"
              src={released ? undefined : `/api/recordings/${q(id)}/video?dataset=${q(dataset)}`}
              onError={() => !released && setVideoFailed(true)}
            />
          )}
          {info && (
            <dl className="mt-3 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
              <dt className="text-soft">{t.recordings.subject}</dt>
              <dd>{info.subject}</dd>
              <dt className="text-soft">{t.recordings.scenario}</dt>
              <dd>{t.scenarios[info.scenario] ?? info.scenario}</dd>
              <dt className="text-soft">{t.recordings.label}</dt>
              <dd>{t.labelKinds[info.label_kind] ?? info.label_kind}</dd>
              <dt className="text-soft">{t.recordings.duration}</dt>
              <dd>
                {f.duration(info.duration_s)} {t.common.minutes}
              </dd>
              {tr && tr.kss.length > 0 && (
                <>
                  <dt className="text-soft">{t.recordings.kss}</dt>
                  <dd>{tr.kss.map((k) => `${f.duration(k.t)}: ${k.value}`).join(" · ")}</dd>
                </>
              )}
            </dl>
          )}
          {unknownKinds.length > 0 && (
            <p className="text-soft mt-3 text-xs">{t.recordings.notAnnotated(unknownKinds.join(", "))}</p>
          )}
        </Card>
        {s ? (
          <div className="relative min-w-0">
            <ChartCard
              title={t.recordings.timeline}
              hint={t.recordings.timelineHint}
              name={`${id}-timeline`}
              option={option}
              height={HEIGHT}
              onReady={ready}
              aside={
                <Button
                  onClick={() => chart.current?.dispatchAction({ type: "dataZoom", start: 0, end: 100 })}
                  className="whitespace-nowrap"
                >
                  {t.recordings.wholeTimeline}
                </Button>
              }
              table={() => ({
                columns: [
                  t.common.time,
                  t.recordings.tracks.ear,
                  t.recordings.tracks.mar,
                  t.recordings.tracks.pitch,
                  ...FUSERS.map((n) => t.fusers[n] ?? n),
                ],
                rows: (fused.data[0]?.t ?? []).map((x, k) => {
                  // The signals have a finer grid than the index.
                  const i = nearest(s.t, x);
                  return [
                    x,
                    ...["ear_mean", "mar", "dpitch"].map((n) => (i === null ? null : (s.fields[n]?.[i] ?? null))),
                    ...fused.data.map((d) => d?.result.index[k] ?? null),
                  ];
                }),
              })}
              overlay={
                <div
                  ref={cursor}
                  className="bg-accent pointer-events-none absolute top-[4.5rem] left-0 hidden w-px"
                  style={{ height: HEIGHT - 116 }}
                />
              }
            >
              {noIndex && <p className="text-soft mt-2 text-sm">{t.live.unknownData}</p>}
            </ChartCard>
          </div>
        ) : (
          series.isPending && <Loading />
        )}
      </div>
      <Dialog open={confirm} title={t.recordings.delete} onClose={() => setConfirm(false)}>
        <p className="mb-4 text-sm">{t.recordings.deleteConfirm(id)}</p>
        {remove.error && <Failure error={remove.error} />}
        <div className="mt-4 flex justify-end gap-2">
          <Button onClick={() => setConfirm(false)}>{t.common.cancel}</Button>
          <Button look="danger" disabled={remove.isPending} onClick={() => remove.mutate()}>
            {t.recordings.deleteFinal}
          </Button>
        </div>
      </Dialog>
    </>
  );
}
