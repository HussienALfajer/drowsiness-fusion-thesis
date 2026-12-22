import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { CircleAlert, CircleCheck, CircleDashed, Play } from "lucide-react";
import { type ReactNode, useEffect, useState } from "react";
import { NavLink, useParams } from "react-router-dom";
import { api, post, q, type Schemas } from "../api/client";
import { Button, Card, DataTable, Failure, Loading, Notice, PageTitle, Select } from "../components/ui";
import { ExperimentCharts } from "../experiments/charts";
import { useT } from "../i18n";

const STATUS = { done: CircleCheck, outdated: CircleAlert, missing: CircleDashed };

type Job = Schemas["JobInfo"];

/** Follows a run over server-sent events until it ends. */
function useJob() {
  const [job, setJob] = useState<Job | null>(null);
  const client = useQueryClient();
  const start = useMutation({
    mutationFn: (experiment: string) => post<Job>(`/api/experiments/${q(experiment)}/run`),
    onSuccess: setJob,
  });
  useEffect(() => {
    // A run that was started before this page was opened is still shown.
    api<Job | null>("/api/jobs/current")
      .then((found) => found?.state === "running" && setJob((j) => j ?? found))
      .catch(() => undefined);
  }, []);
  const id = job?.id;
  const running = job?.state === "running";
  useEffect(() => {
    if (!id || !running) return;
    const lines: string[] = [];
    const source = new EventSource(`/api/jobs/${id}/events`);
    source.addEventListener("line", (e: MessageEvent<string>) => {
      lines.push(JSON.parse(e.data) as string);
      setJob((j) => j && { ...j, lines: [...lines] });
    });
    source.addEventListener("end", (e: MessageEvent<string>) => {
      source.close();
      setJob((j) => j && { ...j, state: JSON.parse(e.data) as Job["state"] });
      void client.invalidateQueries({ queryKey: ["experiments"] });
      void client.invalidateQueries({ queryKey: ["evaluation"] });
    });
    // The browser reconnects by itself and gets all lines again.
    source.onerror = () => (lines.length = 0);
    return () => source.close();
  }, [id, running, client]);
  return { job, start };
}

function Detail({
  info,
  job,
  onRun,
  runError,
}: {
  info: Schemas["ExperimentInfo"];
  job: Job | null;
  onRun: () => void;
  runError: unknown;
}) {
  const t = useT();
  const [table, setTable] = useState("");
  const results = useQuery({
    queryKey: ["experiments", info.id, "results"],
    queryFn: () => api<Schemas["ExperimentResults"]>(`/api/experiments/${q(info.id)}/results`),
    enabled: info.status !== "missing",
  });
  const mine = job?.experiment === info.id ? job : null;
  const chosen = results.data?.tables.find((x) => x.name === table) ?? results.data?.tables[0];
  return (
    <div className="min-w-0 space-y-4">
      <Card
        title={t.experiments.names[info.id] ?? info.id}
        hint={<span className="font-mono">{info.id}</span>}
        aside={
          <Button onClick={onRun} disabled={job?.state === "running"} title={t.experiments.runHint}>
            <Play aria-hidden className="size-4" />
            {info.status === "missing" ? t.experiments.run : t.experiments.rerun}
          </Button>
        }
      >
        <p className="max-w-4xl text-sm" lang="en">
          {info.description}
        </p>
        {info.truth && (
          <p className="text-soft mt-2 text-sm">
            {t.experiments.truth}: <span lang="en">{info.truth}</span>
          </p>
        )}
        {!!runError && (
          <div className="mt-3">
            <Failure error={runError} />
          </div>
        )}
        {mine && (
          <div className="mt-3" role="status">
            <p className="mb-1 text-sm font-medium">
              {mine.state === "running" ? t.experiments.running : t.experiments[mine.state]}
            </p>
            <pre className="bg-raised max-h-40 overflow-auto rounded-md p-3 font-mono text-xs">
              {mine.lines.slice(-12).join("\n") || "…"}
            </pre>
          </div>
        )}
      </Card>
      {info.status === "missing" && <Notice>{t.experiments.status.missing}</Notice>}
      {results.isLoading && <Loading />}
      {results.error && <Failure error={results.error} onRetry={() => void results.refetch()} />}
      {results.data && (
        <>
          <ExperimentCharts results={results.data} />
          <Card title={t.experiments.findings} hint={t.experiments.findingsHint}>
            <ul className="max-w-5xl list-disc space-y-1.5 pl-5 text-sm" lang="en">
              {results.data.findings.map((line, i) => (
                <li key={i}>{markup(line)}</li>
              ))}
            </ul>
          </Card>
          {chosen && (
            <Card
              title={t.experiments.tables}
              hint={t.experiments.tablesHint}
              aside={
                <Select
                  label={t.experiments.choose}
                  value={chosen.name}
                  onChange={setTable}
                  options={results.data.tables.map((x) => ({ value: x.name, label: x.name }))}
                />
              }
            >
              <DataTable table={chosen} />
            </Card>
          )}
          {info.figures.length > 0 && (
            <Card title={t.experiments.figures}>
              <div className="grid gap-4 lg:grid-cols-2">
                {info.figures.map((name) => (
                  <a
                    key={name}
                    href={`/api/experiments/${q(info.id)}/figures/${q(name)}.pdf`}
                    target="_blank"
                    rel="noreferrer"
                    className="block"
                  >
                    <img
                      loading="lazy"
                      src={`/api/experiments/${q(info.id)}/figures/${q(name)}.png`}
                      alt={name.replaceAll("_", " ")}
                      className="w-full rounded-md bg-white p-2"
                    />
                    <span className="text-soft mt-1 block font-mono text-xs">{name}.pdf</span>
                  </a>
                ))}
              </div>
            </Card>
          )}
        </>
      )}
    </div>
  );
}

/** Bold, italic and code of the generated Markdown lines; nothing else occurs. */
export function markup(line: string): ReactNode[] {
  return line.split(/(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/).map((part, i) =>
    /^\*\*.+\*\*$/.test(part) ? (
      <strong key={i}>{part.slice(2, -2)}</strong>
    ) : /^\*.+\*$/.test(part) ? (
      <em key={i}>{part.slice(1, -1)}</em>
    ) : /^`.+`$/.test(part) ? (
      <code key={i} className="text-xs">
        {part.slice(1, -1)}
      </code>
    ) : (
      part
    ),
  );
}

export default function Experiments() {
  const t = useT();
  const { id } = useParams();
  const { job, start } = useJob();
  const list = useQuery({
    queryKey: ["experiments"],
    queryFn: () => api<Schemas["ExperimentInfo"][]>("/api/experiments"),
  });
  if (list.error) return <Failure error={list.error} onRetry={() => void list.refetch()} />;
  if (!list.data) return <Loading />;
  const current = list.data.find((e) => e.id === id) ?? list.data.find((e) => e.id === "04_subsets") ?? list.data[0];
  return (
    <>
      <PageTitle>{t.experiments.title}</PageTitle>
      <div className="grid items-start gap-4 lg:grid-cols-[17rem_minmax(0,1fr)]">
        <nav aria-label={t.experiments.title} className="border-line bg-panel rounded-lg border p-2">
          <ul>
            {list.data.map((e) => {
              const Icon = STATUS[e.status];
              return (
                <li key={e.id}>
                  <NavLink
                    to={`/experiments/${q(e.id)}`}
                    aria-current={e.id === current?.id ? "page" : undefined}
                    className={`flex items-center gap-3 rounded-md px-3 py-2 text-sm ${e.id === current?.id ? "bg-raised font-medium" : "text-soft hover:text-ink"}`}
                  >
                    <Icon className="size-4 shrink-0" aria-label={t.experiments.status[e.status]} />
                    <span className="min-w-0">
                      <span className="block">{t.experiments.names[e.id] ?? e.id}</span>
                      <span className="text-soft block text-xs font-normal">{t.experiments.status[e.status]}</span>
                    </span>
                  </NavLink>
                </li>
              );
            })}
          </ul>
        </nav>
        {current && (
          <Detail
            key={current.id}
            info={current}
            job={job}
            onRun={() => start.mutate(current.id)}
            runError={start.error}
          />
        )}
      </div>
    </>
  );
}
