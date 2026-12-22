import { Activity, FlaskConical, Info, Languages, ListVideo, Moon, Scale, SlidersHorizontal, Sun } from "lucide-react";
import { useQuery } from "@tanstack/react-query";
import { Component, lazy, type ReactNode, Suspense, useEffect } from "react";
import { Link, NavLink, Route, Routes, useLocation } from "react-router-dom";
import { api, type Schemas } from "./api/client";
import { Button, Loading, Notice } from "./components/ui";
import { useT } from "./i18n";
import type { Texts } from "./i18n/de";
import { useUi } from "./store";

const Live = lazy(() => import("./pages/Live"));
const Recordings = lazy(() => import("./pages/Recordings"));
const RecordingDetail = lazy(() => import("./pages/RecordingDetail"));
const Lab = lazy(() => import("./pages/Lab"));
const Experiments = lazy(() => import("./pages/Experiments"));
const Evaluation = lazy(() => import("./pages/Evaluation"));
const About = lazy(() => import("./pages/About"));

const PAGES = [
  { to: "/", key: "live", icon: Activity },
  { to: "/recordings", key: "recordings", icon: ListVideo },
  { to: "/lab", key: "lab", icon: SlidersHorizontal },
  { to: "/experiments", key: "experiments", icon: FlaskConical },
  { to: "/evaluation", key: "evaluation", icon: Scale },
  { to: "/about", key: "about", icon: Info },
] as const;

/** A broken view must say so instead of leaving an empty page. */
class Boundary extends Component<{ t: Texts; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError = () => ({ failed: true });
  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <div role="alert" className="p-8">
        <p className="mb-4">{this.props.t.common.crashed}</p>
        <Button onClick={() => window.location.reload()}>{this.props.t.common.reload}</Button>
      </div>
    );
  }
}

function NotFound() {
  const t = useT();
  return (
    <div className="p-8">
      <h1 className="mb-4 text-xl font-semibold">{t.common.notFound}</h1>
      <Link className="text-accent underline" to="/">
        {t.common.toLive}
      </Link>
    </div>
  );
}

/** The sleepiness question lives on the live page: say so on all others. */
function RecordingReminder() {
  const t = useT();
  const status = useQuery({
    queryKey: ["live-status"],
    queryFn: () => api<Schemas["LiveStatus"]>("/api/live/status?history=false"),
    refetchInterval: 5000,
    staleTime: 0,
  });
  if (!status.data?.message?.recording) return null;
  return (
    <div className="mb-4">
      <Notice tone="warn">
        {t.live.recordingElsewhere}{" "}
        <Link className="underline" to="/">
          {t.live.recordingBack}
        </Link>
      </Notice>
    </div>
  );
}

export function App() {
  const t = useT();
  const { language, theme, setLanguage, setTheme } = useUi();
  const path = useLocation().pathname;

  useEffect(() => {
    document.documentElement.lang = language;
    document.documentElement.dataset.theme = theme;
  }, [language, theme]);
  useEffect(() => {
    const page = PAGES.find((p) => (p.to === "/" ? path === "/" : path.startsWith(p.to)));
    document.title = page ? `${t.nav[page.key]} · ${t.app.name}` : t.app.name;
  }, [path, t]);

  return (
    <div className="flex min-h-screen flex-col lg:flex-row">
      <a href="#main" className="bg-accent text-on-accent absolute -top-20 left-2 z-50 rounded px-3 py-2 focus:top-2">
        {t.app.skip}
      </a>
      <header className="border-line bg-panel flex shrink-0 items-center gap-4 border-b px-3 py-2 lg:sticky lg:top-0 lg:h-screen lg:w-52 lg:flex-col lg:items-stretch lg:border-r lg:border-b-0 lg:py-4">
        <Link to="/" className="flex items-center gap-2.5 px-2 lg:mb-3">
          <img src="/icon.svg" alt="" className="size-8" />
          <span className="font-semibold tracking-tight">{t.app.name}</span>
        </Link>
        <nav aria-label={t.nav.label} className="flex flex-1 gap-1 overflow-x-auto lg:flex-col">
          {PAGES.map(({ to, key, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              className={({ isActive }) =>
                `flex min-h-10 items-center gap-3 rounded-md px-3 text-sm whitespace-nowrap transition-colors duration-150 ${
                  isActive ? "bg-raised text-ink font-medium" : "text-soft hover:text-ink hover:bg-raised/60"
                }`
              }
            >
              <Icon aria-hidden className="size-4 shrink-0" />
              {t.nav[key]}
            </NavLink>
          ))}
        </nav>
        <div className="flex gap-1 lg:flex-col">
          <button
            type="button"
            className="text-soft hover:text-ink hover:bg-raised/60 flex min-h-10 items-center gap-3 rounded-md px-3 text-sm"
            onClick={() => setLanguage(language === "de" ? "en" : "de")}
            lang={language === "de" ? "en" : "de"}
          >
            <Languages aria-hidden className="size-4" />
            {language === "de" ? "English" : "Deutsch"}
          </button>
          <button
            type="button"
            className="text-soft hover:text-ink hover:bg-raised/60 flex min-h-10 items-center gap-3 rounded-md px-3 text-sm"
            onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
          >
            {theme === "dark" ? <Sun aria-hidden className="size-4" /> : <Moon aria-hidden className="size-4" />}
            {theme === "dark" ? t.settings.toLight : t.settings.toDark}
          </button>
        </div>
      </header>
      <main id="main" tabIndex={-1} className="mx-auto w-full max-w-[1720px] min-w-0 flex-1 p-4 outline-none">
        {path !== "/" && <RecordingReminder />}
        <Boundary key={path} t={t}>
          <Suspense fallback={<Loading />}>
            <Routes>
              <Route path="/" element={<Live />} />
              <Route path="/recordings" element={<Recordings />} />
              <Route path="/recordings/:dataset/:id" element={<RecordingDetail />} />
              <Route path="/lab" element={<Lab />} />
              <Route path="/experiments" element={<Experiments />} />
              <Route path="/experiments/:id" element={<Experiments />} />
              <Route path="/evaluation" element={<Evaluation />} />
              <Route path="/about" element={<About />} />
              <Route path="*" element={<NotFound />} />
            </Routes>
          </Suspense>
        </Boundary>
      </main>
    </div>
  );
}
