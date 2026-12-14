import { useEffect, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";

import { getProject, getSuggestions } from "../requests/requests";
import LoadingState from "../components/LoadingState";
import PageHeader, { PAGE_SHELL } from "../components/PageHeader";
import VideoCover from "../components/VideoCover";
import { useContentReady } from "../composables/usePageTransition";
import { useAsk } from "../composables/useAsk";
import { useVimeoMeta } from "../composables/useVimeoMeta";
import { categoryColor } from "../data/categories";
import { STATIC_PROJECTS, STATIC_SUGGESTIONS } from "../data/staticProjects";

const suggestionsLoadingMessages = [
  ["A", "gerar", "sugestões..."],
  ["A", "procurar", "projectos", "relacionados..."],
];

const ASK_ABOUT_PROJECT = [
  "Do mesmo autor",
  "Mesmo local de gravação",
  "Projeto de categoria semelhante",
  "Vídeos com instrumentos parecidos",
];

const PER_PAGE = 4;

const has = (v?: string | null): v is string => !!v && v.trim() !== "";
const normalize = (t: string) =>
  t
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/\s+/g, " ")
    .trim();

function formatDate(dateString: string): string {
  const date = new Date(dateString);
  if (isNaN(date.getTime())) return dateString;
  const day = String(date.getDate()).padStart(2, "0");
  const month = String(date.getMonth() + 1).padStart(2, "0");
  return `${day}-${month}-${date.getFullYear()}`;
}

const capitalise = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

function themesOf(p: Project): string[] {
  if (!has(p.keywords)) return [];
  const exclude = new Set<string>();
  [p.title, p.author, p.location, p.municipality, p.district, p.region]
    .filter(has)
    .forEach((f) => f.split(",").forEach((t) => exclude.add(normalize(t))));
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of p.keywords.split(",")) {
    const k = raw.trim();
    const n = normalize(k);
    if (!k || exclude.has(n)) continue;
    const stem = n.split(" ")[0].slice(0, 5);
    if (seen.has(stem)) continue;
    seen.add(stem);
    out.push(k);
    if (out.length === 6) break;
  }
  return out;
}

const SuggestionRow: React.FC<{ suggestion: Suggestion }> = ({
  suggestion,
}) => {
  const [visible, setVisible] = useState(PER_PAGE);
  const items = suggestion.projects.slice(0, visible);
  const left = suggestion.projects.length - visible;

  return (
    <section className="border-t border-color-2/25 pt-9 pb-12 flex flex-col gap-5">
      <h2 className="font-bold text-2xl md:text-[34px] leading-[1.1] tracking-[-0.025em] text-color-1">
        {suggestion.description}
      </h2>
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        {items.map((p) => (
          <VideoCover
            key={p.id}
            id={String(p.id)}
            title={p.title}
            author={p.author}
            category={p.category}
            size="medium"
          />
        ))}
      </div>
      {left > 0 && (
        <button
          type="button"
          onClick={() => setVisible((v) => v + PER_PAGE)}
          className="self-start font-mono-regular text-xs uppercase tracking-[0.08em] text-color-2 hover:text-color-1 underline underline-offset-4 cursor-pointer"
        >
          Mostrar mais ({left} restantes)
        </button>
      )}
    </section>
  );
};

const Project: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const { ask, canAsk } = useAsk();
  const [project, setProject] = useState<Project>();
  const [suggestions, setSuggestions] = useState<Suggestions>([]);
  const [isLoadingProject, setIsLoadingProject] = useState(true);
  const [isLoadingSuggestions, setIsLoadingSuggestions] = useState(true);
  const { duration } = useVimeoMeta(id ?? "");

  useContentReady(!!project && !isLoadingProject);

  useEffect(() => {
    if (!id) return;
    setIsLoadingProject(true);
    setIsLoadingSuggestions(true);
    setProject(undefined);
    setSuggestions([]);

    const local = STATIC_PROJECTS[id];
    if (local) {
      setProject(local);
      setIsLoadingProject(false);
      setSuggestions(STATIC_SUGGESTIONS[id] ?? []);
      setIsLoadingSuggestions(false);
      return;
    }

    getProject(id).then((res) => {
      setProject(res as Project);
      setIsLoadingProject(false);
    });
    getSuggestions(id).then((res) => {
      setSuggestions(res as Suggestions);
      setIsLoadingSuggestions(false);
    });
  }, [id]);

  if (!project || !id) return <div />;

  const color = categoryColor(project.category);

  const facts = [
    ["Duração", duration],
    ["Data", has(project.date) ? formatDate(project.date) : null],
    [
      "Região",
      project.region || project.district || project.municipality || null,
    ],
  ].filter((f): f is [string, string] => has(f[1]));

  const details = (
    [
      ["Categoria", project.category],
      ["Local", project.location],
      [
        "Instrumentos",
        has(project.instruments) ? capitalise(project.instruments) : "",
      ],
      ["Direção", project.direction],
      ["Som", project.sound],
      ["Produção", project.production],
      ["Apoio", project.support],
      ["Assistência", project.assistance],
      ["Pesquisa", project.research],
    ] as [string, string | undefined][]
  ).filter((d): d is [string, string] => has(d[1]));

  const shownRegion =
    project.region || project.district || project.municipality;
  const places = [
    ...new Set([project.municipality, project.region].filter(has)),
  ].filter((p) => p !== shownRegion);
  const chips: [string, string][] = [
    ...places.map((p) => ["Local", p] as [string, string]),
    ...themesOf(project).map((t) => ["Tema", t] as [string, string]),
  ];

  return (
    <div className={PAGE_SHELL}>
      <PageHeader
        label={
          <button
            type="button"
            onClick={() => navigate("/explorar")}
            className="uppercase tracking-[0.1em] hover:text-color-1 cursor-pointer"
          >
            ←&nbsp;&nbsp;Explorar
          </button>
        }
        title={has(project.title) ? project.title : "Sem título registado"}
        subtitle={
          (has(project.category) || has(project.author)) && (
            <>
              {has(project.category) && (
                <span style={{ color }}>{project.category}</span>
              )}
              {has(project.category) && has(project.author) && (
                <span className="text-color-2"> · </span>
              )}
              {has(project.author) && (
                <button
                  type="button"
                  onClick={() => ask(project.author)}
                  disabled={!canAsk}
                  className="inline p-0 text-color-1 hover:underline underline-offset-4 decoration-1 cursor-pointer disabled:cursor-wait"
                >
                  {project.author}
                </button>
              )}
            </>
          )
        }
        facts={facts}
      />

      <div className="w-full aspect-video bg-black">
        <iframe
          key={id}
          src={`https://player.vimeo.com/video/${id}?chromecast=0&title=0&byline=0&portrait=0&color=F2F2F2`}
          className="w-full h-full border-0 bg-black"
          allow="autoplay; fullscreen; picture-in-picture"
          title={project.title}
        />
      </div>
      <div className="w-full h-2.5" style={{ backgroundColor: color }} />

      <section className="flex flex-col gap-10 pt-12 pb-14">
        {details.length > 0 && (
          <dl className="grid lg:grid-cols-2 lg:gap-x-14 [&>div:last-child]:border-b lg:[&>div:nth-last-child(-n+2)]:border-b">
            {details.map(([label, value]) => (
              <div
                key={label}
                className="flex gap-4 py-3.5 border-t border-color-2/25 border-b-color-2/25"
              >
                <dt className="w-[130px] md:w-[150px] shrink-0 pt-0.5 font-mono-regular text-[11px] uppercase tracking-[0.06em] text-color-2">
                  {label}
                </dt>
                <dd className="flex-1 font-regular text-base leading-[1.4] text-color-1">
                  <button
                    type="button"
                    onClick={() => ask(value)}
                    disabled={!canAsk}
                    className="inline p-0 text-left hover:underline underline-offset-[3px] decoration-1 cursor-pointer disabled:cursor-wait"
                  >
                    {value}
                  </button>
                </dd>
              </div>
            ))}
          </dl>
        )}

        {chips.length > 0 && (
          <div className="flex flex-col gap-3">
            <span className="font-mono-regular text-[11px] uppercase tracking-[0.08em] text-color-2">
              Pesquisar a partir daqui
            </span>
            <div className="flex flex-wrap gap-2">
              {chips.map(([kind, text]) => (
                <button
                  key={kind + text}
                  type="button"
                  onClick={() => ask(text)}
                  disabled={!canAsk}
                  className="group flex items-center gap-2.5 px-3 py-2 border border-color-1/40 hover:bg-color-1 hover:border-color-1 transition-colors duration-150 cursor-pointer disabled:cursor-wait"
                >
                  <span className="font-mono-regular text-[10px] uppercase tracking-[0.06em] text-color-2/70 group-hover:text-color-bg/60">
                    {kind}
                  </span>
                  <span className="font-regular text-sm text-color-1 group-hover:text-color-bg">
                    {text}
                  </span>
                  <span className="font-mono-regular text-[13px] text-color-1 group-hover:text-color-bg">
                    →
                  </span>
                </button>
              ))}
            </div>
          </div>
        )}
      </section>

      {isLoadingSuggestions ? (
        <LoadingState
          messages={suggestionsLoadingMessages}
          fullHeight={false}
        />
      ) : (
        suggestions
          .filter((s) => s.projects && s.projects.length > 0)
          .map((s, i) => <SuggestionRow key={i} suggestion={s} />)
      )}

      <section className="border-t border-color-2/25 pt-10 pb-6 flex flex-col gap-4">
        <span className="font-mono-regular text-xs uppercase tracking-[0.1em] text-color-2">
          Perguntar sobre este vídeo
        </span>
        <ul className="border-b border-color-2/25">
          {ASK_ABOUT_PROJECT.map((q) => (
            <li key={q} className="border-t border-color-2/25">
              <button
                type="button"
                onClick={() => ask(q, id)}
                disabled={!canAsk}
                className="group w-full flex items-center gap-4 md:gap-6 py-4 text-left cursor-pointer disabled:cursor-wait"
              >
                <span className="flex-1 font-regular text-xl md:text-2xl leading-[1.35] tracking-[-0.01em] text-color-1 group-hover:underline underline-offset-4 decoration-1">
                  {q}
                </span>
                <span className="font-mono-regular text-base text-color-1 transition-transform duration-150 group-hover:translate-x-1">
                  →
                </span>
              </button>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
};

export default Project;
