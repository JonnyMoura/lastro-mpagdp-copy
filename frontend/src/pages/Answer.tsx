import type { ReactNode } from "react";
import { Link, useParams } from "react-router-dom";

import PageHeader, { PAGE_SHELL } from "../components/PageHeader";
import VideoCover from "../components/VideoCover";
import LoadingState from "../components/LoadingState";
import { useContentReady } from "../composables/usePageTransition";
import { useAsk } from "../composables/useAsk";
import { useChat } from "../composables/useChat";
import { categoryColor } from "../data/categories";

type Mark =
  | { start: number; end: number; type: "search"; text: string }
  | { start: number; end: number; type: "video"; video: AnswerVideo };

const unique = (list: string[]) => [...new Set(list)];

// [first sentence, rest, index in text where rest starts]
const splitFirstSentence = (text: string): [string, string, number] => {
  const match = text.match(/^([\s\S]+?[.!?]["”]?)\s+(?=[A-ZÀ-Ú"«])/);
  return match
    ? [match[1], text.slice(match[0].length), match[0].length]
    : [text, "", text.length];
};

const padCount = (n: number) => String(n).padStart(2, "0");

const videoTitle = (video: AnswerVideo) =>
  video.label ? `${video.title} · ${video.label}` : video.title;

// Video marks come from the exact link positions the backend sends (several
// videos can share a title); people/places are found by text, never on top
// of a video mark.
function findMarks(
  text: string,
  offset: number,
  links: AnswerLink[],
  videosById: Record<string, AnswerVideo>,
  searches: string[],
): Mark[] {
  const marks: Mark[] = [];
  links.forEach((link) => {
    const video = videosById[link.videoId];
    const start = link.start - offset;
    const end = link.end - offset;
    if (video && start >= 0 && end <= text.length) {
      marks.push({ start, end, type: "video", video });
    }
  });
  const videoMarks = [...marks];
  const free = (start: number, end: number) =>
    videoMarks.every((m) => end <= m.start || start >= m.end);
  const addAll = (
    needle: string,
    make: (start: number, end: number) => Mark,
  ) => {
    let at = text.indexOf(needle);
    while (at >= 0) {
      marks.push(make(at, at + needle.length));
      at = text.indexOf(needle, at + needle.length);
    }
  };

  searches.forEach((search) =>
    addAll(search, (start, end) => ({
      start,
      end,
      type: "search",
      text: search,
    })),
  );
  const kept = marks.filter(
    (mark) => mark.type === "video" || free(mark.start, mark.end),
  );
  marks.length = 0;
  marks.push(...kept);

  marks.sort((a, b) => a.start - b.start || b.end - a.end);
  return marks.filter((mark, i) => i === 0 || mark.start >= marks[i - 1].end);
}

const answerLoadingMessages = [
  ["A", "consultar", "o", "arquivo..."],
  ["A", "escrever", "a", "resposta..."],
  ["Já", "não", "falta", "muito..."],
  ["Só", "mais", "um", "pouco..."],
];

const Answer: React.FC = () => {
  useContentReady(true);
  const { id } = useParams();
  const { answers } = useChat();
  const job = id ? answers[id] : undefined;

  if (job?.status === "done" && job.result) {
    return <AnswerView answer={job.result} />;
  }

  return (
    <div className={PAGE_SHELL}>
      <PageHeader
        label="Pergunta"
        title={job?.question ?? "Pergunta indisponível"}
        subtitle={
          !job
            ? "Esta pergunta já não está disponível: a sessão terminou."
            : job.status === "error"
              ? job.error
              : undefined
        }
      />
      {job && job.status !== "error" && (
        <LoadingState
          messages={
            job.status === "queued" && (job.position ?? 0) > 1
              ? [["Na", "fila,", "posição", `${job.position}...`]]
              : answerLoadingMessages
          }
        />
      )}
    </div>
  );
};

const AnswerView: React.FC<{ answer: Answer }> = ({ answer }) => {
  const { ask, canAsk } = useAsk();
  const { question, paragraphs, videos, followUps } = answer;
  const videosById = Object.fromEntries(videos.map((v) => [v.id, v]));

  const people = unique(videos.map((v) => v.author).filter(Boolean));
  const places = unique(
    videos
      .flatMap((v) => [
        v.label,
        ...(v.places ?? v.info.split(" · ")[0].split(", ")),
      ])
      .filter((p): p is string => !!p),
  );

  const categories = Object.entries(
    videos.reduce<Record<string, number>>((acc, v) => {
      acc[v.category] = (acc[v.category] || 0) + 1;
      return acc;
    }, {}),
  ).sort((a, b) => b[1] - a[1]);

  const renderText = (
    text: string,
    offset: number,
    links: AnswerLink[],
  ): ReactNode[] => {
    const nodes: ReactNode[] = [];
    let position = 0;

    findMarks(text, offset, links, videosById, [...people, ...places]).forEach((mark, i) => {
      if (mark.start > position) nodes.push(text.slice(position, mark.start));
      const word = text.slice(mark.start, mark.end);
      const punctuation =
        text.slice(mark.end).match(/^[,.;:!?"”)]+/)?.[0] ?? "";

      nodes.push(
        <span key={i} className={punctuation ? "whitespace-nowrap" : undefined}>
          {mark.type === "search" ? (
            <button
              type="button"
              onClick={() => ask(mark.text)}
              disabled={!canAsk}
              className="inline p-0 text-left text-white hover:underline underline-offset-[3px] decoration-1 cursor-pointer disabled:cursor-wait"
            >
              {word}
            </button>
          ) : (
            <Link
              to={`/projetos/${mark.video.id}`}
              className="hover:underline underline-offset-[3px] decoration-1"
              style={{ color: categoryColor(mark.video.category) }}
            >
              {word}
            </Link>
          )}
          {punctuation}
        </span>,
      );

      position = mark.end + punctuation.length;
    });

    if (position < text.length) nodes.push(text.slice(position));
    return nodes;
  };

  return (
    <div className={PAGE_SHELL}>
      <PageHeader
        label="Pergunta"
        title={question}
        facts={[
          ["Vídeos citados", padCount(videos.length)],
          ["Vozes", padCount(people.length)],
          ["Categorias do arquivo", padCount(categories.length)],
        ]}
      />

      <section className="flex flex-col gap-2.5 pb-10">
        <div className="flex h-2.5 w-full">
          {categories.map(([name, count]) => (
            <span
              key={name}
              title={name}
              style={{
                flexGrow: count,
                backgroundColor: categoryColor(name),
              }}
            />
          ))}
        </div>
        <ul className="flex flex-wrap gap-x-6 gap-y-1.5">
          {categories.map(([name, count]) => (
            <li
              key={name}
              className="flex items-center gap-2 font-mono-regular text-[11px] uppercase tracking-[0.06em] text-color-2"
            >
              <span
                className="w-2.5 h-2.5"
                style={{ backgroundColor: categoryColor(name) }}
              />
              {name}&nbsp;&nbsp;{padCount(count)}
            </li>
          ))}
        </ul>
      </section>

      <main>
        {paragraphs.map((paragraph, idx) => {
          const text = paragraph.text;
          const [first, rest, restStart] = splitFirstSentence(text);
          const cited = unique(paragraph.links.map((l) => l.videoId))
            .map((videoId) => videosById[videoId])
            .filter((v): v is AnswerVideo => !!v);
          const extras = cited.slice(1);
          const searches = [
            ...people.filter((p) => text.includes(p)).map((p) => ["Pessoa", p]),
            ...places.filter((p) => text.includes(p)).map((p) => ["Local", p]),
          ].sort((a, b) => text.indexOf(a[1]) - text.indexOf(b[1]));
          const mediaFirst = idx % 2 === 0;
          const mediaColumn = mediaFirst ? "lg:col-start-1" : "lg:col-start-2";
          const textColumn = mediaFirst ? "lg:col-start-2" : "lg:col-start-1";

          return (
            <section
              key={idx}
              className={`border-t border-color-2/25 pt-10 pb-14 grid gap-y-8 lg:gap-y-3 lg:gap-x-14 ${
                cited.length
                  ? `lg:grid-rows-[auto_1fr] ${mediaFirst ? "lg:grid-cols-[minmax(0,1fr)_560px]" : "lg:grid-cols-[560px_minmax(0,1fr)]"}`
                  : ""
              }`}
            >
              {cited.length > 0 && (
                <div className={`min-w-0 lg:row-start-1 ${mediaColumn}`}>
                  <VideoCover
                    {...cited[0]}
                    title={videoTitle(cited[0])}
                    size="large"
                  />
                </div>
              )}

              <div
                className={`flex flex-col gap-4 ${cited.length ? `lg:row-start-1 lg:row-span-2 lg:self-start ${textColumn}` : "max-w-[860px]"}`}
              >
                <p className="font-regular text-xl md:text-2xl leading-[1.35] tracking-[-0.01em] text-color-1/80">
                  {renderText(first, 0, paragraph.links)}
                </p>
                {rest && (
                  <p className="font-regular text-[17px] leading-[1.6] text-color-1/70">
                    {renderText(rest, restStart, paragraph.links)}
                  </p>
                )}

                {searches.length > 0 && (
                  <div className="flex flex-col gap-2.5 pt-3">
                    <span className="font-mono-regular text-[11px] uppercase tracking-[0.08em] text-color-2">
                      Pesquisar a partir daqui
                    </span>
                    <div className="flex flex-wrap gap-2">
                      {searches.map(([kind, value]) => (
                        <button
                          key={value}
                          type="button"
                          onClick={() => ask(value)}
                          disabled={!canAsk}
                          className="group flex items-center gap-2.5 px-3 py-2 border border-color-1/40 hover:bg-color-1 hover:border-color-1 transition-colors duration-150 cursor-pointer disabled:cursor-wait"
                        >
                          <span className="font-mono-regular text-[10px] uppercase tracking-[0.06em] text-color-2/70 group-hover:text-color-bg/60">
                            {kind}
                          </span>
                          <span className="font-regular text-sm text-color-1 group-hover:text-color-bg">
                            {value}
                          </span>
                          <span className="font-mono-regular text-[13px] text-color-1 group-hover:text-color-bg">
                            →
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              {extras.length > 0 && (
                <div
                  className={`min-w-0 lg:row-start-2 lg:self-start ${mediaColumn} ${extras.length > 1 ? "grid grid-cols-1 sm:grid-cols-2 gap-3" : ""}`}
                >
                  {extras.map((video) => (
                    <VideoCover
                      key={video.id}
                      {...video}
                      title={videoTitle(video)}
                      size={extras.length > 1 ? "medium" : "slim"}
                    />
                  ))}
                </div>
              )}
            </section>
          );
        })}
      </main>

      <section className="border-t border-color-2/25 pt-10 pb-6 flex flex-col gap-4">
        <span className="font-mono-regular text-xs uppercase tracking-[0.1em] text-color-2">
          Perguntar a seguir
        </span>
        <ul className="border-b border-color-2/25">
          {followUps.map((followUp) => (
            <li key={followUp} className="border-t border-color-2/25">
              <button
                type="button"
                onClick={() => ask(followUp)}
                disabled={!canAsk}
                className="group w-full flex items-center gap-4 md:gap-6 py-4 text-left cursor-pointer disabled:cursor-wait"
              >
                <span className="flex-1 font-regular text-xl md:text-2xl leading-[1.35] tracking-[-0.01em] text-color-1 group-hover:underline underline-offset-4 decoration-1">
                  {followUp}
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

export default Answer;
