import { useEffect, useLayoutEffect, useRef, useState } from "react";

import AnswerView from "../components/AnswerView";
import CookiePopup from "../components/CookiePopup";
import LoadingState from "../components/LoadingState";
import { PAGE_SHELL } from "../components/PageHeader";
import SearchResults from "../components/SearchResults";
import { answerFacts, searchFacts } from "../data/questionFacts";
import { useChat } from "../composables/useChat";
import { useContentReady } from "../composables/usePageTransition";
import { getRandomProjects } from "../requests/requests";

const searchLoadingMessages = [
  ["A", "procurar..."],
  ["Já", "não", "falta", "muito..."],
  ["A", "ponderar..."],
  ["Só", "mais", "um", "pouco..."],
  ["A", "finalizar..."],
];

const answerLoadingMessages = [
  ["A", "consultar", "o", "arquivo..."],
  ["A", "escrever", "a", "resposta..."],
  ["Já", "não", "falta", "muito..."],
  ["Só", "mais", "um", "pouco..."],
];

const SERVER_ERROR =
  "Não foi possível comunicar com o servidor. Tente novamente mais tarde.";

const startDescriptions = [
  "Um ponto de partida",
  "Apenas o começo",
  "Vai um empurrão?",
];

const messageKey = (message: ChatMessage, idx: number) => message.id ?? idx;

const messageLabel = (message: ChatMessage, idx: number) =>
  `Pesquisa ${String(messageKey(message, idx) + 1).padStart(2, "0")}`;

const Collapse = ({
  open,
  children,
}: {
  open: boolean;
  children: React.ReactNode;
}) => (
  <div
    inert={!open}
    className={`grid transition-[grid-template-rows,opacity] duration-500 ease-in-out motion-reduce:transition-none ${
      open ? "grid-rows-[1fr] opacity-100" : "grid-rows-[0fr] opacity-0"
    }`}
  >
    <div className="min-h-0 overflow-x-visible overflow-y-clip">{children}</div>
  </div>
);

const QuestionTitle = ({ open, text }: { open: boolean; text: string }) => {
  const ref = useRef<HTMLHeadingElement>(null);
  const last = useRef<{ left: number; top: number; open: boolean } | null>(
    null,
  );

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const next = { left: el.offsetLeft, top: el.offsetTop, open };
    const prev = last.current;
    last.current = next;
    if (
      !prev ||
      prev.open === open ||
      window.matchMedia("(prefers-reduced-motion: reduce)").matches
    )
      return;
    el.animate(
      [
        {
          transform: `translate(${prev.left - next.left}px, ${prev.top - next.top}px)`,
        },
        { transform: "none" },
      ],
      { duration: 500, easing: "ease-in-out" },
    );
  }, [open]);

  return (
    <h2
      ref={ref}
      className={`min-w-0 origin-top-left transition-[font-size,line-height,letter-spacing,color,padding] duration-500 ease-in-out motion-reduce:transition-none ${
        open
          ? "col-start-1 col-span-full lg:col-span-2 row-start-2 pt-4 font-bold text-[2.5rem] md:text-6xl xl:text-[76px] leading-[0.94] tracking-[-0.045em] text-color-1 break-words"
          : "col-start-1 col-span-full row-start-2 pt-2 pb-4 pointer-events-none truncate font-regular text-lg md:text-2xl leading-[1.35] tracking-[-0.01em] text-color-1/70 peer-hover:text-color-1"
      }`}
    >
      {text}
    </h2>
  );
};

const Facts = ({
  open,
  facts,
}: {
  open: boolean;
  facts: [string, string][];
}) => (
  <dl
    className={`col-span-full row-start-3 lg:col-span-1 lg:col-start-3 lg:row-start-2 flex flex-wrap lg:flex-col lg:flex-nowrap gap-x-6 gap-y-3 lg:gap-3.5 lg:mt-4 lg:w-[260px] lg:pl-6 lg:border-l border-color-2/25 overflow-hidden transition-[max-height,opacity,padding] duration-500 ease-in-out motion-reduce:transition-none ${
      open ? "max-h-80 pt-8 lg:pt-0 opacity-100" : "max-h-0 pt-0 opacity-0"
    }`}
  >
    {facts.map(([label, value]) => (
      <div key={label} className="flex flex-col gap-1">
        <dt className="font-mono-regular text-[11px] uppercase tracking-[0.06em] text-color-2">
          {label}
        </dt>
        <dd className="font-regular text-base leading-[1.4] text-color-1">
          {value}
        </dd>
      </div>
    ))}
  </dl>
);

const Explore: React.FC = () => {
  const { messages, isLoading, addMessage, answers } = useChat();
  const [openKey, setOpenKey] = useState<number | null>(() =>
    messages.length
      ? messageKey(messages[messages.length - 1], messages.length - 1)
      : null,
  );
  const messageRefs = useRef<Record<number, HTMLElement | null>>({});
  const loadingRef = useRef<HTMLDivElement | null>(null);
  const lastCount = useRef(messages.length);

  useContentReady(true);

  const handleStartExploring = async () => {
    try {
      const randomProjects = await getRandomProjects(100);
      addMessage({
        prompt: "começar a explorar",
        descriptions: [
          startDescriptions[
            Math.floor(Math.random() * startDescriptions.length)
          ],
        ],
        results: [randomProjects as Projects],
      });
    } catch (error) {
      console.error("Error fetching random projects:", error);
    }
  };

  const toggle = (key: number) => {
    setOpenKey((current) => (current === key ? null : key));
  };

  useEffect(() => {
    messageRefs.current[lastCount.current - 1]?.scrollIntoView({
      behavior: "instant",
      block: "start",
    });
  }, []);

  useEffect(() => {
    if (isLoading) {
      setOpenKey(null);
      loadingRef.current?.scrollIntoView({
        behavior: "smooth",
        block: "center",
      });
    }
  }, [isLoading]);

  useEffect(() => {
    if (messages.length > lastCount.current) {
      const idx = messages.length - 1;
      const key = messageKey(messages[idx], idx);
      requestAnimationFrame(() => setOpenKey(key));
      setTimeout(() => {
        messageRefs.current[idx]?.scrollIntoView({
          behavior: "smooth",
          block: "start",
        });
      }, 550);
    }
    if (messages.length === 0) setOpenKey(null);
    lastCount.current = messages.length;
  }, [messages]);

  const isEmpty = messages.length === 0 && !isLoading;

  return (
    <div className={PAGE_SHELL}>
      <CookiePopup />

      {isEmpty && (
        <div className="fixed top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 text-center z-0">
          <p className="text-body-1 text-color-1">
            <span className="opacity-50">Escreva na barra de pesquisa ou </span>
            <button
              onClick={handleStartExploring}
              className="text-color-1 opacity-50 hover:opacity-100 underline transition-opacity duration-300 cursor-pointer"
            >
              clique aqui
            </button>
            <span className="opacity-50"> para começar.</span>
          </p>
        </div>
      )}

      {messages.map((message, idx) => {
        const key = messageKey(message, idx);
        const isOpen = openKey === key;
        const label = messageLabel(message, idx);
        const hasResults = !!message.results && message.results.length > 0;
        const job = message.answerId ? answers[message.answerId] : undefined;
        const answer = job?.status === "done" ? job.result : undefined;
        const isWriting = job?.status === "queued" || job?.status === "running";
        const error =
          message.answerError ||
          (job?.status === "error" ? job.error || SERVER_ERROR : undefined);
        const facts = answer
          ? answerFacts(answer)
          : !message.answerId && hasResults
            ? searchFacts(message)
            : [];

        return (
          <article
            key={key}
            ref={(el) => {
              messageRefs.current[idx] = el;
            }}
            className={`scroll-mt-[calc(var(--menu-height)+2.5rem-16px)] md:scroll-mt-[calc(var(--menu-height)+4rem-16px)] ${
              idx > 0 ? "border-t border-color-2/25" : "-mt-4"
            }`}
          >
            <div className="relative grid grid-cols-[100px_1fr_auto] md:grid-cols-[120px_1fr_auto] gap-x-4 md:gap-x-6">
              <button
                type="button"
                onClick={() => toggle(key)}
                aria-expanded={isOpen}
                aria-label={`${label}: ${message.prompt}`}
                className={`peer col-span-full row-start-1 cursor-pointer ${isOpen ? "" : "row-span-2"}`}
              />
              <span className="col-start-1 row-start-1 h-8 pt-4 flex items-center pointer-events-none font-mono-regular text-xs uppercase tracking-[0.1em] text-color-2">
                {label}
              </span>
              <QuestionTitle open={isOpen} text={message.prompt} />
              <span className="col-start-3 row-start-1 h-8 pt-4 w-4 justify-self-end flex items-center justify-center pointer-events-none font-mono-regular text-xl text-color-1">
                {isOpen ? "−" : "+"}
              </span>
              <Facts open={isOpen} facts={facts} />
            </div>
            <Collapse open={isOpen}>
              <div className="pt-9 pb-10">
                {answer ? (
                  <AnswerView answer={answer} />
                ) : isWriting ? (
                  <LoadingState
                    messages={
                      job?.status === "queued" && (job.position ?? 0) > 1
                        ? [["Na", "fila,", "posição", `${job.position}...`]]
                        : answerLoadingMessages
                    }
                  />
                ) : !message.answerId && !error && hasResults ? (
                  <SearchResults message={message} />
                ) : (
                  <p className="font-regular text-sm text-color-2">
                    {error || SERVER_ERROR}
                  </p>
                )}
              </div>
            </Collapse>
          </article>
        );
      })}

      {isLoading && (
        <div
          ref={loadingRef}
          className={messages.length ? "border-t border-color-2/25" : ""}
        >
          <LoadingState messages={searchLoadingMessages} />
        </div>
      )}
    </div>
  );
};

export default Explore;
