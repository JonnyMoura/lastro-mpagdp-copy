import { createContext, useContext, useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { isAxiosError } from "axios";

import { getAnswer, startAnswer } from "../requests/requests";

interface ChatContextType {
  messages: ChatMessage[];
  addMessage: (message: ChatMessage) => void;
  clearMessages: () => void;
  isLoading: boolean;
  setIsLoading: (loading: boolean) => void;
  answers: Record<string, AnswerJob>;
  beginAnswer: (
    question: string,
    projectId?: string,
  ) => Promise<Pick<ChatMessage, "answerId" | "answerError">>;
}

const ChatContext = createContext<ChatContextType | undefined>(undefined);

const MAX_MESSAGES = 25;
const ANSWER_POLL_MS = 3000;
const HISTORY_TURNS = 2;

const isPending = (job?: AnswerJob) =>
  job?.status === "queued" || job?.status === "running";

const errorMessage = (err: unknown) =>
  (isAxiosError(err) && err.response?.data?.message) ||
  "Não foi possível comunicar com o servidor. Tente novamente mais tarde.";

export const ChatProvider = ({ children }: { children: ReactNode }) => {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [messageCounter, setMessageCounter] = useState(0);
  // Model answers of this session, in memory only: a refresh ends the session.
  const [answers, setAnswers] = useState<Record<string, AnswerJob>>({});
  const answersRef = useRef(answers);
  const answerOrder = useRef<string[]>([]);
  answersRef.current = answers;

  const addMessage = (message: ChatMessage) => {
    setMessages((prev) => {
      const messageWithId = { ...message, id: messageCounter };
      const newMessages = [...prev, messageWithId];
      if (newMessages.length > MAX_MESSAGES) {
        return newMessages.slice(newMessages.length - MAX_MESSAGES);
      }
      return newMessages;
    });
    setMessageCounter((prev) => prev + 1);
  };

  const clearMessages = () => {
    setMessages([]);
    setMessageCounter(0);
    setAnswers({});
    answerOrder.current = [];
  };

  // Starts the model answer for a prompt. The last finished answers of the
  // session go along as history, so the conversation continues. previousIds
  // lets the backend use answers that are still being written now: it builds
  // the history again when this question's turn comes.
  const beginAnswer = async (question: string, projectId?: string) => {
    const history = answerOrder.current
      .map((id) => answersRef.current[id])
      .filter((job) => job?.status === "done" && job.result)
      .slice(-HISTORY_TURNS)
      .map((job) => ({
        question: job.question,
        answer:
          job.result!.answerText ||
          job.result!.paragraphs.map((p) => p.text).join("\n\n"),
      }));

    try {
      const job = await startAnswer({
        question,
        history,
        previousIds: answerOrder.current,
        projectId,
      });
      answerOrder.current = [...answerOrder.current, job.id];
      setAnswers((prev) => ({ ...prev, [job.id]: job }));
      return { answerId: job.id };
    } catch (err) {
      console.error(err);
      return { answerError: errorMessage(err) };
    }
  };

  const hasPending = Object.values(answers).some(isPending);

  useEffect(() => {
    if (!hasPending) return;

    const timer = setInterval(async () => {
      const pending = Object.values(answersRef.current).filter(isPending);
      const updates = await Promise.all(
        pending.map((job) =>
          getAnswer(job.id).catch((err): AnswerJob | null =>
            isAxiosError(err) && err.response?.status === 404
              ? { ...job, status: "error", error: errorMessage(err) }
              : null, // network hiccup: try again on the next tick
          ),
        ),
      );
      setAnswers((prev) => {
        const next = { ...prev };
        updates.forEach((job) => {
          if (job && next[job.id]) next[job.id] = job;
        });
        return next;
      });
    }, ANSWER_POLL_MS);

    return () => clearInterval(timer);
  }, [hasPending]);

  return (
    <ChatContext.Provider
      value={{
        messages,
        addMessage,
        clearMessages,
        isLoading,
        setIsLoading,
        answers,
        beginAnswer,
      }}
    >
      {children}
    </ChatContext.Provider>
  );
};

export const useChat = () => {
  const context = useContext(ChatContext);
  if (!context) {
    throw new Error("useChat must be used within ChatProvider");
  }
  return context;
};
