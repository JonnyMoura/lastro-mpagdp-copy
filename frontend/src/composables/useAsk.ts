import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import Cookies from "js-cookie";

import { useChat } from "./useChat";
import { usePublicIP } from "./usePublicIP";
import { sendQuery } from "../requests/requests";
import { PERGUNTA, PLACEHOLDER_SEARCH } from "../data/pergunta";

export function useAsk() {
  const navigate = useNavigate();
  const { messages, addMessage, isLoading, setIsLoading } = useChat();
  const [cookieAccepted, setCookieAccepted] = useState(false);
  const ip = usePublicIP(cookieAccepted);

  useEffect(() => {
    setCookieAccepted(Cookies.get("lastro-userDataConsent") === "true");
  }, []);

  const ask = async (prompt: string, projectId?: string) => {
    const text = prompt.trim();
    if (!text || !ip || isLoading) return;

    navigate("/explorar");

    if (PLACEHOLDER_SEARCH) {
      addMessage({ prompt: text, answer: PERGUNTA });
      return;
    }

    setIsLoading(true);

    try {
      const response = await sendQuery({
        cookieConsent: cookieAccepted,
        userIp: ip,
        previousQueries: messages
          .slice(-1)
          .map((msg) => msg.queries?.[0] || ""),
        currentPrompt: text,
        currentProjectId: projectId,
      });
      addMessage({
        prompt: text,
        queries: response.queries,
        descriptions: response.descriptions,
        results: response.results,
        contextProject: response.contextProject,
      });
    } catch (err) {
      console.error(err);
      addMessage({ prompt: text });
    } finally {
      setIsLoading(false);
    }
  };

  return { ask, canAsk: !!ip && !isLoading };
}
