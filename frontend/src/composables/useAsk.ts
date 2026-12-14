import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import Cookies from "js-cookie";

import { useChat } from "./useChat";
import { usePublicIP } from "./usePublicIP";
import { sendQuery } from "../requests/requests";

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
