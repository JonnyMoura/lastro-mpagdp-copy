import { useEffect, useState } from "react";
import { useVimeoThumb } from "./useVimeoThumb";

interface VimeoMeta {
  thumb: string;
  duration: string | null;
}

const cache = new Map<string, VimeoMeta>();

function formatDuration(seconds: number): string {
  const s = Math.round(seconds);
  const h = Math.floor(s / 3600);
  const m = String(Math.floor((s % 3600) / 60)).padStart(2, "0");
  const sec = String(s % 60).padStart(2, "0");
  return h ? `${h}:${m}:${sec}` : `${m}:${sec}`;
}

export function useVimeoMeta(videoId: string): VimeoMeta {
  const fallback = useVimeoThumb(videoId);
  const [meta, setMeta] = useState<VimeoMeta>(
    () => cache.get(videoId) ?? { thumb: fallback, duration: null },
  );

  useEffect(() => {
    const cached = cache.get(videoId);
    if (cached) {
      setMeta(cached);
      return;
    }

    let active = true;
    fetch(
      `https://vimeo.com/api/oembed.json?url=https://vimeo.com/${videoId}&width=1280`,
    )
      .then((res) => (res.ok ? res.json() : Promise.reject(res.status)))
      .then((data) => {
        const result = {
          thumb: data.thumbnail_url || fallback,
          duration: data.duration ? formatDuration(data.duration) : null,
        };
        cache.set(videoId, result);
        if (active) setMeta(result);
      })
      .catch(() => {});

    return () => {
      active = false;
    };
  }, [videoId, fallback]);

  return meta;
}
