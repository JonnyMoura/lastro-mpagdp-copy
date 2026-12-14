import { useState } from "react";
import { Link } from "react-router-dom";
import { useVimeoMeta } from "../composables/useVimeoMeta";
import { categoryColor } from "../data/categories";

interface VideoCoverProps {
  id: string;
  title: string;
  author?: string;
  info?: string;
  category?: string;
  size: "large" | "medium" | "slim";
}

const VideoCover: React.FC<VideoCoverProps> = ({
  id,
  title,
  author,
  info,
  category,
  size,
}) => {
  const { thumb, duration } = useVimeoMeta(id);
  const [imageFailed, setImageFailed] = useState(false);
  const color = categoryColor(category);
  const large = size === "large";
  const byline = [author, info].filter(Boolean).join(" · ");

  return (
    <Link
      to={`/projetos/${id}`}
      aria-label={title}
      className={`group relative block w-full overflow-hidden ${
        size === "slim" ? "aspect-video sm:aspect-[3/1]" : "aspect-video"
      } ${large ? "border-b-8" : "border-b-[5px]"}`}
      style={{ borderBottomColor: color }}
    >
      {imageFailed ? (
        <div className="absolute inset-0" style={{ backgroundColor: color }} />
      ) : (
        <img
          src={thumb}
          alt=""
          loading="lazy"
          onError={() => setImageFailed(true)}
          className="absolute inset-0 w-full h-full object-cover transition-transform duration-300 group-hover:scale-[1.03]"
        />
      )}
      <div className="absolute inset-0 bg-gradient-to-b from-transparent from-30% to-[#050505]/90" />

      <div
        className={`relative h-full flex flex-col justify-between ${
          large
            ? "px-4 pt-4 pb-5 md:px-6 md:pt-5 md:pb-6"
            : "px-3 py-3 md:px-4 md:py-3.5"
        }`}
      >
        <div className="flex justify-end">
          {duration && (
            <span
              className={`font-mono-regular text-color-1 ${large ? "text-[13px]" : "text-[11px]"}`}
            >
              {duration}
            </span>
          )}
        </div>

        <div className={`flex flex-col ${large ? "gap-2" : "gap-1"}`}>
          {category && (
            <span
              className={`font-mono-regular uppercase tracking-[0.08em] ${large ? "text-[11px]" : "text-[10px]"}`}
              style={{ color }}
            >
              {category}
            </span>
          )}
          <span
            className={`font-bold text-color-1 leading-[1.08] group-hover:underline underline-offset-4 decoration-1 ${
              large
                ? "text-2xl md:text-[34px] tracking-[-0.025em]"
                : "text-base md:text-lg tracking-[-0.01em]"
            }`}
          >
            {title || "Sem título registado"}
          </span>
          {byline && (
            <span
              className={`font-regular text-color-1/80 line-clamp-1 md:line-clamp-none ${large ? "text-xs md:text-sm" : "text-xs"}`}
            >
              {byline}
            </span>
          )}
          {large && (
            <span className="hidden md:block font-mono-regular text-[10px] text-color-2">
              vimeo.com/{id} ↗
            </span>
          )}
        </div>
      </div>
    </Link>
  );
};

export default VideoCover;
