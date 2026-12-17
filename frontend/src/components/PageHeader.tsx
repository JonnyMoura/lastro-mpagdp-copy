import type { ReactNode } from "react";

export const PAGE_SHELL =
  "max-w-[1440px] mx-auto px-[var(--grid-x-padding-mobile)] md:px-[var(--grid-x-padding-desktop)] pt-[calc(var(--menu-height)+2.5rem)] md:pt-[calc(var(--menu-height)+4rem)] pb-[calc(var(--menu-height)+2.5rem)]";

interface PageHeaderProps {
  label?: ReactNode;
  title: ReactNode;
  subtitle?: ReactNode;
  facts?: [string, ReactNode][];
  aside?: ReactNode;
}

const PageHeader: React.FC<PageHeaderProps> = ({
  label,
  title,
  subtitle,
  facts,
  aside,
}) => {
  return (
    <header className="flex flex-col lg:flex-row lg:items-start gap-8 lg:gap-12 pb-9">
      <div className="flex-1 min-w-0 flex flex-col gap-4">
        {label && (
          <div className="font-mono-regular text-xs uppercase tracking-[0.1em] text-color-2">
            {label}
          </div>
        )}
        <h1 className="font-bold text-[2.5rem] md:text-6xl xl:text-[76px] leading-[0.94] tracking-[-0.045em] text-color-1 break-words">
          {title}
        </h1>
        {subtitle && (
          <div className="font-regular text-base md:text-lg leading-[1.4]">
            {subtitle}
          </div>
        )}
      </div>

      {facts && facts.length > 0 && (
        <dl className="flex flex-wrap lg:flex-col gap-x-6 gap-y-3 lg:gap-3.5 lg:w-[260px] lg:shrink-0 lg:pl-6 lg:border-l border-color-2/25">
          {facts.map(([factLabel, value]) => (
            <div key={factLabel} className="flex flex-col gap-1">
              <dt className="font-mono-regular text-[11px] uppercase tracking-[0.06em] text-color-2">
                {factLabel}
              </dt>
              <dd className="font-regular text-base leading-[1.4] text-color-1">
                {value}
              </dd>
            </div>
          ))}
        </dl>
      )}

      {aside && (
        <div className="lg:w-[260px] lg:shrink-0 lg:pl-6 lg:border-l border-color-2/25">
          {aside}
        </div>
      )}
    </header>
  );
};

export default PageHeader;
