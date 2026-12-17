import { useEffect, useState } from "react";

import PageHeader, { PAGE_SHELL } from "../components/PageHeader";
import VideoCover from "../components/VideoCover";
import { useContentReady } from "../composables/usePageTransition";
import { getProjectCount, getRandomProjects } from "../requests/requests";

const PER_PAGE = 8;

const placeAndYear = (project: Project) =>
  [project.municipality, project.date?.slice(0, 4)].filter(Boolean).join(" · ");

const Home: React.FC = () => {
  const [featured, setFeatured] = useState<Project>();
  const [archive, setArchive] = useState<Projects>([]);
  const [visible, setVisible] = useState(PER_PAGE);
  const [isLoading, setIsLoading] = useState(true);
  const [counts, setCounts] = useState<{
    project_count: number;
    author_count?: number;
    municipality_count?: number;
  }>();

  useContentReady(!isLoading);

  useEffect(() => {
    getProjectCount()
      .then((res) => setCounts(res))
      .catch((err) => console.error(err));
  }, []);

  useEffect(() => {
    Promise.all([getRandomProjects(1), getRandomProjects(96)])
      .then(([one, many]) => {
        setFeatured((one as Projects)[0]);
        setArchive(many as Projects);
      })
      .catch((err) => console.error(err))
      .finally(() => setIsLoading(false));
  }, []);

  if (isLoading) return <div />;

  const remaining = archive.length - visible;

  return (
    <div className={PAGE_SHELL}>
      <PageHeader
        label="Lastro"
        title="O motor de busca inteligente da Música Portuguesa a Gostar Dela Própria."
        facts={[
          ["Vídeos no arquivo", counts ? String(counts.project_count) : "—"],
          ["Vozes", String(counts?.author_count ?? 4617)],
          ["Concelhos", String(counts?.municipality_count ?? 368)],
        ]}
      />

      {featured && (
        <div className="pb-14">
          <VideoCover
            id={String(featured.id)}
            title={featured.title}
            author={featured.author}
            info={placeAndYear(featured)}
            category={featured.category}
            size="large"
          />
        </div>
      )}

      {archive.length > 0 && (
        <section className="border-t border-color-2/25 pt-10 pb-6 flex flex-col gap-5">
          <span className="font-mono-regular text-xs uppercase tracking-[0.1em] text-color-2">
            Explore o arquivo
          </span>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            {archive.slice(0, visible).map((project, idx) => (
              <VideoCover
                key={`${project.id}-${idx}`}
                id={String(project.id)}
                title={project.title}
                author={project.author}
                info={placeAndYear(project)}
                category={project.category}
                size="medium"
              />
            ))}
          </div>
          {remaining > 0 && (
            <button
              type="button"
              onClick={() => setVisible((v) => v + PER_PAGE)}
              className="group self-start flex items-center gap-3 pt-2 font-mono-regular text-xs uppercase tracking-[0.08em] text-color-1 cursor-pointer"
            >
              <span className="group-hover:underline underline-offset-4">
                Ver mais projetos
              </span>
              <span className="transition-transform duration-150 group-hover:translate-x-1">
                →
              </span>
            </button>
          )}
        </section>
      )}
    </div>
  );
};

export default Home;
