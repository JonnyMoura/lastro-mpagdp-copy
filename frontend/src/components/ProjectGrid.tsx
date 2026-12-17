import { useState } from "react";
import VideoCover from "./VideoCover";

const PER_PAGE = 8;

interface ProjectGridProps {
  title: string;
  projects: Projects;
}

const ProjectGrid: React.FC<ProjectGridProps> = ({ title, projects }) => {
  const [visible, setVisible] = useState(PER_PAGE);
  const remaining = projects.length - visible;

  return (
    <section className="border-t border-color-2/25 pt-10 pb-12 flex flex-col gap-5">
      <h2 className="font-regular text-xl md:text-2xl leading-[1.35] tracking-[-0.01em] text-color-1">
        {title}
      </h2>
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        {projects.slice(0, visible).map((project, idx) => (
          <VideoCover
            key={`${project.id}-${idx}`}
            id={String(project.id)}
            title={project.title}
            author={project.author}
            category={project.category}
            size="medium"
          />
        ))}
      </div>
      {remaining > 0 && (
        <button
          type="button"
          onClick={() => setVisible((v) => v + PER_PAGE)}
          className="group self-start flex items-center gap-3 font-mono-regular text-xs uppercase tracking-[0.08em] text-color-1 cursor-pointer"
        >
          <span className="group-hover:underline underline-offset-4">
            Mostrar mais ({remaining} restantes)
          </span>
          <span className="transition-transform duration-150 group-hover:translate-x-1">
            →
          </span>
        </button>
      )}
    </section>
  );
};

export default ProjectGrid;
