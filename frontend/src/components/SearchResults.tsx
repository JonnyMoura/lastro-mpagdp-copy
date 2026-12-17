import { Link } from "react-router-dom";
import ProjectGrid from "./ProjectGrid";
import { resultGroups } from "../data/questionFacts";

interface SearchResultsProps {
  message: ChatMessage;
}

const SearchResults: React.FC<SearchResultsProps> = ({ message }) => (
  <>
    {message.contextProject && (
      <p className="pb-9 font-regular text-base md:text-lg leading-[1.4] text-color-2">
        A partir de{" "}
        <Link
          to={`/projetos/${message.contextProject.id}`}
          className="text-color-1 hover:underline underline-offset-4 decoration-1"
        >
          {message.contextProject.title} · {message.contextProject.author}
        </Link>
      </p>
    )}
    {resultGroups(message).map((group, idx) => (
      <ProjectGrid key={idx} title={group.title} projects={group.projects} />
    ))}
  </>
);

export default SearchResults;
