interface Project {
  id: string;
  title: string;
  author: string;
  category: string;
  link: string;
  date: string;
  direction: string;
  sound: string;
  production: string;
  support: string;
  assistance: string;
  research: string;
  location: string;
  instruments: string;
  keywords: string;
  infoPool: string;
  created_at: string;
  municipality?: string;
  district?: string;
  region?: string;
}

type Projects = Project[];

interface Suggestion {
  description: string;
  projects: Project[];
}

type Suggestions = Suggestion[];

interface CookiePopupProps {
  onAccept?: () => void;
}

interface ContextProject {
  title: string;
  author: string;
  id: string;
}

interface ChatMessage {
  id?: number; // Unique sequential ID for each message
  prompt: string;
  queries?: string[];
  descriptions?: string[];
  results?: Projects[];
  contextProject?: ContextProject;
  answerId?: string; // background model answer started with this prompt
  answerError?: string;
}

interface QueryResponse {
  queries: string[];
  descriptions: string[];
  results: Projects[];
  contextProject?: ContextProject;
}

interface AnswerVideo {
  id: string;
  title: string;
  author: string;
  category: string;
  info: string;
  label?: string;
  categories?: string[];
  places?: string[];
  link?: string;
  embedUrl?: string;
  citedAs?: string;
}

interface AnswerLink {
  start: number;
  end: number;
  videoId: string;
}

interface AnswerParagraph {
  text: string;
  links: AnswerLink[];
}

interface Answer {
  question: string;
  paragraphs: AnswerParagraph[];
  videos: AnswerVideo[];
  followUps: string[];
  answerText?: string;
}

type AnswerStatus = "queued" | "running" | "done" | "error";

interface AnswerJob {
  id: string;
  question: string;
  status: AnswerStatus;
  position?: number;
  elapsedSeconds?: number;
  historyTurns?: number;
  result?: Answer;
  error?: string;
}
