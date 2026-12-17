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
  answer?: Answer;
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
}

interface Answer {
  question: string;
  paragraphs: string[];
  videos: AnswerVideo[];
  followUps: string[];
}
