import { getRequest, postRequest } from "./setup";

export async function getProjects() {
  return await getRequest("/projects");
}

export async function getProject(id: string) {
  return await getRequest(`/projects/${id}`);
}

export async function getSuggestions(id: string) {
  return await getRequest(`/suggestions/${id}`);
}

export async function getRandomProjects(count: number) {
  return await getRequest(`/random-projects/${count}`);
}

export async function getProjectCount() {
  return await getRequest<{
    project_count: number;
    author_count?: number;
    municipality_count?: number;
  }>("/project-count");
}

export async function sendQuery(data: {
  cookieConsent: boolean;
  userIp: string;
  previousQueries: string[];
  currentPrompt: string;
  currentProjectId?: string;
}): Promise<QueryResponse> {
  return postRequest<QueryResponse>("/query", data);
}

export async function startAnswer(data: {
  question: string;
  history: { question: string; answer: string }[];
  previousIds: string[];
  projectId?: string;
}): Promise<AnswerJob> {
  return postRequest<AnswerJob>("/answers", data);
}

export async function getAnswer(id: string): Promise<AnswerJob> {
  return getRequest<AnswerJob>(`/answers/${id}`);
}
