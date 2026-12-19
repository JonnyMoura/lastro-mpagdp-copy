export const unique = (list: string[]) => [...new Set(list)];

export const padCount = (n: number) => String(n).padStart(2, "0");

export const answerPeople = (videos: AnswerVideo[]) =>
  unique(videos.map((v) => v.author).filter(Boolean));

export const answerCategories = (videos: AnswerVideo[]) =>
  Object.entries(
    videos.reduce<Record<string, number>>((acc, v) => {
      if (!v.category?.trim()) return acc; // some videos have no category
      acc[v.category] = (acc[v.category] || 0) + 1;
      return acc;
    }, {}),
  ).sort((a, b) => b[1] - a[1]);

export const answerFacts = ({ videos }: Answer): [string, string][] => [
  ["Vídeos citados", padCount(videos.length)],
  ["Vozes", padCount(answerPeople(videos).length)],
  ["Categorias do arquivo", padCount(answerCategories(videos).length)],
];
