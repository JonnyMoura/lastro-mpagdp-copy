const PALETTE = [
  "#B7E03C",
  "#6F8BFF",
  "#E6E1D8",
  "#F5D2A8",
  "#C9955A",
  "#8FC7AE",
  "#B08CFF",
  "#FF8A5C",
  "#FF6B6B",
  "#FFD166",
  "#4ECDC4",
  "#F78FB3",
  "#7BDFF2",
  "#C3F584",
  "#FFB4A2",
  "#A0C4FF",
  "#E9C46A",
  "#90E0EF",
  "#D4A5FF",
  "#F4A261",
];

const sessionPalette = [...PALETTE].sort(() => Math.random() - 0.5);
const sessionColors = new Map<string, string>();

export function categoryColor(name?: string): string {
  const key = name?.trim();
  if (!key) return "#9A9A9A";

  if (!sessionColors.has(key)) {
    sessionColors.set(
      key,
      sessionPalette[sessionColors.size % sessionPalette.length],
    );
  }

  return sessionColors.get(key)!;
}
