export const STATIC_PROJECTS: Record<string, Project> = {
  "191653221": {
    id: "191653221",
    title: "Chamar o vento",
    author: "Jesuína Cardoso",
    category: "Música de trabalho",
    link: "https://vimeo.com/191653221",
    date: "2016-11-15",
    direction: "Tiago Pereira",
    sound: "Telma Morna",
    production: "Sofia Matias",
    support: "",
    assistance: "",
    research: "",
    location: "numa Eira em Pindelo dos Milagres, São Pedro do Sul, Viseu",
    municipality: "São Pedro do Sul",
    district: "Viseu",
    region: "Beira Alta",
    instruments: "voz",
    keywords:
      "Rituais, Trabalho, Jesuína Cardoso, Chamar O Vento, Voz, Paisagem Sonora, Tradição Oral, Ritual, Tradicional, Tradição, Trabalho Rural, Folclore, Explicação, Narrativa, Vocal, Português, Solo, Pindelo Dos Milagres, São Pedro Do Sul, Viseu, Beira Alta, Centro",
    infoPool: "",
    created_at: "2026-05-09T19:35:55.819397",
  },
};

const mini = (id: string, title: string, author: string, category: string) =>
  ({ id, title, author, category }) as Project;

export const STATIC_SUGGESTIONS: Record<string, Suggestions> = {
  "191653221": [
    {
      description: "Gravado em São Pedro do Sul",
      projects: [
        mini(
          "1120408575",
          '"Ceifeiras de São Pedro do Sul"',
          "Sa flor",
          "Música de trabalho",
        ),
        mini(
          "360078014",
          "Fala sobre o Natal, a aldeia, o canto e a vida",
          "Isabel Sivestre",
          "História de vida",
        ),
        mini(
          "307888624",
          "Cantar os Reis",
          "Grupo de Cantares de Manhouce",
          "Música sacro-profana",
        ),
        mini(
          "401485367",
          "Sobre cantar em Manhouce",
          "Isabel Sivestre",
          "Entrevista",
        ),
      ],
    },
    {
      description: "Mais música de trabalho",
      projects: [
        mini(
          "1120549599",
          '"Tema dos Mineiros das Minas do Vale das Gatas"',
          "Álvaro Secco",
          "Música de trabalho",
        ),
        mini(
          "1028867816",
          '"O trabalho dos capachos"',
          "Alzira da Graça Pereira",
          "Música de trabalho",
        ),
        mini(
          "1011278858",
          '"Canção das vindimas"',
          "Lurdes Monteiro",
          "Música de trabalho",
        ),
        mini(
          "944085778",
          '"Não quero que vás à Monda"',
          "Joaquina Mendes Pereira",
          "Música de trabalho",
        ),
      ],
    },
  ],
};
