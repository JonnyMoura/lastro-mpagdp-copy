import type { ReactNode } from "react";
import PageHeader, { PAGE_SHELL } from "../components/PageHeader";
import { useContentReady } from "../composables/usePageTransition";
import logoSvg from "../assets/logo.svg";
import cisucSvg from "../assets/cisuc.svg";
import lastroImg from "../assets/images/lastro.jpeg";
import curaImg from "../assets/images/cura.jpg";

const LINKS: [string, string][] = [
  ["Website", "https://amusicaportuguesaagostardelapropria.org/"],
  ["Vimeo", "https://vimeo.com/mpagdp"],
  ["Facebook", "https://www.facebook.com/amusicaportuguesaagostardelapropria"],
  ["Instagram", "https://www.instagram.com/mpagdp/"],
  ["TikTok", "https://www.tiktok.com/@mpagdp.official"],
  ["Mais", "https://linktr.ee/mpagdp"],
];

const MPAGDP_LINKS: [string, string][] = [
  ["O que é a MPAGDP?", "https://vimeo.com/470587297"],
  ["Qual o papel da MPAGDP?", "https://vimeo.com/509468023"],
  ["amusicaportuguesa@gmail.com", "mailto:amusicaportuguesa@gmail.com"],
];

const CREDITS: [string, string][] = [
  ["Thomas Fresco", "https://thomasfresco.pt/"],
  ["Fábio Gouveia", "https://www.instagram.com/gouveiafab/"],
  ["João Moura", "https://www.linkedin.com/in/jo%C3%A3o-moura-7428b1291/"],
  ["Anastasia Kupchik", ""],
  ["Pedro Martins", "https://www.cisuc.uc.pt/en/people/pedro-martins"],
];

const LABEL =
  "font-mono-regular text-xs uppercase tracking-[0.1em] text-color-2";

interface BlockProps {
  image: string;
  alt: string;
  position: string;
  imageFirst?: boolean;
  children: ReactNode;
}

const Block: React.FC<BlockProps> = ({
  image,
  alt,
  position,
  imageFirst,
  children,
}) => (
  <section
    className={`flex flex-col gap-8 lg:gap-14 border-t border-color-2/25 pt-10 pb-14 ${
      imageFirst ? "lg:flex-row" : "lg:flex-row-reverse"
    }`}
  >
    <div className="flex-1 min-w-0">
      <img
        src={image}
        alt={alt}
        className="w-full aspect-video object-cover"
        style={{ objectPosition: position }}
      />
    </div>
    <div className="lg:w-[560px] lg:shrink-0 flex flex-col gap-4">
      {children}
    </div>
  </section>
);

const Lead: React.FC<{ children: ReactNode }> = ({ children }) => (
  <p className="font-regular text-xl md:text-2xl leading-[1.35] tracking-[-0.01em] text-color-1/80">
    {children}
  </p>
);

const Body: React.FC<{ children: ReactNode }> = ({ children }) => (
  <p className="font-regular text-[17px] leading-[1.6] text-color-1/70">
    {children}
  </p>
);

const CreditLink: React.FC<{ name: string; href: string }> = ({
  name,
  href,
}) =>
  href ? (
    <a
      href={href}
      target="_blank"
      className="hover:text-color-1 hover:underline underline-offset-2"
    >
      {name}
    </a>
  ) : (
    <span>{name}</span>
  );

const About: React.FC = () => {
  useContentReady(true);

  return (
    <div className={PAGE_SHELL}>
      <PageHeader
        label="Sobre"
        title="Lastro"
        aside={
          <div className="flex flex-col gap-2">
            <span className="font-mono-regular text-[11px] uppercase tracking-[0.06em] text-color-2">
              Links Externos
            </span>
            {LINKS.map(([name, href]) => (
              <a
                key={name}
                href={href}
                target="_blank"
                className="group flex items-center justify-between font-regular text-base text-color-1"
              >
                <span className="group-hover:underline underline-offset-4 decoration-1">
                  {name}
                </span>
                <span className="font-mono-regular text-[13px] text-color-2 group-hover:text-color-1">
                  ↗
                </span>
              </a>
            ))}
          </div>
        }
      />

      <Block image={lastroImg} alt="Lastro" position="50% 0%" imageFirst>
        <Lead>
          Lastro propõe uma nova forma de explorar música, tradição oral,
          memória coletiva e património humano.
        </Lead>
        <Body>
          A plataforma permite uma exploração interativa do acervo d'A Música
          Portuguesa A Gostar Dela Própria. O resultado de anos de gravações de
          música, tradição oral, gastronomia e memória colectiva alimenta um
          motor de busca capaz de compreender linguagem natural, ajudando a
          encontrar não só o que procuramos, mas também o que pode surgir
          aleatoriamente durante a procura, podendo às vezes a experiência ser
          muito normativa ou bastante disruptiva.
        </Body>
        <Body>
          O mais importante é que finalmente o projeto tem um lugar onde de
          facto se podem encontrar todos os vídeos que gravou e os que continua
          a gravar.
        </Body>
      </Block>

      <Block
        image={curaImg}
        alt="A Música Portuguesa a Gostar Dela Própria"
        position="50% 80%"
      >
        <span className={LABEL}>A Música Portuguesa a Gostar Dela Própria</span>
        <Lead>
          A música Portuguesa a gostar dela própria é fundada em 2011, por Tiago
          Pereira e Joana Barra Vaz, com o intuito de fazer convergir no mesmo
          lugar a diversidade da música portuguesa, gravando vídeos de músicos
          em lugares não convencionais por todo o país. Em Março do mesmo ano é
          fundada a Associação Cultural com o mesmo nome. O projecto tem estado
          sempre em transformação, contando com dezenas de colaboradores ao
          longo dos tempos.
        </Lead>
        <Body>
          O seu principal objectivo é o registo de práticas musicais, tradição
          oral e memória colectiva da cultura popular portuguesa, acompanhando
          as transformações de uma cultura sempre em constante movimento e
          mudança, não apenas como espectador mas de uma forma mais
          interventiva, através da produção de Documentários para televisão,
          programas de rádio, programação cultural e intervenção criativa em
          diversos territórios, mapeando práticas, fomentando oficinas de
          instrumentos tradicionais e criando pontes entre gerações, com uma
          participação activa em escolas e com jovens. A partir de 2020, a
          associação muda-se para Serpins, Lousã onde cria um espaço aberto ao
          público: “Cura” onde programa Oficinas e espectáculos, promove a
          diversidade e cria um coro para que as canções que vai gravando pelo
          país se mantenham vivas nas diversas actuações que o coro vai fazendo.
        </Body>
        <Body>
          Em 2023 estende as suas actividades a Penamacor com o projecto “Cura
          na Raia”, mais focado nas tradições musicais da Beira e no Adufe,
          promovem-se oficinas de construção deste instrumento para adultos e
          crianças e estimula-se a aprendizagem do repertório de canções locais,
          transformando-as com oficinas de escritas de canções para melodias já
          existentes, em estreita colaboração com o Agrupamento de Escolas
          Ribeiro Sanches.
        </Body>
        <Body>
          Em 2026 o projecto cria um projecto cultural em colaboração com a
          Junta de freguesia de Benfica para a criação de um cancioneiro da
          diversidade musical de Benfica, criando diversos coros e oficinas a
          partir do registo em contínuo da música diversa e multi cultural que
          se vai encontrando na Freguesia.
        </Body>
        <Body>
          Desde 2023 que o projecto colabora com investigadores académicos de
          diversas universidades Ibéricas, para desenvolver modelos de interação
          entre Inteligência Artificial e música Tradicional e é ainda parceiro
          audiovisual do Arquivo Digital do Cante, para além de projectos
          pontuais com outras associações e instituições.
        </Body>
        <ul className="mt-4 border-b border-color-2/25">
          {MPAGDP_LINKS.map(([name, href]) => (
            <li key={name} className="border-t border-color-2/25">
              <a
                href={href}
                target="_blank"
                className="group flex items-center gap-6 py-4"
              >
                <span className="flex-1 min-w-0 break-words font-regular text-xl md:text-2xl leading-[1.35] tracking-[-0.01em] text-color-1 group-hover:underline underline-offset-4 decoration-1">
                  {name}
                </span>
                <span className="font-mono-regular text-base text-color-1">
                  ↗
                </span>
              </a>
            </li>
          ))}
        </ul>
      </Block>

      <footer className="flex flex-wrap items-center gap-4 border-t border-color-2/25 pt-6">
        <a
          href="https://amusicaportuguesaagostardelapropria.org/"
          target="_blank"
        >
          <img
            src={logoSvg}
            alt="A Música Portuguesa a Gostar Dela Própria"
            className="w-10 h-10"
          />
        </a>
        <div className="flex flex-col gap-0.5 font-regular text-xs text-color-2">
          <p>2026. Todos os direitos reservados.</p>
          <p>
            Com ❤︎ por{" "}
            {CREDITS.map(([name, href], idx) => (
              <span key={name}>
                {idx > 0 && (idx === CREDITS.length - 1 ? " e " : ", ")}
                <CreditLink name={name} href={href} />
              </span>
            ))}
            .
          </p>
        </div>
        <a
          href="https://www.cisuc.uc.pt/"
          target="_blank"
          className="sm:ml-auto"
        >
          <img src={cisucSvg} alt="CISUC" className="h-6 w-auto" />
        </a>
      </footer>
    </div>
  );
};

export default About;
