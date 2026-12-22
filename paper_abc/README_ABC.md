# paper_abc: adaptação do paper_v1b ao ABC Cardiol

Normas lidas em 18/11/2026: https://abccardiol.org/en/publication-guidelines/ e a tabela-resumo
https://abccardiol.org/wp-content/uploads/2026/05/Summary-Table_ABC.x56014.pdf

Limites do Artigo Original: texto até 5.000 palavras (título, página de título, resumo, texto,
referências, legendas e tabelas contam), resumo estruturado de até 250 palavras, 40 referências
sugeridas, 8 tabelas, figuras e vídeos, título até 150 caracteres (PT e EN), título curto até 50.

## Como gerar
`cd paper_abc && python build_docx.py` gera em `../build_abc/` o manuscrito anônimo, o suplementar,
a página de título e a carta, confere os limites (manuscrito mais página de título) e troca
travessões, meias-riscas e aspas tipográficas por hífen e aspas retas.

## Feito neste branch
- [x] Cópia do paper_v1b, números intactos
- [x] Título em inglês sem a localização; título curto; descritores provisórios
- [x] Resumo em 5 partes, sem referências

- [x] Tabela 3 refeita (21/12/2026, decisão do Fabiano). Antes: 186 previsões contra 201, sem intervalo,
      ganho de 1,23 a 1,71 pp. Agora: as mesmas 186 (31 janelas), ganho de 1,19 a 1,55 pp com IC95% e DM;
      o intervalo do Prophet inclui zero e nenhum ganho cumpre o critério. Saíram "ten times" e
      "insensitive to history length". Fonte: `scripts/compara_historico.py`, que grava
      `results/revisao/historico_pareado.json`; `build_tables.py` lê de lá. A v1 (`paper/`) e a
      `paper_v1b/` ficam com a versão antiga. Total atual: **4.999** palavras (limite 5.000).

- [x] Uso de IA alinhado (21/12/2026, decisão do Fabiano): código nos Métodos, redação nos agradecimentos da
      página de título, as duas na carta e no formulário, com versões e revisão humana.

## Falta
- [x] Cinco cortes aprovados pelo Fabiano em 21/12: total de **4.994** palavras (limite 5.000), já
      contando o marcador [OPEN] da Introdução.
- [x] Título em português (150 caracteres, no limite), título resumido em português e descritores
      MeSH e DeCS (12/12; conferidos em 13/12: os 5 MeSH na API da NLM, D002318, D009026,
      D005544, D000069550 e D001938; os 5 DeCS na busca de decs.bvsalud.org, edição 2026, iguais)
- [x] Valor de p no resumo (12/12): bootstrap pareado de 0,171 a 0,768, da Tabela 2; os Resultados
      já citam a Tabela 2 com os p
- [x] Introdução em até 350 palavras e objetivos primário e secundário no último parágrafo (12/12)
- [x] Conclusões como seção própria, só com o que os dados sustentam (13/12): a seção já existia;
      renomeada para Conclusions, texto conferido contra os Resultados
- [x] Referências em Vancouver, sobrescrito numérico, até 6 autores e "et al." (12/12): o .docx usa
      `refs/vancouver-superscript.csl` (NLM, pai do estilo do ABC no repositório CSL); autores
      completados pelo Crossref em 7 entradas; nomes brasileiros no padrão NLM; abreviaturas NLM/ISO 4
      em `shortjournal`. Falta: li2025 (arXiv), ansari2024 (TMLR) e aksu2024 (misc), sem DOI, seguem
      com 3 autores e "et al."; conferir as abreviaturas no NLM Catalog.
- [x] 8 tabelas e figuras no corpo (12/12): 6 tabelas + Figuras 1 e 2. A Figura 4 (janela) foi ao
      suplementar como Figura S2, porque repetia a Tabela 4, que tem IC e p.
- [x] Tabelas editáveis, título acima e fonte abaixo, siglas em ordem alfabética nas notas (13/12):
      build_tables.py gera nota, siglas e fonte (SIM/DATASUS; INMET nas de temperatura); notas
      enxugadas e títulos resumidos só na página de título para caber em 5.000 palavras
- [x] Ilustração Central (obrigatória), aprovada pelo Fabiano, em `figures/ilustracao_central.png`
      (600 dpi) e `.pdf`, gerado por `build_ilustracao_central.py`; falta a aprovação dos
      coautores. Se ela conta no limite de 8 tabelas e figuras: `[NÃO VERIFICADO]`, a norma não diz.
- [x] Página de título separada e documento principal anônimo (12/12): `title_page_abc.tex` gera
      `title_page_abc.docx` com títulos, autores, afiliação, correspondência, total de palavras e
      agradecimentos; o manuscrito sai do ramo BLIND, sem autores nem agradecimentos (conferido:
      nenhum nome, CAPES, e-mail ou GitHub no texto nem nos metadados). O total de 5.000 conta
      manuscrito mais página de título: **4.990** (4.847 + 143). Para caber, palavras-chave e
      disponibilidade de dados ficaram só no manuscrito e no formulário. Falta o ORCID de Isa,
      Victor e Alexandre.
- [ ] Formulário obrigatório: direitos, conflitos, ética, uso de IA, ciência aberta, contribuições nas 7 categorias ABC.
      12/12: Declarações saíram do texto (decisão do Fabiano); rascunho dos campos em
      `formulario_abc.md`, com as contribuições a conferir com cada autor. Ética nos Métodos, IA
      na análise em Reproducibility, financiamento nos agradecimentos da página de título.
- [x] Carta de apresentação (12/12): `cover_letter_abc.tex` gera `cover_letter_abc.docx`. Números do
      resumo; por que a ABC: leitores que planejam o pico de inverno e continuidade de Sharovsky
      2002 e das Estatísticas Cardiovasculares 2020, ambos na ABC. Falta a data e o aval de todos.
- [x] Suplementar com Table S1 etc. (12/12, arquivo separado)
- [x] Checklist de relato citado no texto (13/12): RECORD, extensão do STROBE para dados de rotina,
      em `checklist_record_abc.md`, gerado como `checklist_record_abc.docx`. TRIPOD+AI ficou de fora
      (é para risco individual; aqui a previsão é de contagem populacional). Para fechar os itens, o resumo ganhou o desenho e o nome do SIM,
      os Dados dizem que nenhum registro foi excluído e os Métodos citam o RECORD. A frase da
      variância HAC foi para o suplementar e a mediana saiu, para caber.
- [x] Contagem eletrônica de palavras incluindo tudo (12/12): `python build_docx.py` conta e sai com
      erro acima do limite. Depois dos cortes aprovados e das Declarações irem ao formulário (12/12), contando título e
      autores: **4.898 palavras**, folga de 102; Introdução com 326 (limite 350).
- [x] Frase da Introdução sobre planejamento estadual (22/12), escolhida pelo Fabiano: previsão emitida em
      março cobre o pico de julho; uso possível ("could"), não uso real. Total de **4.998** palavras
      (limite 5.000), Introdução com 316 (limite 350). A versão que Isa e Victor receberam em 21/12
      ainda tem o marcador [OPEN]; os dois foram avisados da frase no grupo em 22/12 às 13:21.
- [ ] Retorno dos coautores (ORCID, contribuições, conflitos, aprovação). Isa e Victor: pacote mandado ao
      grupo Visa Papers em 21/12 às 21:42, versão do commit cfba943. Alexandre: rascunho de e-mail pronto,
      ainda não enviado.
- [ ] Submissão em https://mc04.manuscriptcentral.com/abc-scielo com ORCID vinculado

## Decisões abertas com F
- [decidido 12/12/2026] Revista: ABC Cardiol. A v1b vai agora, sem esperar a v2 de 27 UFs.
- [decidido 22/12/2026] Revista trocada para a Annals of Epidemiology, pelo acordo da CAPES: ver `paper_annals/`.
  Esta pasta fica como estava.
- Autoria e ORCID de Isa, Victor e Alexandre.

- [x] Abreviaturas dos periódicos no NLM Catalog (13/12, API do NCBI): 15 de 16 conferem; TMLR
      corrigido para Transact Mach Learn Res. Found Trends Mach Learn não está no NLM e fica na
      forma ISO 4.
