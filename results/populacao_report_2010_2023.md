# Denominadores populacionais da v2: UF x ano x sexo x faixa etária, 2010-2023

Gerado em 10/12/2026 no debian-f (LAB-300, passo 3 de `docs/plano_v2_escopo_ampliado.md`).

## Fonte e método

- Estimativas populacionais POPSVS do DataSUS/IBGE, FTP
  `ftp.datasus.gov.br/dissemin/publicos/IBGE/POPSVS/POPSBR10.zip` a `POPSBR23.zip`
  (arquivos datados de 07/01/2025 no FTP). Cada ZIP traz um DBF com população por
  município, sexo (1 masculino, 2 feminino) e idade simples de 0 a 79, com 80 = 80 anos ou mais.
- `scripts/v2_baixa_populacao.py` baixa cada ano, confere ANO, faixa de IDADE (0 a 80),
  SEXO e código de UF, agrega por UF (dois primeiros dígitos do código municipal), ano, sexo
  e faixa (<60, 60-79, 80+ e total), e apaga ZIP e DBF logo depois. Nada bruto fica no disco
  nem no git.
- Saída: `results/series/populacao_uf_ano_sexo_faixa_2010_2023.csv`, formato longo, colunas
  `ano, cod_uf, uf, sexo, faixa, populacao`; 3.024 linhas (27 UFs x 14 anos x 2 sexos x 4 faixas).
  O estrato "ambos os sexos" é a soma de M e F.

## Conferência

`python scripts/v2_confere_populacao.py` (e `tests/test_populacao.py`) verifica 27 UFs x 14 anos
x 2 sexos sem lacuna nem duplicata, população positiva e soma de <60, 60-79 e 80+ igual ao total
em cada UF x ano x sexo e em cada UF x ano. Resultado em 10/12/2026: aprovado (756 combinações,
4 faixas cada).

## Números de controle (Brasil)

| Ano | Total | 60-79 | 80+ | % 60-79 | % 80+ |
|---|---:|---:|---:|---:|---:|
| 2010 | 194.749.329 | 17.730.104 | 2.987.938 | 9,10 | 1,53 |
| 2015 | 202.403.642 | 21.355.687 | 3.561.931 | 10,55 | 1,76 |
| 2020 | 209.164.889 | 25.709.744 | 4.269.699 | 12,29 | 2,04 |
| 2022 | 210.862.983 | 27.424.213 | 4.440.286 | 13,01 | 2,11 |
| 2023 | 211.695.158 | 28.408.561 | 4.572.930 | 13,42 | 2,16 |

Em 2023, a menor UF é RR (695.270 habitantes, 5.571 com 80+) e a maior é SP (45.850.570). O
menor denominador do painel é 1.405 (80+, um sexo, uma UF, um ano), o que deixa a taxa por 100 mil
de 80+ nas UFs pequenas muito sensível a poucos óbitos.

## Cuidados

- O total de 2010 (194,7 milhões) fica acima do Censo 2010 (cerca de 190,8 milhões) e o de 2022
  (210,9 milhões) acima do Censo 2022 (cerca de 203,1 milhões). A POPSVS é uma estimativa própria
  e não reproduz a contagem censitária; o nível absoluto das taxas depende dessa escolha. Os números
  do Censo citados aqui não foram conferidos nesta rodada.
- Ficaram de fora: o painel de séries (UF x causa x estrato) e a validação com
  `scripts/validate_real_dataset.py`, que seguem na LAB-300.
