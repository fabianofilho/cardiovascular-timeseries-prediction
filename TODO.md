# TODO: proximas iteracoes

Ordenado por impacto esperado. A ordem abaixo mudou depois da rodada de 17/08/2026:
com incerteza medida, a diferenca entre familias de modelo ficou em 0,13 pp, enquanto
estender a serie valeu de 1,2 a 1,7 pp nas mesmas datas de teste. **O que move o erro e
o dado, nao a arquitetura.** As prioridades refletem isso.

---

## v2: escopo ampliado (desde 24/10/2026)

**IJF-D-26-01619: desk reject em 24/10/2026**, no dia da submissão, por marcas de texto de
agente e contribuição insuficiente. A v1 fica na tag `ijf-v1-2026-10-24`. Plano, barra de
contribuição e passos em `docs/plano_v2_escopo_ampliado.md`. LAB-126 (conformal) entra na
v2 como desfecho principal; LAB-127 perde o sentido.

- [x] Avisar Isa e Victor da rejeição e do plano (Visa Papers, 24/10); Alexandre na quarta 28/10
- [x] SIM 2010-2023 das 27 UFs baixado (PR #41, 378/378)
- [x] Revista da v1b: **ABC Cardiol** (decisão do Fabiano, 12/12/2026). A v1b segue em paralelo
      à v2, que terá de citá-la e se diferenciar dela. Trabalho no PR #44 (branch `abc-cardiol`).
- [ ] paper_v1b no ABC Cardiol: fechar a lista "Falta" de `paper_abc/README_ABC.md` (branch
      `abc-cardiol`), mandar aos coautores em .docx e submeter
- [x] Interlocutor da vigilância: **SES-SP** (decisão do Fabiano, 12/12/2026). Contato mais próximo
      do grupo e retorno mais rápido. Custo declarado: a validação vale com mais força para SP,
      e o painel cobre as 27 UFs; dizer isso nas Limitações.
- [ ] Identificar a pessoa na SES-SP (vigilância de óbitos/DCNT) e fazer o primeiro contato
- [x] Denominadores por UF, ano, sexo e idade (PR #45, POPSVS 2010-2023)
- [x] Fonte do denominador: **POPSVS** (decisão do Fabiano, 11/12/2026). Já baixada e conferida,
      padrão do DataSUS. A POPSVS fica acima dos Censos (194,7 mi em 2010 e 210,9 mi em 2022,
      contra cerca de 190,8 e 203,1 mi, valores do Censo não conferidos): declarar nas Limitações
      que o nível absoluto das taxas depende dessa escolha. Censo fica fora, nem como sensibilidade.
- [ ] Painel de séries (UF x causa x estrato) com a taxa por 100 mil (LAB-300, passo 3)

## Submissao ao IJF (v1, estado em 24/10/2026: desk reject)

Feito:
- [x] Dados do autor, resumo de 150 palavras, versao duplo-cega + title page (PRs #4 a #19)
- [x] Branch conferencia-regeneracao da Isa (TabPFN com teste pareado) (PR #20)
- [x] CRediT da Isa e sugestoes de estilo de 06/10 (PR #24)
- [x] docx: versao cega, secoes, Delta, tabelas agrupadas, sem quebras forcadas e com as
      citacoes das tabelas (PRs #21, #22, #25). A Isa apontou a quebra em 07/10
- [x] Nota da Tabela 5 e Discussao 4.4 alinhadas ao resultado da temperatura (PR #26)
- [x] Victor Hugo Ovani Marchetti como autor, CRediT proposto (PR #27)
- [x] Revisao da Isa de 07/10 portada, 12 paragrafos (PR #28); nao entraram: resumo de 201
      palavras, "pre-registered", grafia americana, travessoes e trocas que mudavam o sentido
- [x] Pacote `submissao_IJF_2026-10-09` no Drive; rascunho do email ao Alexandre atualizado

Proximos passos:
- [x] Mandar no grupo o resumo da rodada e o docx de 09/10
- [x] Victor confirmou nome e CRediT no grupo em 19/10 (Investigation, Validation, Writing - review); o texto ja estava assim
- [x] Isa aprovou a versao de 13/10 (grupo, 14/10)
- [x] Revisores Bastos e Queiroz sem coautoria com os autores no OpenAlex (PR #34)
- [x] Email ao Alexandre enviado em 14/10 (versão de 13/10, combo com DFP e OPT); aguardando aprovação dele e o CRediT
- [x] Aprovacao dos quatro autores (Alexandre ao vivo em 21/10); pacote final de 23/10 (PR #36:
      highlights e o "dez vezes" do resumo restrito aos tres modelos lideres), grupo avisado
- [x] SUBMETIDO em 24/10/2026, 07:32, pelo portal submit.elsevier.com (Full Length Article,
      versao de 23/10, commit fec8579). Acesso aberto sem custo pelo acordo CAPES-Elsevier.
      Manuscrito IJF-D-26-01619
- [ ] Entrar na conta do periodico depois do email de confirmacao e acompanhar
- [ ] Resposta aos revisores: conformal (LAB-126) e taxa em vez de contagem (LAB-127)
- Conformal fica para a resposta aos revisores (decisao de 29/09, LAB-126)

Regra que ficou: numeros do XGBoost so reproduzem na maquina Windows (`n_jobs=1` nao basta
entre CPUs). Qualquer regeneracao que envolva XGBoost roda la, com controle contra a Tabela 1.

---

## Concluido

### ~~Prioridade 1: ampliar a serie temporal~~ (feito no PR #2, 17/08/2026)

- [x] Extrair SIM/DataSUS para SP, 2010-2018, e concatenar com 2019-2023
  - 168 meses, 4.317.224 registros brutos, 1.217.427 obitos CV
  - Validador 9/9 em `results/data_reality_report_2010_2023.json`
  - Reconciliacao com a rodada anterior: os 36 meses de 2021-2023 batem com divergencia 0,000%
- [x] Re-rodar o benchmark base na serie estendida
  - 103 janelas x 6 = 618 previsoes por modelo, min_train=60
  - Registrado em `docs/experiments/benchmark_2010_2023_baseline.md`
  - Resultado: os IC cairam de 2,45 para 1,07 pp de largura, e o ranking do top-3 **inverteu**,
    confirmando que a ordem anterior era ruido
- [x] Serie agregada versionada em `results/series/` (sem microdado)

### ~~Prioridade 2: temperatura como variavel exogena~~ (feito no PR #2, 17/08/2026)

- [x] Baixar temperatura mensal para SP via INMET (`scripts/fetch_temperature_inmet.py`)
  - Estacao A701 (Mirante de Santana), tmin e tmed, 168 meses sem buraco
  - ERA5 nao foi necessario
- [x] Suporte a exogenas em `run_benchmark.py` (`--exog-csv`, `--exog-cols`, `--exog-policy`)
  - Tres politicas: `climatology` (anti-vazamento, usada na comparacao), `lag12`, `observed`
    (vazamento deliberado e rotulado, cenario-teto)
- [x] `XGBoostForecaster` e `CatBoostForecaster` em `src/cv_timeseries/models.py`
- [x] Benchmark comparativo boosting com temperatura vs. top-3
  - Registrado em `docs/experiments/benchmark_boosting_temperatura.md`
  - **Hipotese refutada**: boosting com temperatura (6,33 a 6,55) nao chega perto do top-3 (4,7 a 4,8).
    Sem exogena o boosting e pior com DM < 0,05 em 6 de 6 horizontes
  - Temperatura reduz o erro dos 3 modelos que a recebem (0,14 a 0,38 pp, IC excluem zero), mas
    **abaixo do criterio pre-declarado** (DM em 3 ou mais de 6 horizontes). Nao confirmado
  - O cenario-teto adiciona so 0,03 pp sobre a climatologia: o conteudo preditivo da temperatura
    mensal e a climatologia

### ~~Corrigir README e paper~~ (LAB-64, feito em 17/08/2026)

- [x] README e `paper.md` reescritos com a redacao que os dados sustentam, sem eleicao de vencedor

---

## Prioridade 1: modelar taxa em vez de contagem

**Por que primeiro:** a serie e de contagens absolutas, entao parte da tendencia que o historico
longo captura e crescimento e envelhecimento populacional, nao mudanca epidemiologica. Os obitos
anuais subiram de 79.933 (2010) para 95.538 (2023), e nada no desenho atual separa demografia de
risco. Este e o limite explicito registrado em `docs/experiments/benchmark_window_sensitivity.md`.

- [ ] Obter populacao residente de SP por ano (IBGE, estimativas intercensitarias 2010-2023)
- [ ] Converter a serie para taxa por 100.000 habitantes, mantendo a serie de contagem ao lado
- [ ] Re-rodar o benchmark nas duas escalas e comparar
  - Hipotese: a vantagem do historico longo cai, porque parte dela era demografia
- [ ] Registrar em `docs/experiments/benchmark_taxa_vs_contagem.md`

---

## Prioridade 2: estratificacao por faixa etaria

**Por que:** adultos 40-59, idosos 60-79 e muito idosos 80+ tem padroes de mortalidade
cardiovascular diferentes. Um modelo por estrato com ensemble final e mais util clinicamente
que o agregado estadual. Tambem e o cenario que testa a vantagem real do TimesFM, ja que cada
estrato tem serie mais curta que o agregado.

- [ ] Extrair campo idade do SIM (`IDADE` ou `IDADEanos` no DBC)
  - Faixas: 0-39, 40-59, 60-79, 80+
- [ ] Rodar benchmark por faixa, com incerteza, mesmos criterios pre-declarados
- [ ] Comparar sazonalidade entre faixas (grafico sobreposto)
- [ ] Ensemble por media ponderada pela proporcao de obitos de cada faixa

---

## Prioridade 3: granularidade semanal

**Por que:** e a condicao sob a qual a temperatura pode passar do criterio de confirmacao.
No mensal, o conteudo preditivo dela e a climatologia, porque ondas de frio duram dias e somem
na media do mes. No dengue, a migracao mensal para semanal reduziu o sMAPE de 78% para 33%.

**Risco:** o SIM libera dados com atraso; semanas recentes podem estar incompletas.

- [ ] Agregacao semanal em `scripts/extract_sim_real.py` (`--freq W`), usando `DTOBITO` (resolucao diaria)
- [ ] Ajustar lags do boosting (52 semanas em vez de 12 meses) e o contexto do TimesFM
- [ ] Temperatura semanal do INMET, com as mesmas tres politicas de exogena
- [ ] Comparar sMAPE semanal vs. mensal nas mesmas janelas, e reavaliar o criterio de confirmacao

---

## Prioridade 4: fine-tuning do TimesFM

**Por que:** o pre-requisito de serie esta cumprido (168 meses). Mas a expectativa mudou: o
zero-shot **empata** com os classicos no historico longo, entao o ganho a buscar nao e superar
o SARIMA no agregado, e sim ampliar a vantagem que ele ja tem no regime de historico curto.

**Bloqueado:** requer GPU com ~8GB VRAM, indisponivel na maquina atual.

- [ ] Avaliar disponibilidade de GPU no laboratorio
- [ ] Implementar `TimesFMFineTunedForecaster` em `src/cv_timeseries/models.py`
  - Fine-tuning apenas com as janelas de treino do rolling origin, sem vazar futuro
- [ ] Comparar zero-shot vs. fine-tuned nas mesmas janelas, com IC
- [ ] Testar tambem no regime de janela deslizante de 60 meses, que e onde o modelo se destaca
- [ ] Documentar em `docs/experiments/timesfm_finetune.md`

---

## Prioridade 5: estratificacao por subcategoria CID-10

**Por que:** IAM, AVC e insuficiencia cardiaca tem drivers distintos. IAM tem pico mais abrupto
no frio; AVC hemorragico e isquemico diferem. Util para planejar UTI coronariana vs. leitos de AVC.

- [ ] Usar o mapeamento em `docs/cid10_cardiovascular_ranges.csv`
- [ ] Series para IAM (I21-I22), AVC (I60-I64), IC (I50), outras (resto de I00-I99)
- [ ] Rodar SARIMA por subcategoria (mais barato que o benchmark completo)
- [ ] Documentar perfis sazonais distintos

---

## Prioridade 6: granularidade espacial

**Por que:** a agregacao estadual esconde heterogeneidade entre municipios e DRS. Junto com a
Prioridade 2, e o cenario onde a robustez do foundation model a historico curto seria testada
em escala, com centenas de series curtas em vez de uma longa.

- [ ] Serie por DRS (17 regionais) e depois por municipio para os maiores
- [ ] Benchmark com incerteza, comparando TimesFM zero-shot contra SARIMA por unidade
- [ ] Verificar se a vantagem do TimesFM cresce conforme a serie por unidade encurta

---

## Infraestrutura e qualidade

- [x] Suite de testes cobrindo os cinco modulos de `src/cv_timeseries`: 117 testes,
      `make test`. Validada por mutacao modulo a modulo, nao so por passar

- [x] XGBoost e CatBoost em `requirements-optional.txt`
- [x] Guarda em `lag12` para horizonte maior que 12 (falha explicita em vez de KeyError cru)
- [x] `run_uncertainty.py` deixou de depender da ordem dos modelos nos IC por horizonte
- [x] Aposentar os geradores legados de figura: `generate_paper_figures.py` e
      `generate_figures_2010_2023.py` sairam de `scripts/` para `images/legacy/`, ao lado das
      figuras que produzem. Ficam versionados porque o registro do defeito cita
      `generate_paper_figures.py:88-116` como evidencia; a numeracao de linha foi preservada
      para a citacao continuar valida. Sao a unica coisa no repo que ainda pede `matplotlib`,
      que por isso segue fora do `requirements.txt` do pipeline
- [ ] Alvos no Makefile para as rodadas novas: `benchmark-2010-2023`, `benchmark-exog`, `uncertainty`
- [ ] Template padrao de registro de experimento em `docs/experiments/`
- [x] Testes automatizados para `build_exog_frames`: 18 testes em `tests/test_exog.py`, com a
      invariante anti-vazamento exercitada nas 103 janelas do desenho real. A funcao saiu de
      `scripts/run_benchmark.py` para `src/cv_timeseries/exog.py` para o teste rodar sem
      statsmodels, prophet nem timesfm. Suite validada por mutacao: quebrar a truncagem da
      climatologia ou remover a guarda do lag12 faz a suite falhar
- [x] Testes de `rolling_origin_splits` e das metricas: 28 testes em `tests/test_evaluate.py`,
      incluindo a invariante de que expanding e deslizante produzem AS MESMAS origens, que e
      pre-requisito do experimento de sensibilidade de janela. Suite total: 46 testes
- [x] Testes do bootstrap por bloco e do Diebold-Mariano: 20 testes em
      `tests/test_uncertainty.py`. As funcoes sairam de `scripts/run_uncertainty.py` para
      `src/cv_timeseries/uncertainty.py`, e o refactor foi provado neutro comparando 4.856
      celulas das quatro rodadas de incerteza contra os CSVs publicados: divergencia 0,00.
      Suite total: 66 testes
- [x] Testes de `load_and_aggregate_series`: 17 testes em `tests/test_data.py`, cobrindo
      agregacao, ordenacao, frequencia, as quatro validacoes de entrada, e a leitura da
      serie real do manuscrito. Suite total: 83 testes, todo o pipeline coberto
- [x] **Buraco de mes vira zero**: resolvido pelo lado do validador, opcao (b).
      `checa_serie_agregada` em `data.py` reprova serie com periodo zerado ou ausente e
      NOMEIA os periodos culpados; `validate_real_dataset.py` passa a rodar as duas
      checagens e sai com codigo 1. As checagens antigas (numero de pontos, soma maior
      que zero) passavam nos dois casos, o que foi medido antes de mudar. O
      comportamento de `load_and_aggregate_series` continua o mesmo de proposito: quem
      barra agora e o validador, que roda antes do benchmark
- [ ] `scripts/plot_stratified_results.py` para figuras por estrato
- [x] Decidir o destino das figuras antigas `fig1_time_series.png` e `fig7_seasonal_profile.png`,
      que contem 24 meses sintetizados: movidas para `images/legacy/`, com README explicando o
      defeito e dizendo para nao reutilizar. Ficam versionadas porque os documentos historicos
      apontam para elas
