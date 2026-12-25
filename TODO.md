# TODO, Predicao Cardiovascular SP

Previsão de mortalidade cardiovascular (SIM/DataSUS, CID I). A v1 (SP, 168 meses) levou desk reject do IJF em 24/10/2026; a v2 amplia o escopo para as 27 UFs (plano em `docs/plano_v2_escopo_ampliado.md`). A v1b segue em paralelo para a Annals of Epidemiology. Regra que ficou da rodada de 17/08/2026: o que move o erro é o dado, não a arquitetura.

---

## STATUS ATUAL DO ROADMAP

### Concluido e deployado
- [x] **Plano da v2 após o desk reject do IJF** (PR #40, commit `1f335e1`). A v1 fica na tag `ijf-v1-2026-10-24`. LAB-126 (conformal) entra na v2 como desfecho principal; LAB-127 perde o sentido.
- [x] **Avisar Isa e Victor da rejeição e do plano** (Visa Papers, 24/10); Alexandre na quarta 28/10 (sem commit).
- [x] **SIM 2010-2023 das 27 UFs baixado** (PR #41, 378/378, commit `d8b343e`).
- [x] **Denominadores por UF, ano, sexo e idade** (PR #45, POPSVS 2010-2023, commit `9156590`).
- [x] **Fonte do denominador: POPSVS** (decisão do Fabiano, 11/12/2026; PR #46, commit `cc36fcd`). Já baixada e conferida, padrão do DataSUS. A POPSVS fica acima dos Censos (194,7 mi em 2010 e 210,9 mi em 2022, contra cerca de 190,8 e 203,1 mi, valores do Censo não conferidos): declarar nas Limitações que o nível absoluto das taxas depende dessa escolha. Censo fica fora, nem como sensibilidade.
- [x] **Revista da v1b: ABC Cardiol** (decisão do Fabiano, 12/12/2026; PR #47, commit `1f8235d`). A v1b segue em paralelo à v2, que terá de citá-la e se diferenciar dela. Trabalho no PR #44 (branch `abc-cardiol`).
- [x] **Interlocutor da vigilância: SES-SP** (decisão do Fabiano, 12/12/2026; PR #47, commit `1f8235d`). Contato mais próximo do grupo e retorno mais rápido. Custo declarado: a validação vale com mais força para SP, e o painel cobre as 27 UFs; dizer isso nas Limitações.
- [x] **docx da v1b para coautores** (pandoc, citeproc, figuras PNG; PR #43, commit `df31dcb`).
- [x] **Rodada de 17/08/2026: série SP 2010-2023, temperatura exógena e README** (detalhe no HISTORICO). Série real de 168 meses `ec79172`; benchmark com incerteza e temperatura sem vazamento `1a54818`; temperatura INMET `0fa3db9`; exógenas com políticas anti-vazamento `ffc4574`; README e paper reescritos (LAB-64) `2d6feb1`.

### EM PROGRESSO (parado aqui, para retomar)
- [ ] **Artigo da v1b na Annals of Epidemiology** (`paper_annals/`, branch `abc-cardiol`, PR #44). Decisão do Fabiano em 22/12/2026, pelo acordo CAPES-Elsevier; substitui o ABC Cardiol, que fica em `paper_abc/`. Enviado a Isa, Victor e Alexandre em 22/12/2026. Faltam ORCID, contribuições, conflitos e aprovação dos três; cobrar em 05/01/2027. Com os três ok: push, merge do PR #44 (com ok do Fabiano) e submissão por ele.
  - **Como retomar:** na raiz do repositório, `git switch abc-cardiol && sed -n 1,80p paper_annals/README.md`

### PROXIMOS PASSOS NA ORDEM
- [ ] **Identificar a pessoa na SES-SP** (vigilância de óbitos/DCNT) e fazer o primeiro contato. Fonte: `docs/plano_v2_escopo_ampliado.md` e decisão de 12/12/2026.
- [ ] **Painel de séries (UF x causa x estrato) com a taxa por 100 mil** (LAB-300, passo 3). Os denominadores já existem (PR #45).
- [ ] **Conferir se as antigas prioridades 1 (taxa em vez de contagem) e 2 (faixa etária) foram absorvidas pela v2** (inferido do PR #45, não verificado). Se sim, marcar no HISTORICO; se não, trazê-las de volta para esta lista. Texto original no HISTORICO.

Ideias sem prioridade (granularidade semanal, fine-tuning do TimesFM, subcategorias CID-10, granularidade espacial) estão no `BACKLOG.md`.

---

## INFRA

Regra que ficou: números do XGBoost só reproduzem na máquina Windows (`n_jobs=1` não basta entre CPUs). Qualquer regeneração que envolva XGBoost roda lá, com controle contra a Tabela 1 (`docs/xgboost_reprodutibilidade.md`).

Testes: `make test` (alvo do Makefile; exige `.venv`, criado por `make setup-full`).

Texto original da seção "Infraestrutura e qualidade":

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

## HISTORICO

Nada foi apagado do TODO anterior. Reestruturado em 15/12/2026 no formato da /stop.

### Cabeçalho do TODO anterior
Ordenado por impacto esperado. A ordem abaixo mudou depois da rodada de 17/08/2026:
com incerteza medida, a diferenca entre familias de modelo ficou em 0,13 pp, enquanto
estender a serie valeu de 1,2 a 1,7 pp nas mesmas datas de teste. **O que move o erro e
o dado, nao a arquitetura.** As prioridades refletem isso.

### Submissao ao IJF (v1, estado em 24/10/2026: desk reject)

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

Os dois itens abertos desta seção ("Entrar na conta do periódico..." e "Resposta aos revisores...") ficaram obsoletos com o desk reject de 24/10/2026 (IJF-D-26-01619), registrado na seção v2 do TODO anterior (hoje em Concluido). Fechados em 15/12/2026.

### Prioridade 1: modelar taxa em vez de contagem

**Por que primeiro:** a serie e de contagens absolutas, entao parte da tendencia que o historico
longo captura e crescimento e envelhecimento populacional, nao mudanca epidemiologica. Os obitos
anuais subiram de 79.933 (2010) para 95.538 (2023), e nada no desenho atual separa demografia de
risco. Este e o limite explicito registrado em `docs/experiments/benchmark_window_sensitivity.md`.

- [ ] Obter populacao residente de SP por ano (IBGE, estimativas intercensitarias 2010-2023)
- [ ] Converter a serie para taxa por 100.000 habitantes, mantendo a serie de contagem ao lado
- [ ] Re-rodar o benchmark nas duas escalas e comparar
  - Hipotese: a vantagem do historico longo cai, porque parte dela era demografia
- [ ] Registrar em `docs/experiments/benchmark_taxa_vs_contagem.md`

### Prioridade 2: estratificacao por faixa etaria

**Por que:** adultos 40-59, idosos 60-79 e muito idosos 80+ tem padroes de mortalidade
cardiovascular diferentes. Um modelo por estrato com ensemble final e mais util clinicamente
que o agregado estadual. Tambem e o cenario que testa a vantagem real do TimesFM, ja que cada
estrato tem serie mais curta que o agregado.

- [ ] Extrair campo idade do SIM (`IDADE` ou `IDADEanos` no DBC)
  - Faixas: 0-39, 40-59, 60-79, 80+
- [ ] Rodar benchmark por faixa, com incerteza, mesmos criterios pre-declarados
- [ ] Comparar sazonalidade entre faixas (grafico sobreposto)
- [ ] Ensemble por media ponderada pela proporcao de obitos de cada faixa

As prioridades 1 e 2 provavelmente foram absorvidas pela v2 (denominadores por UF, ano, sexo e idade no PR #45). Inferido, não verificado: a conferência está em PROXIMOS PASSOS.

### Prioridades 3 a 6 do TODO anterior
Movidas para o `BACKLOG.md` em 15/12/2026, com o texto original.

### Rodada de 17/08/2026 (texto original da seção Concluido)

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
