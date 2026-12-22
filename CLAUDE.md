# CLAUDE.md, cardiovascular-timeseries-prediction

## Estado e turno da noite
- Estado: ler TODO.md (EM PROGRESSO, depois PROXIMOS PASSOS NA ORDEM) e BACKLOG.md na raiz antes de agir. A /stop atualiza o TODO.md.
- Turno da noite (/night-review): branch noite/AAAA-MM-DD, relatório NOITE-AAAA-MM-DD.md na raiz, só commit local.
- Push de branch própria e PR em rascunho, quando o Fabiano pediu o trabalho: ok. Push na main, merge, deploy, publicação e envio externo: só com ok explícito dele (no turno da noite, nada disso).
- Segredo, .env e dado de paciente nunca entram em TODO, BACKLOG, CLAUDE.md ou relatório.

## Sobre o projeto
Previsão de mortalidade cardiovascular (CID-10 capítulo I) com dados do SIM/DataSUS. A v1 usa uma série estadual de SP, 2010 a 2023 (168 meses); a v2 amplia para as 27 UFs (plano em `docs/plano_v2_escopo_ampliado.md`). A v1 levou desk reject do IJF em 24/10/2026 e está na tag `ijf-v1-2026-10-24`; a v1b segue para a Annals of Epidemiology (`paper_annals/`).

## Estrutura
- `src/cv_timeseries/`: pacote (data, evaluate, exog, models, uncertainty).
- `scripts/`: benchmark, extração do SIM, incerteza, validação da série, scripts da v2.
- `results/series/`: séries agregadas versionadas (sem microdado).
- `paper_v1b/`: manuscrito da v1b; `paper/`: manuscrito da v1.
- `docs/`: plano da v2, experimentos e decisões.

## Comandos
- `make setup-full`: cria o `.venv` e instala os requirements.
- `make test`: roda o pytest (exige o `.venv`).
- `make benchmark-all`, `make assets`: rodadas e figuras do manuscrito (ver Makefile).
- Números do XGBoost só reproduzem na máquina Windows (`docs/xgboost_reprodutibilidade.md`).
