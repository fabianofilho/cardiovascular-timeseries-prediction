# BACKLOG, Predicao Cardiovascular SP

Ideias e itens sem prioridade. O que ganhar ordem vai para o TODO.md. Última revisão: 2026-12-15.

## Ideias

Itens do antigo TODO (prioridades 3 a 6), com o texto original. Todos: entrou em 2026-12-15; revisar em 2027-01-15.


### Granularidade semanal (entrou em 2026-12-15; revisar em 2027-01-15)
**Por que:** e a condicao sob a qual a temperatura pode passar do criterio de confirmacao.
No mensal, o conteudo preditivo dela e a climatologia, porque ondas de frio duram dias e somem
na media do mes. No dengue, a migracao mensal para semanal reduziu o sMAPE de 78% para 33%.

**Risco:** o SIM libera dados com atraso; semanas recentes podem estar incompletas.

- [ ] Agregacao semanal em `scripts/extract_sim_real.py` (`--freq W`), usando `DTOBITO` (resolucao diaria)
- [ ] Ajustar lags do boosting (52 semanas em vez de 12 meses) e o contexto do TimesFM
- [ ] Temperatura semanal do INMET, com as mesmas tres politicas de exogena
- [ ] Comparar sMAPE semanal vs. mensal nas mesmas janelas, e reavaliar o criterio de confirmacao

### Fine-tuning do TimesFM (entrou em 2026-12-15; revisar em 2027-01-15)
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

### Estratificação por subcategoria CID-10 (entrou em 2026-12-15; revisar em 2027-01-15)
**Por que:** IAM, AVC e insuficiencia cardiaca tem drivers distintos. IAM tem pico mais abrupto
no frio; AVC hemorragico e isquemico diferem. Util para planejar UTI coronariana vs. leitos de AVC.

- [ ] Usar o mapeamento em `docs/cid10_cardiovascular_ranges.csv`
- [ ] Series para IAM (I21-I22), AVC (I60-I64), IC (I50), outras (resto de I00-I99)
- [ ] Rodar SARIMA por subcategoria (mais barato que o benchmark completo)
- [ ] Documentar perfis sazonais distintos

### Granularidade espacial (entrou em 2026-12-15; revisar em 2027-01-15)
**Por que:** a agregacao estadual esconde heterogeneidade entre municipios e DRS. Junto com a
Prioridade 2, e o cenario onde a robustez do foundation model a historico curto seria testada
em escala, com centenas de series curtas em vez de uma longa.

- [ ] Serie por DRS (17 regionais) e depois por municipio para os maiores
- [ ] Benchmark com incerteza, comparando TimesFM zero-shot contra SARIMA por unidade
- [ ] Verificar se a vantagem do TimesFM cresce conforme a serie por unidade encurta

## Descartado

## Feito
