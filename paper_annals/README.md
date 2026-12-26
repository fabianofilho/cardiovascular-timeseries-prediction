# paper_annals

Versão para a Annals of Epidemiology, feita em 22/12/2026 a partir de `paper_abc/`. Exigências e
fontes em `revista.md`.

    cd paper_annals && python build_docx.py                         # .docx em ../build_annals/
    cd paper_annals && tectonic -X compile manuscript.tex --outdir ../build_annals

As tabelas com intervalo vêm de `tables/`; as outras e o `.bib`, de `paper_abc/`. Desde 26/12/2026 o texto segue a revisão de coautor
recebida nesse dia e não é mais derivado do ABC. `tests/test_annals.py` confere os números do texto com
as tabelas geradas e se cada tabela é citada antes de aparecer.

`revisao_linguagem.md` traz o antes e depois da passada de registro científico (47 trocas), aprovada
pelo Fabiano em 22/12/2026. É o registro daquela data: a revisão de 26/12 mudou parte das frases.

## Decisões do Fabiano em 22/12/2026
- Revista: Annals of Epidemiology, pelo acordo da CAPES. Substitui o ABC Cardiol (12/12), que fica em `paper_abc/`.
- Incluir nas Limitações que o SIM consolida os óbitos com atraso.
- Figura 1: o rótulo da área cinza passa a "36 target months", como na legenda. Trocado depois do envio.
- Merge na main só depois da aprovação dos três.

## Escolhas técnicas, a confirmar com ele
- Foram ao suplementar a figura do sMAPE com intervalos, que repete a Tabela 1, e a tabela da temperatura, que é análise secundária.
- A Ilustração Central não entra: era exigência do ABC.
- O papel do financiador entrou porque a revista pede. Em 22/12/2026 o Fabiano confirmou que a CAPES só pagou bolsas.

## Revisão de coautor aplicada em 26/12/2026
- Todas as edições rastreadas entraram. As tabelas passaram para depois do parágrafo que as cita e as legendas do Word saem numeradas.
- Diferenças em relação ao arquivo recebido: concordância ("treat", "it shows"), verbo que faltava ("changed sMAPE"), "First" nas limitações, endereço na afiliação (a revista pede) e resumo em 200 palavras.
- Foram ao suplementar, porque o RECORD ou a Discussão dependem deles: datas inválidas, causas mal definidas, ausência de estratificação e o perfil sazonal.

## Regra de decisão trocada em 26/12/2026
- A regra inicial tratava janelas sobrepostas como independentes. `scripts/criterio_v3.py` refaz todas as comparações com um teste para séries dependentes e correção de Holm, e gera `tables/`, `figures/` e `results/revisao/criterio_v3.json`. `scripts/simula_criterio.py` mede os falsos positivos das duas regras.
- As tabelas do ABC ficam como estavam, com a regra inicial.
- O texto declara a troca e mostra as duas regras (Tabela S6). Aprovações anteriores valem para a versão antiga.

## Falta
- [x] Trechos do PR da revisão decididos em 26/12/2026: "no detectable change for TimesFM" no lugar de "without affecting TimesFM"; a frase de que os autores verificaram código, saídas e valores fica
- [ ] No ok final, cada coautor confirma que verificou código, saídas e valores, como diz o Methods. Quem não verificou verifica ou pede a troca da frase
- [x] ORCID dos coautores conferido no registro público do ORCID em 22/12/2026
- [ ] Aprovações, contribuições e conflitos dos coautores: acompanhados fora deste repositório, que é público
- [x] FAPESP na seção Funding em 23/12/2026, processo 2026/16346-3, no modelo em inglês do Termo de Outorga (Portaria CTA 03/2019, cláusula 7.1.1.1)
- [x] Revista na lista oficial do acordo CAPES-Elsevier: conferida em 22/12/2026 (ver `revista.md`)
- [ ] Cobrança por página extra ou cor impressa: o guia só diz que a cor online é incluída e não cita taxa; confirmar com a revista só se ela cobrar
- [x] Figura 1 em arquivo separado: `Figure_1.tex`, que gera `../build_annals/Figure_1.pdf`
- [ ] Com as aprovações: merge do PR #44 na main (ok do Fabiano) e só então submeter, porque o artigo diz que o código está no repositório e `scripts/compara_historico.py` só existe na `abc-cardiol`. O conflito do `TODO.md` já foi resolvido na branch
- [ ] Data na carta, no dia da submissão, e declarations tool da Elsevier
- [ ] Submissão pelo Fabiano, com o e-mail da USP
