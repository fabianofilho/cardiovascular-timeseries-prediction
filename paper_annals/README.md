# paper_annals

Versão para a Annals of Epidemiology, feita em 22/12/2026 a partir de `paper_abc/`. Exigências e
fontes em `revista.md`.

    cd paper_annals && python build_docx.py                         # .docx em ../build_annals/
    cd paper_annals && tectonic -X compile manuscript.tex --outdir ../build_annals

As tabelas e o `.bib` são os de `paper_abc/`. Desde 26/12/2026 o texto segue a revisão de coautor
recebida nesse dia e não é mais derivado do ABC. `tests/test_annals.py` confere os números do texto com
as tabelas geradas e se cada tabela é citada antes de aparecer.

`revisao_linguagem.md` traz o antes e depois da passada de registro científico (47 trocas), aprovada
pelo Fabiano em 22/12/2026. É o registro daquela data: a revisão de 26/12 mudou parte das frases.

## Decisões do Fabiano em 22/12/2026
- Revista: Annals of Epidemiology, pelo acordo da CAPES. Substitui o ABC Cardiol (12/12), que fica em `paper_abc/`.
- Avisar os três coautores juntos, com a versão pronta. Substitui a decisão de 21/12, de esperar Isa e Victor antes do Alexandre.
- Incluir nas Limitações que o SIM consolida os óbitos com atraso.
- Cobrar os coautores que não responderem em 05/01/2027.
- Figura 1: o rótulo da área cinza passa a "36 target months", como na legenda. Trocado depois do envio.
- Merge na main só depois da aprovação dos três.
- Tirar do repositório público os e-mails de Isa e Victor, mantendo os nomes. Continuam no histórico do Git.

## Escolhas técnicas, a confirmar com ele
- Foram ao suplementar a figura do sMAPE com intervalos, que repete a Tabela 1, e a tabela da temperatura, que é análise secundária.
- A Ilustração Central não entra: era exigência do ABC.
- O papel do financiador entrou porque a revista pede. Em 22/12/2026 o Fabiano confirmou que a CAPES só pagou bolsas; a frase foi trocada depois do envio, então os três coautores têm a versão anterior.

## Enviado aos coautores em 22/12/2026
- Isa e Victor: grupo Visa Papers, mensagem às 14:28 e cinco arquivos às 14:29.
- Alexandre: e-mail às 14:31, com os mesmos cinco arquivos.

## Revisão de coautor aplicada em 26/12/2026
- Todas as edições rastreadas entraram. As tabelas passaram para depois do parágrafo que as cita e as legendas do Word saem numeradas.
- Diferenças em relação ao arquivo dele: concordância ("treat", "it shows"), verbo que faltava ("changed sMAPE"), "First" nas limitações, endereço na afiliação (a revista pede) e resumo em 200 palavras.
- Foram ao suplementar, porque o RECORD ou a Discussão dependem deles: datas inválidas, causas mal definidas, ausência de estratificação e o perfil sazonal.

## Falta
- [x] Trechos do PR da revisão decididos em 26/12/2026: "no detectable change for TimesFM" no lugar de "without affecting TimesFM"; a frase de que os autores verificaram código, saídas e valores fica
- [ ] No ok final, cada coautor confirma que verificou código, saídas e valores, como diz o Methods. Quem não verificou verifica ou pede a troca da frase
- [x] ORCID dos três, tirados do registro público do ORCID em 22/12/2026 (nome e USP ou histórico batem; falta só cada um dizer se usa esse): Isabela Venancio da Silva 0000-0003-0156-7837, Victor Hugo Ovani Marchetti 0000-0002-7546-8738 (o registro dele ainda não cita a USP), Alexandre Chiavegatto Filho 0000-0003-3251-9600
- [x] Methodology e Software de volta às contribuições da Isa em 22/12/2026 (ok do Fabiano): constavam na versão do IJF, pela decisão de 07/10, e saíram na reescrita de 24/10 sem motivo registrado
- [x] Isa avisada dessa correção no grupo Visa Papers em 23/12/2026
- [x] Victor respondeu às seis perguntas no grupo em 23/12/2026: ok para submeter à Annals, sem conflito de interesse, ORCID e contribuições certos, sem bolsa da CAPES, nenhuma IA além do Claude
- [x] Isa respondeu às seis perguntas no grupo em 23/12/2026: ok para submeter à Annals, sem conflito de interesse, ORCID e contribuições certos, bolsas da CAPES e da FAPESP
- [ ] Contribuições, conflitos e aprovação do Alexandre
- [x] FAPESP na seção Funding em 23/12/2026, com o processo que a Isa mandou (2026/16346-3) e no modelo em inglês do Termo de Outorga (Portaria CTA 03/2019, cláusula 7.1.1.1)
- [x] Revista na lista oficial do acordo CAPES-Elsevier: conferida em 22/12/2026 (ver `revista.md`)
- [ ] Cobrança por página extra ou cor impressa: o guia só diz que a cor online é incluída e não cita taxa; confirmar com a revista só se ela cobrar
- [x] Frase da CAPES cita só a bolsa da Isa (I.V.S.), em 23/12/2026: Fabiano e Victor não tiveram. Rever se o Alexandre apontar outro apoio
- [x] Isa e Victor avisados da frase do financiamento e do rótulo da Figura 1 em 23/12/2026, com o lembrete do que falta responder
- [x] Alexandre avisado das três trocas (financiamento, Figura 1 e contribuições da Isa) e da FAPESP em 23/12/2026
- [x] Figura 1 em arquivo separado: `Figure_1.tex`, que gera `../build_annals/Figure_1.pdf`
- [ ] Com o ok dos três: push, merge do PR #44 na main (ok do Fabiano) e só então submeter, porque o artigo diz que o código está no repositório e `scripts/compara_historico.py` só existe na `abc-cardiol`. O conflito do `TODO.md` já foi resolvido na branch
- [ ] Data na carta, no dia da submissão, e declarations tool da Elsevier
- [ ] Submissão pelo Fabiano, com o e-mail da USP
