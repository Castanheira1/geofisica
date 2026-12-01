# Resultados dos experimentos (simulação; sem validação contra depósitos reais)

Corpos = esferas e cilindros; priors de χ e Δρ assumidos. Ver cada `t*.py` para os parâmetros.

## t2 — hipóteses concorrentes (400 ensaios, 3000 partículas/hipótese, verdade independente das partículas)

| Estratégia | Acerto MAP | Erra com >90% de certeza |
|---|---|---|
| só magnetometria | 0,53 | 0,13 |
| + mag paralela | 0,58 | 0,15 |
| + gravimetria 5 estações | 0,65 | 0,12 |
| + gravimetria 21 estações | 0,65 | 0,13 |
| segunda medição aleatória | 0,61 | 0,13 |
| segunda medição por EIG | 0,63 | 0,15 |

Pareado (ruído correto): gravimetria 5 − só mag = **+0,122 ± 0,026**; EIG − aleatória = +0,020 ± 0,027; EIG − grav_21 = −0,022 ± 0,025.

Conclusões: gravimetria agrega ~12 pontos; escolher a medição por EIG **não** supera "sempre gravimetria"; o motor é **sobreconfiante** (13–15% de erros com >90% de certeza). Confusão forte: estéril→IOCG-hematita (78%), máfica→IOCG-magnetita/hematita (68%).

Correção de 2026-12-01: a primeira versão sorteava a verdade de dentro das partículas (revisor automático apontou). Com isso o acerto só-mag era 0,72 e a sobreconfiança ~0; esses números estavam inflados. Limitação restante: partículas finitas também aumentam o erro, então o piso real pode ficar entre 0,53 e 0,72.

## t3 — levantamento adaptativo (60 ensaios, 25 estações, verdade independente)

Erro horizontal mediano: regular 552 m, aleatório 512 m, adaptativo 41 m. p90 praticamente igual (~1000 m). ESS mediana do adaptativo = 3 (posterior degenerado).

## t1 — diagnóstico do código antes das correções (histórico)

Ver cabeçalho de `t1_confronto_codigo.py`; a regressão vive em `tests/test_correcoes.py`.


> Nota de auditoria: resultados históricos anteriores à correção do pareamento de ruído, geometria de fontes e tratamento de ESS. Reexecutar os experimentos antes de usar esses números para comparar estratégias.
