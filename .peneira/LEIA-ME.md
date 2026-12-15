# Peneira da Geofísica

Antes de editar, rode `node .peneira/validar.mjs antes "<termo>"`. Localize a fonte já existente da regra, confira seus consumidores e reproduza o erro. Preserve o CI atual de sintaxe e pytest.

Mudanças no código exigem um plano novo em `.peneira/planos/<slug>.json`. Liste exatamente os arquivos de produto alterados e indique o dono, a regra, o teste que reproduz o erro e um teste vizinho existente e inalterado:

```json
{
  "arquivos": ["mag_anomaly.py"],
  "dono": "mag_anomaly.py",
  "regra": "Preservar a distinção entre sinal e ruído",
  "regressao": "tests/test_regressao_exemplo.py",
  "vizinho": "tests/test_mag_anomaly.py",
  "diagnostico": "a amostra de controle não pode virar anomalia"
}
```

O exemplo é ilustrativo: escolha os arquivos reais do fluxo. Dono novo requer `motivoNovaRegra` e `revisados`. Use asserção específica, dados sintéticos e nenhum serviço real. A peneira roda pytest com a rede excluída, prova que o caso falha no código anterior, passa no novo e confirma que um fluxo vizinho segue verde. Alterações de política exigem revisão independente. A peneira não substitui validação em campo nem detecta toda duplicação por significado.
