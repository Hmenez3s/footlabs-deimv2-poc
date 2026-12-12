# Exp A — Top-K aprendido no DEIMv2-S

O `K=512` ganhou throughput em batch 8, mas **não substitui o denso sem perda de qualidade neste split**: AP50 caiu 6,54 pontos percentuais e recall a score 0,50 caiu 7,90 pontos. Em batch 1, a latência também piorou. O `K=1024` foi avaliado separadamente no checkpoint **parcial do update 128**; não é uma terceira run completa. Nenhum experimento de Etapa 2 foi iniciado.

## Protocolo

- Denso e `K=512`: DEIMv2-S com os mesmos pesos iniciais, uma classe (`ball`), 25 queries, 1024×1024, BF16/SDPA Efficient, seed 17, AdamW, mesma augmentação e três épocas. Microbatch 8, batch efetivo 32; 3.819 updates e 122.154 imagens processadas por run.
- Treino: 40.718 entradas (29.878 caminhos distintos; duplicatas preservadas). Validação: 6.711 frames, 465 negativos, 6.378 caixas e no máximo quatro caixas por frame. Sem sobreposição de caminho exato entre splits; sobreposição por conteúdo ou frames adjacentes não foi verificada.
- O `K=512` retém 512 patches e acrescenta 64 tokens de contexto comprimido. O oracle de treino decai a zero nos primeiros 20% dos updates. Na validação, nenhum target foi passado ao detector e o oracle ficou desligado; as anotações entraram apenas nas métricas e nos overlays.
- O denso treinou na RTX 3060 (quatro workers no loader). O `K=512` treinou na RTX 5070 Ti (dois workers até o checkpoint 128, três dali em diante, sem mudança de batch, dados ou identidade do checkpoint). A avaliação de **ambos** rodou na mesma RTX 5070 Ti, batch 8 e quatro workers; o job levou 10 min 27 s até gravar o resultado.

## Qualidade após três épocas

| Métrica | Denso · 3.819 updates | K=512 · 3.819 updates | Δ K=512 − denso |
|---|---:|---:|---:|
| AP50 | 72,87% | 66,33% | −6,54 p.p. |
| AP50:95 | 37,20% | 33,14% | −4,06 p.p. |
| Precision @ score 0,25 | 69,66% | 64,23% | −5,43 p.p. |
| Recall @ score 0,25 | 75,35% | 69,21% | −6,15 p.p. |
| FP/frame @ score 0,25 | 0,312 | 0,366 | +0,054 |
| Precision @ score 0,50 | 87,42% | 86,10% | −1,32 p.p. |
| Recall @ score 0,50 | 62,95% | 55,05% | −7,90 p.p. |
| FP/frame @ score 0,50 | 0,086 | 0,084 | −0,002 |

Precision, recall e FP/frame usam matching a IoU 0,50. A score 0,50, o `K=512` acertou **3.511 de 6.378** caixas, contra **4.015** no denso: 504 acertos a menos e 11 falsos positivos a menos. Este é um resultado de uma seed e um split; não mede variância entre treinos.

### Diagnóstico do roteador K=512

Sem oracle, **5.255 de 6.246** frames positivos (84,13%) tinham ao menos um patch retido sobre uma caixa. A fração média de patches que intersectam a caixa e foram retidos foi **79,20%** em 6.378 caixas. Essas métricas descrevem a seleção de patches, não o recall de detecção. Os overlays `learned` e `zeroshot` dos frames 2.097 e 6.291 estão em `outputs/exp_a_masks/` no host `dense`.

## Eficiência

Comparação na **mesma RTX 5070 Ti**. A inferência usa tensores sintéticos residentes na GPU e 100 medições por batch. O probe de treino usa microbatch 8, dois warmups e três medições do forward, criterion e backward, sem loader, H2D ou update do otimizador. Não mede FPS ponta a ponta.

| Medida | Denso | K=512 | Δ K=512 − denso |
|---|---:|---:|---:|
| Inferência batch 1 (ms/batch) | 48,09 | 50,39 | +4,8% de latência |
| Inferência batch 8 (ms/batch) | 86,00 | 57,24 | −33,4% de latência |
| Probe de treino (img/s) | 14,93 | 21,68 | +45,2% de throughput |
| Probe de treino: pico ativo (GiB) | 3,98 | 3,82 | −0,15 GiB |
| Probe de treino: pico reservado (GiB) | 4,70 | 4,45 | −0,26 GiB |

No treino real, a média registrada nos updates foi **6,41 img/s** (denso, 3060) e **14,34 img/s** (`K=512`, 5070 Ti). Esta última bateu a meta operacional de 14 img/s; o quociente entre as duas runs **não** mede ganho da arquitetura, porque GPU, concorrência e workers diferem.

## Diagnóstico separado: K=1024 no update 128

O checkpoint viu **4.096 imagens, sem completar a primeira época**. A avaliação usou os mesmos 6.711 frames, batch 8, BF16 e oracle desligado, na RTX 3060 (12 min 08 s). Nenhum resultado dele entra nas tabelas de qualidade após três épocas ou de eficiência na 5070 Ti.

- **AP50: 34,90%; AP50:95: 17,40%.**
- A score 0,50: precision **59,07%**, recall **36,47%** (2.326 de 6.378 caixas) e **0,240 FP/frame**.
- A score 0,25: precision **25,51%**, recall **43,57%** e **1,209 FP/frame**.
- Roteador: **4.589 de 6.246** frames positivos (73,47%) tinham ao menos um patch retido sobre uma caixa. Em média, **63,90%** dos patches que intersectavam cada caixa foram retidos. Os overlays estão em `outputs/exp_a_masks/k1024-update128/` no host `dense`.

Para comparar os três, falta completar as três épocas do `K=1024` e avaliá-lo nos mesmos 6.711 frames, na mesma GPU das outras medições.

## Rastreabilidade

- Referência zero-shot preservada: `71a0ff9`. Treino denso de `244f8a4`; o `K=512` começou com o seletor de GPU de `0fd94d7` e retomou com o override de workers de `60509c4`. Avaliador: `fd9c106`.
- Resultado bruto no host `dense`: `outputs/exp_a_71a0ff9/evaluation.json`, SHA-256 `0801959ef45d74503030762d4fd5c921411d0cd5c33614360b63306541cfb756`.
- SHA-256 dos checkpoints finais: denso `02d0d8c128e43179c972c533c706d0b66d03a216647244faf1a7ebc1cf038bfa`; `K=512` `a1c4c04e04a161a4ccce2e0bcee7af860607807f44c23405199a2ed2507e08ca`.
- Validação do `K=1024` parcial com o avaliador `ceb1f4e`, `--runs k1024 --partial-update 128`: `outputs/exp_a_71a0ff9/evaluation-k1024-update128.json`, SHA-256 `c4cde9f2a95105549a1b1d50b9a71c68f386b408edba3e33a469bc170404c6d3`. SHA-256 do checkpoint: `01376162351038618dc48b1727c7c22d25f185ada2f4c406627eed21ea154789`.
- Pesos, dados, JSON bruto e imagens não entram no Git.
