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

## Comparação pareada no update 128: K=1024 vs. K=512

Ambos os checkpoints viram **4.096 imagens de treino**, sem completar a primeira época. O `K=1024` é o checkpoint original. Como o `last.pth` do `K=512` já contém o modelo final, o checkpoint intermediário foi reproduzido com os mesmos pesos iniciais, configuração, split, seed, agenda completa de treino e RTX 5070 Ti, parando no update 128. As duas avaliações usaram os mesmos 6.711 frames, batch 8, BF16, oracle desligado e a mesma RTX 3060.

| Métrica | K=1024 · update 128 | K=512 · update 128 (replay) |
|---|---:|---:|
| AP50 | 34,90% | 25,81% |
| AP50:95 | 17,40% | 13,30% |
| Precision a score 0,25 | 25,51% | 15,06% |
| Recall a score 0,25 | 43,57% | 35,12% |
| FP/frame a score 0,25 | 1,209 | 1,882 |
| Precision a score 0,50 | 59,07% | 56,03% |
| Recall a score 0,50 | 36,47% | 26,59% |
| FP/frame a score 0,50 | 0,240 | 0,198 |
| Frames positivos com patch retido sobre uma caixa | 73,47% | 62,39% |
| Fração média de patches de cada caixa retidos | 63,90% | 51,06% |

Com o mesmo orçamento inicial de treino, `K=1024` ficou **9,09 p.p. acima em AP50** e **9,88 p.p. acima em recall a score 0,50** (2.326 vs. 1.696 acertos em 6.378 caixas). Isso descreve o update 128, não o resultado ao fim de três épocas. Os overlays ficaram no host `dense`, fora do Git.

## Rastreabilidade

- Referência zero-shot preservada: `71a0ff9`. Treino denso de `244f8a4`; o `K=512` começou com o seletor de GPU de `0fd94d7` e retomou com o override de workers de `60509c4`. Avaliador: `fd9c106`.
- Resultado bruto no host `dense`: `outputs/exp_a_71a0ff9/evaluation.json`, SHA-256 `0801959ef45d74503030762d4fd5c921411d0cd5c33614360b63306541cfb756`.
- SHA-256 dos checkpoints finais: denso `02d0d8c128e43179c972c533c706d0b66d03a216647244faf1a7ebc1cf038bfa`; `K=512` `a1c4c04e04a161a4ccce2e0bcee7af860607807f44c23405199a2ed2507e08ca`.
- Validação do `K=1024` parcial com o avaliador `ceb1f4e`, `--runs k1024 --partial-update 128`: `outputs/exp_a_71a0ff9/evaluation-k1024-update128.json`, SHA-256 `c4cde9f2a95105549a1b1d50b9a71c68f386b408edba3e33a469bc170404c6d3`. SHA-256 do checkpoint: `01376162351038618dc48b1727c7c22d25f185ada2f4c406627eed21ea154789`.
- Replay do `K=512` com o treinador `6236779`, `--stop-after-update 128`, e avaliador `ceb1f4e`, `--runs k512 --partial-update 128`: `outputs/exp_a_u128_replay/evaluation.json`, SHA-256 `262221c5fcb9bc27a044e4e53f016c3b6785d0aec533263fc287c3c1985e7b28`. SHA-256 do checkpoint: `61f7cff2bcf222ad12224c499698eecb593e654a0df0d13c17ae23a0ad557d08`.
- Pesos, dados, JSON bruto e imagens não entram no Git.
