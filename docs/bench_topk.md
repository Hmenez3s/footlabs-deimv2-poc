# Top‑K zero-shot com 2D RoPE no DEIMv2-S

**Ambiente:** `dense`, Windows 11, RTX 3060 12 GiB, driver `610.88`, Python 3.12.10, PyTorch `2.10.0+cu130`, CUDA `13.0`. SDPA `EFFICIENT_ATTENTION` nos presets BF16; este wheel **não** inclui FlashAttention-2. Nenhum fine-tuning e nenhum roteador aprendido.

**Proveniência:** DEIMv2 `bb2376066a688acf22d3b267aec7bf36a9174cf7`, backbone e primeira execução `3c5f35ae6df031c282693052a674d8a974edf31f`; retomada `73988317b3d82e9b6a6278f9123f8fa44a4cc0d9` (19 casos completos preservados), mesmo checkpoint oficial SHA-256 `fe545b150766b8761a696f7b1d92ea138fafe8e02a7398823e0c62d2a5867956` em todos os casos. Todos usam a mesma projeção COCO `sports ball` → `ball` e a mesma carga estrita do backbone. O ensaio anterior com ViTDet é histórico; veja `docs/bench_compare.md` e seu commit de reprodução.

## Método e verificações

1. O ViT-Tiny oficial concatena **um CLS** antes da grade de patches 16×16; não há registers. O STA lê as saídas dos índices zero-based **3, 7 e 11** (blocos 4, 8 e 12).
2. Os blocos 1–2 executam densamente. A relevância usa Q do prefixo e K dos patches na entrada normalizada do bloco 2, com o **RoPE espacial original em K**, escala `1/sqrt(d_head)` e média nas cabeças/prefixo. A segunda parcela é a norma L2 de `x_patch − mean(x_patch)` **na saída** do bloco 2. Somamos os dois z-scores por frame; não se materializa atenção NxN para **o roteador**. O top‑k e o sort dos índices ainda têm custo próprio.
3. Os mesmos índices por imagem coletam features e `sin`/`cos`. Os blocos 3–12 executam com `1+K` tokens, incluindo atenção global, LayerNorm e MLP. Em cada tap do STA, patches descartados recebem o residual do bloco 2 e não zeros. `router_mode=learned` está reservado, não foi implementado nesta fase.
4. Verificação na 3060: `K=N` devolveu exatamente os logits e as caixas do detector denso (300 queries); para `K=256`, cheque de RoPE por imagem, residual nos três taps e backward BF16 com checkpointing passaram. Nenhum parâmetro foi adicionado ao backbone.

A região **3–12** tem tamanho de sequência limitado por K, para K fixo. O **backbone inteiro não é O(1)** em N: atenção densa nos blocos 1–2, score, coleta e reconstrução crescem com a resolução. STA, encoder e decoder também continuam processando grades. Os números abaixo distinguem esses termos.

## Backbone ViT isolado

BF16, `torch.inference_mode()`, 20 aquecimentos e 100 iterações. Eventos CUDA delimitam a janela da stream (podem incluir espera de dispatch). O total inclui os blocos densos, seleção e scatter; a coluna 3–12 soma eventos dos dez blocos propriamente ditos, sem o scatter fora deles. VRAM ativa é pico do alocador; inclui pesos do detector já residente e os tensores do ensaio, não um processo isolado sem esses pesos.

| Lado | Batch | Variante | Tokens no bloco 3 (incl. CLS) | Total ms/batch | Blocos 3–12 ms/batch | img/s | Pico ativo GiB |
|---:|---:|---|---:|---:|---:|---:|---:|
| 896 | 1 | Nível 1 denso | 3137 | 14,61 | 11,37 | 68,4 | 0,100 |
| 896 | 1 | Top‑K 256 | 257 | 16,45 | 11,17 | 60,8 | 0,107 |
| 896 | 1 | Top‑K 512 | 513 | 15,48 | 10,72 | 64,6 | 0,129 |
| 896 | 1 | Top‑K 1024 | 1025 | 15,15 | 10,39 | 66,0 | 0,156 |
| 896 | 8 | Nível 1 denso | 3137 | 88,73 | 68,74 | 90,2 | 0,389 |
| 896 | 8 | Top‑K 256 | 257 | 27,58 | 5,99 | 290,1 | 0,361 |
| 896 | 8 | Top‑K 512 | 513 | 30,99 | 9,20 | 258,2 | 0,386 |
| 896 | 8 | Top‑K 1024 | 1025 | 39,80 | 17,73 | 201,0 | 0,421 |
| 1024 | 1 | Nível 1 denso | 4097 | 19,11 | 14,81 | 52,3 | 0,195 |
| 1024 | 1 | Top‑K 256 | 257 | 15,56 | 10,00 | 64,3 | 0,200 |
| 1024 | 1 | Top‑K 512 | 513 | 15,49 | 10,01 | 64,6 | 0,100 |
| 1024 | 1 | Top‑K 1024 | 1025 | 15,68 | 10,13 | 63,8 | 0,126 |
| 1024 | 8 | Nível 1 denso | 4097 | 130,51 | 101,86 | 61,3 | 0,572 |
| 1024 | 8 | Top‑K 256 | 257 | 36,90 | 6,11 | 216,8 | 0,530 |
| 1024 | 8 | Top‑K 512 | 513 | 40,36 | 9,43 | 198,2 | 0,433 |
| 1024 | 8 | Top‑K 1024 | 1025 | 49,17 | 18,00 | 162,7 | 0,462 |
| 2048 | 1 | Nível 1 denso | 16385 | 162,50 | 131,78 | 6,2 | 0,322 |
| 2048 | 1 | Top‑K 256 | 257 | 36,50 | 4,39 | 27,4 | 0,305 |
| 2048 | 1 | Top‑K 512 | 513 | 36,82 | 4,58 | 27,2 | 0,326 |
| 2048 | 1 | Top‑K 1024 | 1025 | 38,36 | 6,28 | 26,1 | 0,348 |
| 2048 | 8 | Nível 1 denso | 16385 | 1290,61 | 1049,25 | 6,2 | 1,839 |
| 2048 | 8 | Top‑K 256 | 257 | 259,75 | 6,51 | 30,8 | 1,624 |
| 2048 | 8 | Top‑K 512 | 513 | 263,49 | 10,14 | 30,4 | 1,648 |
| 2048 | 8 | Top‑K 1024 | 1025 | 271,76 | 18,95 | 29,4 | 1,573 |

### Escala de 896 para 2048

Razão medida (2048 ÷ 896), comparando o mesmo batch e K; não é modelagem assintótica.

| Batch | Variante | Razão do tempo total | Razão dos blocos 3–12 |
|---:|---|---:|---:|
| 1 | Nível 1 denso | 11,12 | 11,59 |
| 1 | Top‑K 256 | 2,22 | 0,39 |
| 1 | Top‑K 512 | 2,38 | 0,43 |
| 1 | Top‑K 1024 | 2,53 | 0,60 |
| 8 | Nível 1 denso | 14,54 | 15,26 |
| 8 | Top‑K 256 | 9,42 | 1,09 |
| 8 | Top‑K 512 | 8,50 | 1,10 |
| 8 | Top‑K 1024 | 6,83 | 1,07 |

## Detector completo

Inferência batch 1: 5 aquecimentos e 20 iterações; tempos abaixo são de parede com sincronização CUDA. Treino: forward + criterion + backward, **sem atualização de pesos**, com alvos sintéticos, busca exponencial/binária e 1 aquecimento + 3 passos no maior microbatch que sustentou a repetição. Se o batch passou a sonda mas falhou na medição, foi reduzido e medido novamente. Limite exclusivo 11 GiB reservados; o cap também deixa 512 MiB em relação à memória livre observada na admissão. Capacidades valem para esta execução; `≥` significa teto de busca atingido. Baseline FP32 só em 896/1024.

| Lado | Variante | Queries | Inferência ms | FPS | Inf. VRAM ativa/res. GiB | Microbatch máx. | Treino img/s | Treino VRAM ativa/res. GiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 896 | Nível 1 denso | 300 | 48,12 | 20,8 | 0,128 / 0,154 | 22 | 11,7 | 10,272 / 10,461 |
| 896 | Nível 1 denso | 25 | 47,31 | 21,1 | 0,153 / 0,191 | 25 | 12,0 | 10,174 / 10,299 |
| 896 | Top‑K 256 | 300 | 47,58 | 21,0 | 0,175 / 0,195 | 22 | 22,8 | 9,911 / 10,428 |
| 896 | Top‑K 512 | 300 | 47,37 | 21,1 | 0,195 / 0,217 | 22 | 20,0 | 9,975 / 10,348 |
| 896 | Top‑K 1024 | 300 | 46,96 | 21,3 | 0,135 / 0,154 | 22 | 19,1 | 9,996 / 10,371 |
| 896 | Top‑K 256 | 25 | 48,24 | 20,7 | 0,155 / 0,174 | 26 | 25,5 | 10,163 / 10,486 |
| 896 | Top‑K 512 | 25 | 47,10 | 21,2 | 0,176 / 0,195 | 26 | 22,5 | 10,233 / 10,408 |
| 896 | Top‑K 1024 | 25 | 47,04 | 21,3 | 0,135 / 0,154 | 26 | 20,3 | 10,297 / 10,441 |
| 896 | Baseline FP32 | 300 | 67,57 | 14,8 | 0,181 / 0,215 | 9 | 5,2 | 9,587 / 10,369 |
| 1024 | Nível 1 denso | 300 | 51,89 | 19,3 | 0,187 / 0,250 | 18 | 8,2 | 10,142 / 10,482 |
| 1024 | Nível 1 denso | 25 | 52,81 | 18,9 | 0,207 / 0,268 | 20 | 8,7 | 9,982 / 10,299 |
| 1024 | Top‑K 256 | 300 | 48,25 | 20,7 | 0,185 / 0,250 | 19 | 17,3 | 10,290 / 10,445 |
| 1024 | Top‑K 512 | 300 | 48,61 | 20,6 | 0,206 / 0,270 | 19 | 17,0 | 10,341 / 10,434 |
| 1024 | Top‑K 1024 | 300 | 50,89 | 19,7 | 0,226 / 0,291 | 18 | 15,5 | 9,846 / 10,441 |
| 1024 | Top‑K 256 | 25 | 48,41 | 20,7 | 0,165 / 0,227 | 21 | 19,7 | 10,013 / 10,369 |
| 1024 | Top‑K 512 | 25 | 48,24 | 20,7 | 0,186 / 0,250 | 21 | 19,0 | 10,078 / 10,422 |
| 1024 | Top‑K 1024 | 25 | 48,26 | 20,7 | 0,207 / 0,270 | 21 | 17,8 | 10,167 / 10,371 |
| 1024 | Baseline FP32 | 300 | 88,44 | 11,3 | 0,254 / 0,305 | 7 | 3,4 | 9,624 / 10,395 |
| 2048 | Nível 1 denso | 300 | 208,44 | 4,8 | 1,408 / 1,697 | 3 | 0,9 | 7,559 / 10,311 |
| 2048 | Nível 1 denso | 25 | 199,84 | 5,0 | 1,398 / 1,695 | 3 | 0,9 | 7,560 / 10,121 |
| 2048 | Top‑K 256 | 300 | 77,06 | 13,0 | 1,429 / 1,662 | 3 | 3,0 | 7,270 / 10,014 |
| 2048 | Top‑K 512 | 300 | 77,02 | 13,0 | 1,450 / 1,682 | 3 | 3,0 | 7,297 / 10,049 |
| 2048 | Top‑K 1024 | 300 | 77,81 | 12,9 | 1,470 / 1,703 | 3 | 2,9 | 7,331 / 10,064 |
| 2048 | Top‑K 256 | 25 | 76,76 | 13,0 | 1,409 / 1,639 | 3 | 3,0 | 7,248 / 9,793 |
| 2048 | Top‑K 512 | 25 | 76,78 | 13,0 | 1,430 / 1,660 | 3 | 3,0 | 7,276 / 9,826 |
| 2048 | Top‑K 1024 | 25 | 78,57 | 12,7 | 1,450 / 1,684 | 3 | 3,0 | 7,309 / 9,895 |

## Saída nos oito frames com rótulos YOLO

Amostra e hashes de imagem iguais aos de `sample_manifest.json` do ensaio anterior. Um rótulo `ball` por frame. Modelos com 300 queries, mesmas imagens e normalização; score ≥ 0,25. IoU de saída é entre detecções pareadas com o Nível 1 (`IoU ≥ 0,5`), não AP. Score GT é a média dos melhores scores para caixas que alcançaram IoU ≥ 0,5 com o rótulo da bola e score ≥ 0,25; o número de frames com acerto fica explícito. Recall de token exige interseção de área positiva de pelo menos um patch mantido com a caixa YOLO, independentemente do resultado do detector.

| Lado | Variante | Caixas | Pares com Nível 1 | IoU pareado | Acerto GT | Score GT médio | Recall de token |
|---:|---|---:|---:|---:|---:|---:|---:|
| 896 | Nível 1 denso | 23 | ref. | ref. | 3/8 | 0,5993 | 8/8 |
| 896 | topk-256 | 0 | 0 | — | 0/8 | — | 6/8 |
| 896 | topk-512 | 2 | 2 | 0,8618 | 2/8 | 0,3975 | 7/8 |
| 896 | topk-1024 | 14 | 11 | 0,8834 | 2/8 | 0,7241 | 8/8 |
| 1024 | Nível 1 denso | 21 | ref. | ref. | 3/8 | 0,6190 | 8/8 |
| 1024 | topk-256 | 1 | 0 | — | 1/8 | 0,3024 | 6/8 |
| 1024 | topk-512 | 4 | 1 | 0,8869 | 2/8 | 0,3038 | 8/8 |
| 1024 | topk-1024 | 12 | 8 | 0,8225 | 4/8 | 0,4212 | 8/8 |

Amostra de conveniência de oito frames, não uma estimativa de AP/recall populacional. Uma caixa acertada geometricamente pode sobreviver mesmo com partes da bola fora do Top‑K, pois o residual e o STA carregam a grade; por isso recall do roteador e recall de detecção são reportados separadamente.

## Leitura dos resultados

- Em batch 8, os blocos 3–12 com K=256 foram de 5,99 para 6,51 ms ao aumentar de 896 para 2048. O backbone inteiro foi de 27,58 para 259,75 ms. O trecho em K fixo ficou quase constante; o total não. Em 2048, o Top‑K 256 levou cerca de um quinto do tempo do backbone denso.
- No detector completo, o maior ganho de inferência apareceu em 2048: cerca de 77 ms para Top‑K com 300 queries contra 208 ms no denso. Em 896, os casos ficaram perto de 47–48 ms. A medição não isola qual fração desse piso vem de CPU, dispatch ou do restante do detector.
- Em 1024, K=1024/300 subiu de 8,2 para 15,5 img/s no maior microbatch de treino (18 nos dois casos). Em 2048, todas as variantes ficaram em microbatch 3; as opções Top‑K/300 fizeram cerca de 3,0 img/s, contra 0,9 do denso. O ganho principal nesta execução foi throughput, não capacidade de batch em 2048.
- Preservar ao menos um patch da bola não equivale a detectá-la. Em 1024, K=512 manteve um patch nos oito frames, mas acertou a caixa apenas em 2/8, contra 3/8 do denso. K=1024 obteve 4/8 com score médio menor entre os acertos (0,4212 vs. 0,6190), em uma amostra insuficiente para declarar melhoria geral. K=256 falhou como substituto zero-shot: em 896 não gerou caixas acima de 0,25 mesmo com 6/8 de recall de token.
- **Candidato para o próximo teste, se aprovado:** Nível 1 denso/300 como controle e Top‑K 1024/300 em 1024 como variante. Medir AP/recall e casos de bola aérea com um conjunto rotulado maior; não iniciar pela Fase 2 só por haver ganho de compute.

## Reprodução

Use o ambiente e os pesos no README, fixe a RTX 3060 pelo UUID em `CUDA_VISIBLE_DEVICES` **antes** de iniciar o Python e rode da raiz em diretórios de saída novos.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -u scripts/bench_topk.py --mode backbone --sizes 896 1024 2048 --batches 1 8 --warmup 20 --iterations 100 --output outputs/backbone-new.json
& $python -u scripts/bench_topk.py --mode full --sizes 896 1024 2048 --warmup 5 --iterations 20 --max-batch 128 --output outputs/full-new.json
& $python -u scripts/compare_topk.py @frames --labels-dir $labels --sizes 896 1024 --out-dir outputs/compare_topk-new
```

`$frames` deve conter os oito frames ordenados do manifesto; `$labels` aponta para os oito `.txt` YOLO com os mesmos stems. O JSON do backbone está na `dense` em `outputs/topk-bench-3c5f35a/backbone.json` e o detector completo em `outputs/topk-resume-7398831/full.json`; tabelas por frame, hashes, máscaras e pranchas em `outputs/compare_topk/`. Nenhum peso, imagem ou rótulo foi commitado. Exp A e roteador aprendido dependem de autorização posterior.
