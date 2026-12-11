# DEIMv2-S para bola: benchmark comparativo na RTX 3060

Registro histórico do ensaio com ViTDet. O Nível 2 de janelas locais foi
retirado da implementação ativa. Para reproduzir essa variante e os comandos
abaixo, use o checkout `b05e27270f33892145e4c6b95fcb5a708ba4ad5d`.

## Ambiente e protocolo

- Host `dense`, Windows 11 Pro x64, RTX 3060 12 GiB (apenas esta GPU visível), driver `610.88`; CUDA anunciada pelo driver `13.3`; runtime PyTorch `2.10.0+cu130`, CUDA `13.0`, cuDNN `91200`. Python 3.12.10, `venv` dedicado e `uv 0.11.3`. Na auditoria inicial, `D:` tinha 255,3 GiB livres e `C:` 55,1 GiB. O checkout está em `D:\footlabs-deimv2-poc`.
- Upstream `Intellindust-AI-Lab/DEIMv2` fixado em `bb2376066a688acf22d3b267aec7bf36a9174cf7`. Benchmark de compute executado no commit `5e98d679982b53c2494d9612a0288df77146fc03`. Checkpoint completo SHA-256 `fe545b150766b8761a696f7b1d92ea138fafe8e02a7398823e0c62d2a5867956`. Os três presets usam os mesmos pesos, com a mesma projeção do head de COCO para uma classe: linha 32 de `sports ball` (categoria 37) e padding de denoising. Apenas os buffers de âncoras/máscaras de resolução e duas constantes do decoder são gerados pela configuração. Carga estrita do estado final, sem nomes alterados.
- **Baseline**: caminhos globais originais, backend SDPA automático, FP32, 300 queries. **Nível 1**: atenção global, backend forçado `EFFICIENT_ATTENTION`, BF16 e checkpointing no treino, em 300 e 25 queries. **Nível 2**: BF16, 25 queries, checkpointing no treino e janelas 16×16 em 8 blocos, globais nos blocos 3, 6, 9 e 12. O CLS fica fora das janelas; o residual mantém sua posição, e o MLP permanece original. O RoPE global é aplicado a Q/K antes das janelas. Padding de grade até o múltiplo, máscara de chaves inválidas e unpad após recompor. Nas grades 40, 56 e 64, o tamanho processado pelas janelas é 48, 64 e 64, respectivamente.
- Pruning muda o top-k de propostas do encoder; `learn_query_content=False` no DEIMv2-S. Não há embedding de query do checkpoint para fatiar. As queries extras de denoising durante o treino não fazem parte dos 25/300 matching queries.
- **Não é FlashAttention-2.** O wheel Windows não o inclui, e o WSL2 retornou `HCS_E_HYPERV_NOT_INSTALLED`. Os kernels Efficient e cuDNN passaram forward e backward em BF16/FP16 num probe; os presets modificados selecionam Efficient. A execução do modelo em CUDA validou também backward com padding e checkpointing.
- Inferência: batch 1, `torch.inference_mode()`, 20 aquecimentos, 100 medições de forward e sincronização CUDA; considera somente o modelo, não I/O, resize, desenho ou pós-processamento do produto. FPS é `1000 / ms`.
- Treino sintético: forward do detector + criterion com uma anotação sintética `ball` por imagem + backward, sem optimizer step e sem dados reais. Busca exponencial seguida de refinamento binário. Teto exclusivo de **11.000.000.000 bytes de memória reservada pelo alocador PyTorch** (≈10,245 GiB); isso não é o total debitado pelo Windows/DWM. O maior microbatch mostrado foi medido nesta execução; `≥` indica que o teto de busca foi atingido. Cada tentativa usa 1 aquecimento e 2 passos cronometrados. O tamanho de batch efetivo e acumulação serão definidos no treino real; estas medições não atualizam pesos.

## Inferência (batch 1)

Deltas no mesmo tamanho em relação ao Baseline. Δ VRAM usa alocação ativa; pico reservado também é mostrado.

| Lado | Variante | Queries | ms/frame | FPS | Pico ativo (GiB) | Pico reservado (GiB) | Δ ms | Δ FPS | Δ VRAM ativa |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | Baseline | 300 | 43,84 | 22,81 | 0,099 | 0,123 | 0,0% | 0,0% | 0,0% |
| 640 | Nível 1 | 300 | 54,36 | 18,39 | 0,100 | 0,119 | 24,0% | -19,4% | 0,7% |
| 640 | Nível 1 | 25 | 51,92 | 19,26 | 0,141 | 0,156 | 18,4% | -15,6% | 41,8% |
| 640 | Nível 2 | 25 | 56,79 | 17,61 | 0,141 | 0,156 | 29,5% | -22,8% | 41,8% |
| 896 | Baseline | 300 | 71,96 | 13,90 | 0,160 | 0,191 | 0,0% | 0,0% | 0,0% |
| 896 | Nível 1 | 300 | 54,35 | 18,40 | 0,154 | 0,195 | -24,5% | 32,4% | -3,9% |
| 896 | Nível 1 | 25 | 57,64 | 17,35 | 0,134 | 0,172 | -19,9% | 24,9% | -16,4% |
| 896 | Nível 2 | 25 | 50,56 | 19,78 | 0,154 | 0,191 | -29,7% | 42,3% | -3,9% |
| 1024 | Baseline | 300 | 91,86 | 10,89 | 0,192 | 0,281 | 0,0% | 0,0% | 0,0% |
| 1024 | Nível 1 | 300 | 56,25 | 17,78 | 0,185 | 0,234 | -38,8% | 63,3% | -3,3% |
| 1024 | Nível 1 | 25 | 54,13 | 18,47 | 0,185 | 0,232 | -41,1% | 69,7% | -3,3% |
| 1024 | Nível 2 | 25 | 56,21 | 17,79 | 0,206 | 0,273 | -38,8% | 63,4% | 7,6% |

## Forward + backward (sintético)

Tempo e deltas em microbatch 1 são a comparação pareada. As últimas colunas descrevem a capacidade e o tempo no maior microbatch medido; não comparam a mesma quantidade de imagens.

| Lado | Variante | Queries | B1 ms/passo | B1 pico ativo (GiB) | Δ B1 ms | Δ B1 VRAM | Maior B | ms/passo no maior B | Pico ativo / reservado no maior B (GiB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | Baseline | 300 | 325,80 | 0,628 | 0,0% | 0,0% | 16 | 1207,44 | 9,958 / 10,207 |
| 640 | Nível 1 | 300 | 414,71 | 0,337 | 27,3% | -46,4% | 29 | 1309,74 | 9,486 / 10,230 |
| 640 | Nível 1 | 25 | 424,84 | 0,305 | 30,4% | -51,3% | 35 | 1560,38 | 9,629 / 10,211 |
| 640 | Nível 2 | 25 | 430,39 | 0,305 | 32,1% | -51,3% | 35 | 1394,17 | 9,580 / 10,156 |
| 896 | Baseline | 300 | 463,08 | 1,080 | 0,0% | 0,0% | 9 | 1717,88 | 9,564 / 10,164 |
| 896 | Nível 1 | 300 | 398,98 | 0,525 | -13,8% | -51,4% | 21 | 1850,04 | 9,744 / 10,150 |
| 896 | Nível 1 | 25 | 419,19 | 0,428 | -9,5% | -60,4% | 24 | 1916,20 | 9,691 / 10,016 |
| 896 | Nível 2 | 25 | 354,81 | 0,448 | -23,4% | -58,5% | 24 | 1541,67 | 9,707 / 10,031 |
| 1024 | Baseline | 300 | 537,08 | 1,373 | 0,0% | 0,0% | 7 | 2066,77 | 9,559 / 10,119 |
| 1024 | Nível 1 | 300 | 380,97 | 0,626 | -29,1% | -54,4% | 17 | 2026,19 | 9,556 / 10,096 |
| 1024 | Nível 1 | 25 | 393,16 | 0,553 | -26,8% | -59,7% | 20 | 2287,55 | 9,994 / 10,234 |
| 1024 | Nível 2 | 25 | 394,54 | 0,576 | -26,5% | -58,0% | 20 | 1786,58 | 10,015 / 10,244 |

## Comparação das saídas nos oito frames

Amostra determinística: oito posições distribuídas na lista `val.txt` fornecida, selecionadas por `floor((i + 0,5) × N / 8)` para `i=0…7`, com SHA-256 distinto. Os mesmos frames foram redimensionados por bilinear para quadrado, normalizados com os valores ImageNet da configuração original e usados por todas as variantes. Sem treinamento e sem usar os rótulos como referência de qualidade.

Contagens consideram `sigmoid(logit) ≥ 0,25`. O pareamento um-a-um prioriza o maior número de pares com IoU ≥ 0,5, então a soma de IoUs. A média é calculada somente nos pares; `—` significa ausência de par ou comparação crua inválida. Delta cru compara posições dos tensores sem realinhar queries e só existe com igual dimensão. Delta pareado compara scores de caixas correspondentes, não posições arbitrárias do decoder.

| Lado | Caso versus baseline | Caixas base → variante | Pares | IoU pareado | Máx. Δ score pareado | Máx. Δ logit cru | Máx. Δ score cru | Frames com logits, scores e caixas crus exatos |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 640 | Nível 1 / 300 / FP32 (controle) | 14 → 14 | 14 | 1,0000 | 0,0000 | 0,0000 | 0,0000 | 8/8 |
| 640 | Nível 1 / 300 / BF16 | 14 → 14 | 14 | 0,9931 | 0,0167 | 4,7227 | 0,4448 | 0/8 |
| 640 | Nível 1 / 25 / BF16 | 14 → 13 | 13 | 0,9651 | 0,1061 | — | — | — |
| 640 | Nível 2 / 25 / BF16 | 14 → 1 | 1 | 0,9129 | 0,4110 | — | — | — |
| 896 | Nível 1 / 300 / FP32 (controle) | 23 → 23 | 23 | 1,0000 | 0,0000 | 0,0000 | 0,0000 | 8/8 |
| 896 | Nível 1 / 300 / BF16 | 23 → 23 | 23 | 0,9903 | 0,0128 | 4,7871 | 0,6754 | 0/8 |
| 896 | Nível 1 / 25 / BF16 | 23 → 15 | 15 | 0,9735 | 0,1353 | — | — | — |
| 896 | Nível 2 / 25 / BF16 | 23 → 1 | 1 | 0,9519 | 0,3441 | — | — | — |
| 1024 | Nível 1 / 300 / FP32 (controle) | 21 → 21 | 21 | 1,0000 | 0,0000 | 0,0000 | 0,0000 | 8/8 |
| 1024 | Nível 1 / 300 / BF16 | 21 → 21 | 21 | 0,9795 | 0,0681 | 5,0157 | 0,3359 | 0/8 |
| 1024 | Nível 1 / 25 / BF16 | 21 → 17 | 17 | 0,9510 | 0,1868 | — | — | — |
| 1024 | Nível 2 / 25 / BF16 | 21 → 0 | 0 | — | — | — | — | — |

### Leitura dos resultados

- **Mesmo nível numérico no controle**: Nível 1 com 300 queries e FP32 reproduziu exatamente logits, scores e coordenadas de caixa do baseline em 24 inferências (oito por resolução). Checkpointing fica desligado em inferência. Isto não prova equivalência para qualquer configuração do dispatcher ou GPU.
- **BF16 com 300 queries** manteve todas as contagens e teve IoU pareado de 0,993 / 0,990 / 0,980, mas as saídas cruas não são idênticas. Diferenças cruas por posição também podem incluir mudanças no top-k; não são diferenças entre caixas já pareadas.
- **25 queries não é uma transformação exata**. No Nível 1, o maior microbatch em 896 subiu de 9 (baseline) para 24, mas o detector retornou 15 caixas contra 23, no limiar usado. Não se conclui daqui que as oito restantes eram verdadeiros positivos.
- **As janelas não substituem o baseline sem ajuste.** Em 896, o Nível 2 reduziu a latência de inferência em 29,7% e atingiu microbatch 24, mas retornou só 1 caixa contra 23. IoU 0,952 refere-se só a essa caixa; não demonstra preservação de recall. Em 1024, o Nível 2 não retornou caixas acima do limiar. Em 640, o baseline foi mais rápido em inferência que todas as variantes testadas.
- **Recomendação para o Exp A**: se autorizado posteriormente, começar em 896 com Nível 1/300 BF16 como controle, medindo AP/recall contra os rótulos. Comparar 25 queries separadamente. Só então avaliar janelas com fine-tuning. Não houve fine-tuning nesta PoC.

## Reprodução e artefatos

Da raiz do projeto na `dense`, com a máscara CUDA da RTX 3060 aplicada antes do Python e com pesos conforme o README:

```powershell
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv
$env:CUDA_VISIBLE_DEVICES = '<UUID da RTX 3060>'
$python = '.\.venv\Scripts\python.exe'
New-Item -ItemType Directory -Force outputs | Out-Null
& $python -u scripts/bench_compare.py --sizes 640 896 1024 --warmup 20 --iterations 100 --max-batch 128 --train-steps 2 --train-repeats 1 --output outputs/bench-new.json
# $frames = array com os mesmos oito caminhos, na ordem da amostra
& $python -u scripts/compare_outputs.py @frames --sizes 640 896 1024 --out-dir outputs/compare-new
```

Evidência deste run na `dense`: `outputs/bench-5e98d67-native/result.json` e `outputs/compare/summary.json`, com 24 pranchas de caixas/scores em `outputs/compare/` e SHA-256 dos frames no JSON. Pesos, dataset, logs e pranchas não foram adicionados ao Git.
