# Footlabs · DEIMv2-S para detecção de bola

PoC de detecção de bola de futebol com uma classe (`ball`), baseada no [DEIMv2 oficial](https://github.com/Intellindust-AI-Lab/DEIMv2) e em **DINOv3**. O dataset é privado: esta publicação não inclui imagens, rótulos, listas, caminhos de acesso ou o estado do treinamento.

## Modelos publicados

Baixe o [pacote de pesos v0.1.0](https://github.com/Hmenez3s/footlabs-deimv2-poc/releases/download/v0.1.0/footlabs-deimv2-s-weights-v0.1.0.zip). Ele contém os dois modelos finais em `safetensors`, checksums e licenças. Os pesos são **para uso não comercial**. O formato contém somente tensores do `state_dict`, sem otimizador ou metadados de treino.

| Modelo | AP50 | AP50:95 | Recall a score 0,50 | Latência batch 1 | Latência batch 8 |
|---|---:|---:|---:|---:|---:|
| Denso — `deimv2-s-ball-dense.safetensors` | **72,87%** | **37,20%** | **62,95%** | **48,09 ms** | 86,00 ms |
| Top‑K aprendido 512 — `deimv2-s-ball-k512.safetensors` | 66,33% | 33,14% | 55,05% | 50,39 ms | **57,24 ms** |

As duas runs completaram 3 épocas e foram avaliadas sem oracle nos mesmos 6.711 frames privados. As latências são do forward na mesma RTX 5070 Ti, com tensores em GPU e sem I/O. Use o denso se a prioridade for qualidade ou latência com batch 1; `K=512` troca qualidade por velocidade em batch 8. O `K=1024` não tem pesos de uma run completa e não faz parte desta tabela. Veja o [protocolo e os resultados completos](docs/exp_a_learned_topk.md).

## Métodos

- **Denso:** backbone ViT‑Tiny com atenção global, STA e detector DEIMv2-S em 1024×1024, com 25 queries. A cabeça de COCO foi inicializada a partir da classe `sports ball` para detectar só `ball`.
- **Top‑K zero-shot:** os dois primeiros blocos continuam densos. Um score calculado a partir de atenção do prefixo e saliência das features escolhe os patches seguintes sem atualizar pesos. O [benchmark zero-shot](docs/bench_topk.md) é separado do experimento com treino.
- **Top‑K aprendido:** após o segundo bloco, um roteador treinável seleciona K patches. A sequência seguinte inclui os patches selecionados, 64 tokens de contexto comprimido e o CLS. O método preserva o RoPE 2D e usa o residual do bloco 2 para repor as posições descartadas nas grades do detector. Os rótulos auxiliam o roteador no começo do treino; a inferência não recebe rótulos.

## Usar os pesos numa imagem sua

A configuração testada é Windows, Python 3.12, PyTorch 2.10 com CUDA 13.0. Na raiz do checkout, em PowerShell:

```powershell
git submodule update --init
uv venv --python 3.12
$python = '.\.venv\Scripts\python.exe'
uv pip install --python $python --index-url https://download.pytorch.org/whl/cu130 torch==2.10.0 torchvision==0.25.0
uv pip install --python $python faster-coco-eval==1.8.1 PyYAML==6.0.4 tensorboard==2.22.0 scipy==1.18.1 calflops==0.3.2 transformers==4.57.6 safetensors==0.8.0
```

Extraia o pacote de pesos na raiz e salve o [checkpoint oficial de inicialização do DEIMv2-S COCO](https://huggingface.co/Intellindust/DEIMv2_DINOv3_S_COCO/resolve/cf0540f3f319bb8ecbe132624358a35a7beb86d5/model.safetensors) como `weights/deimv2_s_coco.safetensors` (SHA-256 `fe545b150766b8761a696f7b1d92ea138fafe8e02a7398823e0c62d2a5867956`). O exemplo usa esse arquivo para montar o detector e depois substitui todo o `state_dict` pelos pesos publicados.

```python
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file
from torchvision.transforms import InterpolationMode, functional as T

from src.learned_topk import forward_with_routing, install_learned_topk
from src.model import build_variant

run = 'dense'  # ou 'k512'
device = torch.device('cuda')
variant = build_variant('level1', 1024, Path('weights/deimv2_s_coco.safetensors'), queries=25)
if run == 'k512':
    install_learned_topk(variant.model.backbone.dinov3, 512)
variant.model.load_state_dict(load_file(f'deimv2-s-ball-{run}.safetensors'), strict=True)
variant.model.to(device).eval()
with Image.open('minha-imagem.jpg') as image:
    rgb = T.resize(image.convert('RGB'), [1024, 1024], InterpolationMode.BILINEAR)
    tensor = T.normalize(T.to_tensor(rgb), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
with torch.inference_mode():
    batch = tensor[None].to(device)
    prediction = (forward_with_routing(variant, batch)[0] if run == 'k512' else variant.forward(batch))
    scores = prediction['pred_logits'][0, :, 0].sigmoid()
    print(prediction['pred_boxes'][0][scores >= 0.50], scores[scores >= 0.50])
```

As caixas exibidas são `cx, cy, w, h` normalizados. Para treinar com seus próprios dados, use `scripts/train_exp_a.py --help`, o [protocolo do Exp A](docs/exp_a_learned_topk.md) e um YAML YOLO de uma classe (`ball`); o loader aceita listas de caminhos em `train` e `val`. Nenhuma etapa precisa do dataset privado para consumir os pesos publicados.

## Licenças e créditos

Este trabalho modifica o DEIMv2-S de Intellindust e usa a arquitetura DINOv3. Os pesos derivados são redistribuídos sob os termos não comerciais da [licença DEIMv2](licenses/DEIMv2.md). Os materiais de terceiros mantêm seus próprios termos, incluindo a [licença DINOv3 da Meta](licenses/DINOv3.md), copiada da [revisão 6876159](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md). O submódulo preserva as atribuições do upstream. A disponibilidade pública não autoriza uso comercial do modelo.
