# Footlabs · DEIMv2-S

PoC de detecção de bola de futebol com uma classe (`ball`), baseada no
[DEIMv2 oficial](https://github.com/Intellindust-AI-Lab/DEIMv2). O host de
execução é a `dense`; pesos, datasets e saídas ficam locais. O upstream
fixado em `deimv2/` tem licença não comercial. Esta PoC se limita a avaliação,
não a uso em produto ou serviço comercial.

## Ambiente da comparação

No Windows da `dense`, o checkout fica em `D:\footlabs-deimv2-poc`. A
sincronização do repositório privado pode ser feita com `git bundle` + SSH;
não requer copiar tokens do GitHub para o servidor. O submódulo é público.

A partir da raiz do checkout, no PowerShell:

```powershell
git submodule update --init
uv venv --python 3.12
$python = '.\.venv\Scripts\python.exe'
uv pip install --python $python --index-url https://download.pytorch.org/whl/cu130 torch==2.10.0 torchvision==0.25.0
uv pip install --python $python faster-coco-eval==1.8.1 PyYAML==6.0.4 tensorboard==2.22.0 scipy==1.18.1 calflops==0.3.2 transformers==4.57.6 safetensors==0.8.0
nvidia-smi --query-gpu=index,name,uuid,memory.total --format=csv
```

Selecione pelo UUID apenas a RTX 3060 em `CUDA_VISIBLE_DEVICES`. O wheel
Windows testado expõe SDPA `EFFICIENT_ATTENTION` e `CUDNN_ATTENTION` em
`bf16`/`fp16`, mas **não foi compilado com FlashAttention-2**.

## Pesos locais

- `weights/deimv2_s_coco.safetensors`: [checkpoint completo oficial](https://huggingface.co/Intellindust/DEIMv2_DINOv3_S_COCO/resolve/cf0540f3f319bb8ecbe132624358a35a7beb86d5/model.safetensors), SHA-256 `fe545b150766b8761a696f7b1d92ea138fafe8e02a7398823e0c62d2a5867956`. Este é o peso compartilhado pelas variantes.
- `weights/vitt_distill.pt`: [backbone ViT-Tiny oficial](https://drive.google.com/file/d/1YMTq_woOLjAcZnHSYNTsNg7f0ahj5LPs/view), SHA-256 `2053b865f4e2673fba3f95f7e7e54ad5ee18143885e3ad27eaabb5b3b9919738`. Verificado separadamente; não sobrescreve o backbone do checkpoint completo.

O benchmark de treino executa apenas forward, loss e backward em dados
sintéticos. Não atualiza pesos nem lê o conjunto de treino.
