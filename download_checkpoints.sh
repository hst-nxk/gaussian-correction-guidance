#!/usr/bin/env bash
# Pretrained models and published reference statistics (into ckpt/ and refs/).
#   bash download_checkpoints.sh [all|cifar|img64|sit|sana]      (default: all)
# Sizes: EDM CIFAR-10 pickles 4 x 0.2 GB, TorchCFM 3 x 0.5 GB, EDM2-S/XS ImageNet-64 5 x 0.2-1 GB, SiT-XL/2 2.7 GB,
# SANA-0.6B 512px with its text encoder 8.9 GB and MJHQ-30K 3.6 GB (into data/mjhq).
# The SD-VAE of SiT (stabilityai/sd-vae-ft-mse) and the DINOv2 detector (torch.hub facebookresearch/dinov2) are
# fetched on first use; on machines without internet, pre-fetch them (see README).
set -euo pipefail
cd "$(dirname "$0")"
WHAT=${1:-all}
mkdir -p ckpt refs

get() {  # url dest
    if [ -s "$2" ]; then echo "have $2"; return; fi
    echo "get  $2"
    curl -fL --retry 5 --retry-delay 5 -o "$2.part" "$1"
    mv "$2.part" "$2"
}

get_sum() {  # sha256 url dest: get, and compare the file with its SHA-256
    if [ -s "$3" ]; then echo "have $3"; return; fi
    echo "get  $3"
    mkdir -p "$(dirname "$3")"
    curl -fL --retry 5 --retry-delay 5 -o "$3.part" "$2"
    if ! echo "$1  $3.part" | sha256sum --check --quiet; then
        echo "$3.part is not the expected file (SHA-256)" >&2
        exit 1
    fi
    mv "$3.part" "$3"
}

EDM=https://nvlabs-fi-cdn.nvidia.com/edm
EDM2=https://nvlabs-fi-cdn.nvidia.com/edm2
CFM=https://github.com/atong01/conditional-flow-matching/releases/download/1.0.4

# Inception-v3 feature extractor of the FID protocol (TorchScript, from StyleGAN2-ADA / EDM)
get https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt \
    ckpt/inception-2015-12-05.pt

if [[ $WHAT == all || $WHAT == cifar ]]; then
    for m in uncond-vp uncond-ve cond-vp cond-ve; do
        get $EDM/pretrained/edm-cifar10-32x32-$m.pkl ckpt/edm-cifar10-32x32-$m.pkl
    done
    for m in otcfm cfm fm; do
        get $CFM/${m}_cifar10_weights_step_400000.pt ckpt/${m}_cifar10_weights_step_400000.pt
    done
    get $EDM/fid-refs/cifar10-32x32.npz refs/cifar10-32x32.npz          # Inception mu / sigma of the 50k train set
fi

if [[ $WHAT == all || $WHAT == img64 ]]; then
    for f in edm2-img64-s-1073741-0.075 edm2-img64-s-1073741-0.045 edm2-img64-xs-0134217-0.110 \
             edm2-img64-s-1073741-0.105 edm2-img64-xs-0134217-0.175; do
        get $EDM2/posthoc-reconstructions/$f.pkl ckpt/$f.pkl
    done
    get $EDM2/dataset-refs/img64.pkl refs/img64.pkl                     # Inception and DINOv2 mu / sigma
fi

if [[ $WHAT == all || $WHAT == sit ]]; then
    get "https://www.dl.dropboxusercontent.com/scl/fi/as9oeomcbub47de5g4be0/SiT-XL-2-256.pt?rlkey=uxzxmpicu46coq3msb17b9ofa&dl=0" \
        ckpt/SiT-XL-2-256.pt
    get https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz \
        refs/VIRTUAL_imagenet256_labeled.npz                            # ADM reference batch
fi

if [[ $WHAT == all || $WHAT == sana ]]; then
    # SanaPipeline of the released 512px model (Hugging Face, pinned revision; Gemma-2-2B-it is its text encoder)
    SANA=https://huggingface.co/Efficient-Large-Model/Sana_600M_512px_diffusers/resolve/83d7a190bfd1fd070570a793d2dab5c7a3231b9d
    while read -r sum f; do
        get_sum $sum $SANA/$f ckpt/sana-600m-512/$f
    done <<'FILES'
5692423f50e7908bec51264ad39e5a9b7566970600f6089a0a40759524f5569b model_index.json
70e8603120cc387316aa3bc7f08cb2872f6b6eb6eff6f25df1b88b6b76389e81 scheduler/scheduler_config.json
cc0a98c67ff2b9460920fdd4400b214754b56a83dbe26f2ffe18f5bfe10c563a text_encoder/config.json
92764588f700e36874c52f9f05bba143857e5069fc69b14450f907a1cdf879ed text_encoder/model.safetensors.index.json
e909230aabafad02d097c7dc02f2ae062b4e6b0593477c1f07679d277e09ce71 text_encoder/model-00001-of-00002.safetensors
48e14f6b7a917e54cabc4ff2047ac2bfe0dae663e771eed3a8acf4ea27dcac18 text_encoder/model-00002-of-00002.safetensors
baec30ea10906f16adb8c18af7a34023002c1746542612b8b41c9f09e1351351 tokenizer/special_tokens_map.json
cb32b7929c62608d46572e813112b3ad8a841fb98fdd6a4da8559e368a951c89 tokenizer/tokenizer_config.json
5f7eee611703c5ce5d1eee32d9cdcfe465647b8aff0c1dfb3bed7ad7dbb05060 tokenizer/tokenizer.json
61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2 tokenizer/tokenizer.model
44dfc5f16b396035371d4b5a56ef3773a9be9e0c679337b0336b2b81b78be3b8 transformer/config.json
d8f492d7a2d6128bcbd8de7a00833a0d6a1fbcf8a8b84e65f3e783e9639a02d7 transformer/diffusion_pytorch_model.safetensors
4e5669aa03caa77615b73b21c9347c384cb11124a9590683e32a510df0176eb4 vae/config.json
15a4b09e56d95b768a0ec9da50b702e21d920333fc9b3480d66bb5c7fad9d87f vae/diffusion_pytorch_model.safetensors
FILES
    # Inception weights of pytorch-fid, which the FID toolkit of SANA uses
    get_sum 6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2 \
        https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth \
        ckpt/pt_inception-2015-12-05-6726825d.pth
    # prompts and images of MJHQ-30K (the archive stays packed)
    MJHQ=https://huggingface.co/datasets/playgroundai/MJHQ-30K/resolve/15b0a659e066e763d0e9a6cd8f00e25f8af5e084
    get_sum db9cc0a0c637adbb16eda4c644e46dd23b63111f70434649d66a601e0f0eef30 $MJHQ/meta_data.json data/mjhq/meta_data.json
    get_sum dacdc4328f294696ef0ee389be4bcf3fc96d112060ef10c13384836b54d4a8ec $MJHQ/mjhq30k_imgs.zip \
        data/mjhq/mjhq30k_imgs.zip
fi
echo "done"
