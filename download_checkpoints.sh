#!/usr/bin/env bash
# Pretrained models and published reference statistics (into ckpt/ and refs/).
#   bash download_checkpoints.sh [all|cifar|img64|sit]      (default: all)
# Sizes: EDM CIFAR-10 pickles 4 x 0.2 GB, TorchCFM 3 x 0.5 GB, EDM2-S/XS ImageNet-64 5 x 0.2-1 GB, SiT-XL/2 2.7 GB.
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
echo "done"
