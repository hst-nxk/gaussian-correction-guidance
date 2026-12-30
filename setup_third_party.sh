#!/usr/bin/env bash
# Clone the third-party repositories at the commits this code was written against (into third_party/).
#   bash setup_third_party.sh
# EDM / EDM2 pickles need the dnnlib and torch_utils packages of their own repository; SiT needs models.py;
# the TorchCFM models need torchcfm/ at the release of their weights (1.0.4); DPM-Solver-v3 is the official code.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p third_party

clone() {  # url dir ref
    local url=$1 dir=third_party/$2 ref=$3
    if [ ! -d "$dir/.git" ]; then
        git clone --quiet "$url" "$dir"
    fi
    git -C "$dir" fetch --quiet --tags origin
    git -C "$dir" -c advice.detachedHead=false checkout --quiet "$ref"
    echo "$2 @ $(git -C "$dir" rev-parse --short HEAD)"
}

files() {  # github-repository dir ref files...: single files of a large repository
    local repo=$1 dir=third_party/$2 ref=$3 f
    shift 3
    for f in "$@"; do
        [ -s "$dir/$f" ] && continue
        mkdir -p "$(dirname "$dir/$f")"
        curl -fsSL --retry 5 --retry-delay 5 -o "$dir/$f.part" "https://raw.githubusercontent.com/$repo/$ref/$f"
        mv "$dir/$f.part" "$dir/$f"
    done
    echo "$(basename "$dir") @ ${ref:0:7} ($# files)"
}

clone https://github.com/NVlabs/edm.git                       edm                       008a4e5316c8e3bfe61a62f874bddba254295afb
clone https://github.com/NVlabs/edm2.git                      edm2                      4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc
clone https://github.com/willisma/SiT.git                     SiT                       cbde832a40b153ccc79603412409da9c9b0c568c
clone https://github.com/atong01/conditional-flow-matching.git conditional-flow-matching 1.0.4
clone https://github.com/thu-ml/DPM-Solver-v3.git              DPM-Solver-v3             b615d707e9df512d309c4e59ce228283a608eb8b
# official baseline code, used only by tests/test_official.py (equivalence of our ports)
clone https://github.com/Anuska-Roy/CAB.git                    CAB                       941180a3fa257aa3bc8bbb9096125fa488006e5d
clone https://github.com/zju-pi/diff-sampler.git               diff-sampler              12513d19444debda5a6c60cdbcc6ebe542186aed
# SADrift (NeurIPS 2026), the authors' released SiT sampler, run by gcgg/sadrift.py (solver 'sadrift')
clone https://github.com/ShiguiLi/SADrift.git                  SADrift                   7cbda5e9158b12d8baf0882bbd6987d5f1b08fe3
# AREX, the authors' code, and the FID toolkit of SANA: tests/test_sana.py runs our SANA code against both
clone https://github.com/glasgow233/AREX.git                   AREX                      10241126cbf415c2f220f2223ceba1d28ec3716d
files NVlabs/Sana Sana e32b52075825e1a770aa3b4fec7f2bbfa28bc0c1 tools/metrics/pytorch-fid/compute_fid.py \
    tools/metrics/pytorch-fid/src/pytorch_fid/inception.py

EMS=third_party/DPM-Solver-v3/codebases/edm/statistics/edm-cifar10-32x32-uncond-vp
if [ ! -d "$EMS/0.002_80.0_1200_1024" ]; then
    echo
    echo "DPM-Solver-v3 needs its empirical model statistics (EMS) for EDM CIFAR-10 (uncond VP):"
    echo "  download the folder edm-cifar10-32x32-uncond-vp from"
    echo "  https://drive.google.com/drive/folders/1sWq-htX9c3Xdajmo1BG-QvkbaeVtJqaq"
    echo "  and put it at $EMS (with subfolders 0.002_80.0_1200_1024 and 0.002_80.0_120_4096)."
fi
