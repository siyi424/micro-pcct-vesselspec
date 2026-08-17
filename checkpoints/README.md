# VesselSpec Checkpoints

The model weights are distributed outside GitHub through Baidu Netdisk:

- Archive: `micro-pcct-vesselspec-checkpoints`
- Link: <https://pan.baidu.com/s/1CixI0yT_RJf-FjJ1WA0BIQ?pwd=myvr>
- Extraction code: `myvr`

Extract the archive into this directory and run
`../download_checkpoints.sh` from the repository root to verify the manifest.
The weight files are intentionally excluded from Git by the root `.gitignore`.

The archive contains 34 fine-tuned `.ckpt` files and the PreSeg/nnU-Net `.pth`
weights used by the supplied scripts. The base vesselFM weights are provided by
the upstream [vesselFM release](https://huggingface.co/bwittmann/vesselFM) and
remain subject to its license.
