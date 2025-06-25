"SynthCLIP load checkpoint unit-test"
import argparse, pathlib, sys, math

import open_clip
import torch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="quick parity test")
    parser.add_argument("--ckpt", type=pathlib.Path,
                        help="SynthCLIP / Training checkpoint (.pt)",
                        default="./logs/synthclip-30m/checkpoint_best.pt")
    parser.add_argument("--synthclip-path", type=pathlib.Path,
                        help="SynthCLIP root folder",
                        default="./synthclip_nfs")
    parser.add_argument("--rtol", type=float, default=1e-4,
                        help="relative tolerance for diff")
    parser.add_argument("--atol", type=float, default=1e-4,
                        help="absolute tolerance for diff")
    args = parser.parse_args()

    device = "cpu"
    ckpt_path = str(args.ckpt.expanduser())

    # 1) OpenCLIP branch

    model_oc, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-16_synthclip", pretrained="", device=device,
    )
    open_clip.factory.load_checkpoint(
        model_oc, args.ckpt,
        weights_only=False, strict=True,
    )
            
    model_oc.eval().requires_grad_(False)
    tok = open_clip.get_tokenizer("ViT-B-16")

    # 2) Original Training definition

    sys.path.append(str(args.synthclip_path / "Training"))
    from models import CLIP_VITB16 as OldDef

    src_ckpt = torch.load(args.ckpt, map_location=device)
    if "state_dict" in src_ckpt:
        src_state = src_ckpt["state_dict"]
        if next(iter(src_state.items()))[0].startswith('module'):
            src_state = {k[7:]: v for k, v in src_state.items()}

    model_td = OldDef()
    model_td.load_state_dict(src_state, strict=False)
    model_td.eval().requires_grad_(False)

    # 3) Dummy mini-batch

    def rand_img():
        return torch.rand(3, 224, 224)

    images = torch.stack([rand_img(), rand_img()])          # [B=2,3,224,224]

    prompts = ["a photo of a cat", "a photo of a dog"]
    text_tok  = tok(prompts)

    with torch.no_grad():
        oc_img, oc_txt, oc_logit =  model_oc(images, text_tok)
        oc_emb = {
            'txt_emb': oc_txt,
            'logit_scale': oc_logit,
            'img_emb': oc_img,
        }

        td_emb =  model_td(images, text_tok)
        td_emb['img_emb'] = td_emb.pop('image_embed')
        td_emb['txt_emb'] = td_emb.pop('text_embed')

    # 4) Compare

    for k in oc_emb.keys():
        if oc_emb[k].ndim == 0:
            diff = (oc_emb[k] - td_emb[k]).abs().item()
            cos = diff / torch.maximum(oc_emb[k], td_emb[k])
        else:
            cos = torch.nn.functional.cosine_similarity(oc_emb[k], td_emb[k], dim=1)
            diff = (1 - cos).abs().max().item()
        print(f"‣ [{k}] cosine agreement: {cos.mean():.8f}  (max |1-cos| = {diff:.2e})")

        assert math.isclose(diff, 0.0, rel_tol=args.rtol, abs_tol=args.atol), \
            f"{k} Embeddings diverged (max diff {diff:g})"

        print(f"✅ forward-pass {k} parity OK")
