"""만화·애니 그림으로 다시 학습한 LaMa(BallonsTranslator의 lama_large_512px, dreMaz/AnimeMangaInpainting).
sfx_art.lama 와 같은 모양: lama(img RGB uint8, mask 0/255, scale) -> RGB uint8 (마스크 자리만 바뀜).
모델 코드는 bt_vendor/(BallonsTranslator, GPL-3.0)에서 떼어 왔다. 모델 파일은 MODEL 경로(발룬번역기 data/models)에 둔다.
"""
import os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("CTK_LAMA_MANGA", os.path.join(os.path.expanduser("~"), "Downloads", "번역 관련", "Ballonstranslator_win_minium",
                                                      "data", "models", "lama_large_512px.ckpt"))
INPAINT_SIZE = 1536          # 발룬번역기 기본값. 이보다 큰 자르기는 줄여서 돌린다(고해상도 입력은 구름 같은 얼룩을 만든다고 원작자 주석)
_model = None


def enabled():
    """기본은 만화용 LaMa(2026-11-18 사용자 결정). CTK_LAMA=big 이면 예전 big-lama. 모델 파일이 없으면 경고하고 big-lama."""
    if os.environ.get("CTK_LAMA", "").lower() == "big":
        return False
    if not os.path.exists(MODEL):
        print(f"[warn] 만화용 LaMa 모델이 없다({MODEL}) -> big-lama")
        return False
    return True


def _load():
    global _model
    if _model is None:
        import torch
        sys.path.insert(0, os.path.join(HERE, "bt_vendor"))
        from lama import load_lama_mpe
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _model = load_lama_mpe(MODEL, device="cpu", use_mpe=False, large_arch=True)
        _model.to(dev); _model.dev = dev
    return _model


def _run(c, m):
    """c: RGB uint8, m: 0/1 uint8 -> 발룬번역기 _inpaint와 같은 전처리(64 정렬 반사 패딩, 마스크 자리 0)."""
    import torch
    md = _load(); h, w = c.shape[:2]
    L = (max(h, w) + 63) // 64 * 64
    c2 = cv2.copyMakeBorder(c, 0, L - h, 0, L - w, cv2.BORDER_REFLECT)
    m2 = cv2.copyMakeBorder(m, 0, L - h, 0, L - w, cv2.BORDER_REFLECT)
    ti = torch.from_numpy(c2).permute(2, 0, 1)[None].float().div(255).to(md.dev)
    tm = torch.from_numpy((m2 > 0).astype(np.float32))[None, None].to(md.dev)
    ti = ti * (1 - tm)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=md.dev == "cuda"):
        r = md(ti, tm)
    r = r.float().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()[:h, :w]
    return (r * 255 + .5).astype(np.uint8)


def lama(img, mask, scale=1.0):
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return img.copy()
    p = int(120 / scale); IH, IW = img.shape[:2]
    y0, y1, x0, x1 = max(0, ys.min() - p), min(IH, ys.max() + p), max(0, xs.min() - p), min(IW, xs.max() + p)
    c, m = img[y0:y1, x0:x1], (mask[y0:y1, x0:x1] > 0).astype(np.uint8)
    H0, W0 = c.shape[:2]
    s = min(scale, INPAINT_SIZE / max(H0, W0))
    if s < 1:
        size = (max(8, int(W0 * s)), max(8, int(H0 * s)))
        cs = cv2.resize(c, size, interpolation=cv2.INTER_AREA)
        ms = cv2.dilate(cv2.resize(m, size, interpolation=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8))
        r = cv2.resize(_run(cs, ms), (W0, H0), interpolation=cv2.INTER_CUBIC)
    else:
        r = _run(c, m)
    out = img.copy(); sub = out[y0:y1, x0:x1]
    sub[m > 0] = r[m > 0]
    return out
