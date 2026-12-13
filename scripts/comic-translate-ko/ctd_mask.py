"""글자 픽셀 마스크(comic-text-detector, BallonsTranslator의 comictextdetector.pt).
text_prob(img RGB uint8) -> float32 0~1 확률 지도(원본 크기). 긴 쪽 1024로 줄여 돌리고, 세로로 아주 긴 쪽은 겹친 정사각 타일로.
모델 코드는 bt_vendor/ctd(BallonsTranslator, GPL-3.0)에서 떼어 왔다.
usage(시험): python ctd_mask.py IMG OUT.png [--thr 0.3]   -> 마스크 PNG
"""
import os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("CTK_CTD", os.path.join(os.path.expanduser("~"), "Downloads", "번역 관련", "Ballonstranslator_win_minium",
                                               "data", "models", "comictextdetector.pt"))
SIZE = 1024
_net = None


def _load():
    global _net
    if _net is None:
        import torch
        sys.path.insert(0, os.path.join(HERE, "bt_vendor"))
        from ctd.basemodel import TextDetBase
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _net = TextDetBase(MODEL, device=dev, act="leaky").eval(); _net.dev = dev
    return _net


def _square(img):
    """긴 쪽 SIZE로 줄이고 오른쪽·아래를 채워 정사각. 돌려줄 때 쓸 비율도."""
    import torch
    h, w = img.shape[:2]; r = SIZE / max(h, w)
    nh, nw = max(1, round(h * r)), max(1, round(w * r))
    s = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    s = cv2.copyMakeBorder(s, 0, SIZE - nh, 0, SIZE - nw, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    net = _load()
    t = torch.from_numpy(s).permute(2, 0, 1)[None].float().div(255).to(net.dev)
    with torch.inference_mode():
        _, m, _ = net(t)
    m = m[0, 0, :nh, :nw].float().cpu().numpy()
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)


def text_prob(img):
    h, w = img.shape[:2]
    if max(h, w) / min(h, w) <= 2.2:
        return _square(img)
    # 세로(가로)로 아주 긴 그림: 짧은 변 크기 정사각 타일을 1/4씩 겹쳐 최대값
    out = np.zeros((h, w), np.float32); L = min(h, w); st = int(L * .75)
    long_h = h >= w
    n = max(1, int(np.ceil(((h if long_h else w) - L) / st)) + 1)
    for i in range(n):
        o = min(i * st, (h if long_h else w) - L)
        sl = (slice(o, o + L), slice(None)) if long_h else (slice(None), slice(o, o + L))
        out[sl] = np.maximum(out[sl], _square(np.ascontiguousarray(img[sl])))
    return out


if __name__ == "__main__":
    import argparse
    from PIL import Image
    ap = argparse.ArgumentParser(); ap.add_argument("img"); ap.add_argument("out"); ap.add_argument("--thr", type=float, default=.3)
    a = ap.parse_args()
    im = np.array(Image.open(a.img).convert("RGB"))
    Image.fromarray(((text_prob(im) > a.thr) * 255).astype(np.uint8)).save(a.out)
