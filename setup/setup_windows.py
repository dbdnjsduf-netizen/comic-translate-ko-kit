"""
Windows / Linux / macOS 공용 초기 설치 스크립트
- 핵심 한국어 폰트 8종(Google Fonts OFL + 네이버 나눔 글꼴) 다운로드
- LaMa 인페인팅 모델(big-lama.pt) 및 Real-ESRGAN 업스케일 모델 다운로드
저장 위치: ~/.cache/comic-translate-ko/{fonts,models}
"""
import os
import sys
import urllib.request
import zipfile
import tempfile

CACHE_ROOT = os.path.expanduser("~/.cache/comic-translate-ko")
FONTS_DIR = os.path.join(CACHE_ROOT, "fonts")
MODELS_DIR = os.path.join(CACHE_ROOT, "models")
os.makedirs(FONTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

GOOGLE_FONTS_BASE = "https://raw.githubusercontent.com/google/fonts/main/ofl"
GOOGLE_FONTS = [
    "gothica1/GothicA1-Regular.ttf",
    "gothica1/GothicA1-Bold.ttf",
    "gothica1/GothicA1-Black.ttf",
    "ibmplexsanskr/IBMPlexSansKR-Regular.ttf",
    "ibmplexsanskr/IBMPlexSansKR-Bold.ttf",
    "gowunbatang/GowunBatang-Regular.ttf",
    "gowunbatang/GowunBatang-Bold.ttf",
    "eastseadokdo/EastSeaDokdo-Regular.ttf",
    "blackhansans/BlackHanSans-Regular.ttf",
    "jua/Jua-Regular.ttf",
    "gaegu/Gaegu-Bold.ttf",
    "nanumgothic/NanumGothic-Regular.ttf",
    "nanumgothic/NanumGothic-Bold.ttf",
    "nanumgothic/NanumGothic-ExtraBold.ttf",
]

NAVER_ZIPS = [
    "nanum-barun-pen",
    "nanum-square-round",
    "nanum-myeongjo",
]

MODELS = {
    "big-lama.pt": "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt",
    "RealESRGAN_x4plus_anime_6B.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
}

def download(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 1024:
        print(f"  [건너뜀] {os.path.basename(dst)}")
        return True
    print(f"  [다운로드] {os.path.basename(dst)} ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as r, open(dst, "wb") as f:
            while True:
                chunk = r.read(1024 * 256)
                if not chunk:
                    break
                f.write(chunk)
        return True
    except Exception as e:
        print(f"  [실패] {os.path.basename(dst)}: {e}")
        if os.path.exists(dst):
            os.remove(dst)
        return False

def main():
    print(f"=== 1/3 Google Fonts (OFL) 다운로드 -> {FONTS_DIR} ===")
    for rel in GOOGLE_FONTS:
        download(f"{GOOGLE_FONTS_BASE}/{rel}", os.path.join(FONTS_DIR, os.path.basename(rel)))

    print(f"\n=== 2/3 네이버 나눔 글꼴 묶음 다운로드 -> {FONTS_DIR} ===")
    with tempfile.TemporaryDirectory() as tmp:
        for zname in NAVER_ZIPS:
            zpath = os.path.join(tmp, f"{zname}.zip")
            url = f"https://hangeul.naver.com/hangeul_static/webfont/zips/{zname}.zip"
            if download(url, zpath):
                with zipfile.ZipFile(zpath) as zf:
                    for info in zf.namelist():
                        base = os.path.basename(info)
                        if base.lower().endswith(".ttf") and not base.startswith("._"):
                            out = os.path.join(FONTS_DIR, base)
                            if not os.path.exists(out):
                                open(out, "wb").write(zf.read(info))
                                print(f"    [압축해제] {base}")

    print(f"\n=== 3/3 AI 모델 다운로드 -> {MODELS_DIR} ===")
    for fname, url in MODELS.items():
        download(url, os.path.join(MODELS_DIR, fname))

    print("\n=== 설치 확인 ===")
    print("폰트 수:", len([f for f in os.listdir(FONTS_DIR) if f.lower().endswith(".ttf")]))
    print("모델 파일:", sorted(os.listdir(MODELS_DIR)))
    try:
        import torch, cv2, PIL, spandrel
        print(f"PyTorch {torch.__version__} | CUDA 사용 가능: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0))
    except ImportError as e:
        print(f"[안내] 필수 파이썬 패키지가 아직 없습니다: {e}")
        print("먼저 README의 PyTorch 및 requirements.txt 설치를 진행해 주세요.")

if __name__ == "__main__":
    main()
