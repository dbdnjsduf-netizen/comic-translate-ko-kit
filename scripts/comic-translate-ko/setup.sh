#!/usr/bin/env bash
# 의존성·폰트·모델 설치. 사용: bash setup.sh [작업폴더(기본 ./ctk)]
set -e
D="${1:-./ctk}"; mkdir -p "$D/fonts" "$D/models"
pip install --break-system-packages -q opencv-python-headless numpy pillow
python3 -c "import torch" 2>/dev/null || pip install --break-system-packages -q torch --index-url https://download.pytorch.org/whl/cpu
pip install --break-system-packages -q spandrel
# spandrel 이 PyPI(CUDA) torchvision 을 끌어오면 'torchvision::nms does not exist' 오류 -> CPU 휠로 교체
python3 -c "import spandrel" 2>/dev/null || pip install --break-system-packages -q --force-reinstall --no-deps torchvision --index-url https://download.pytorch.org/whl/cpu
python3 -c "import spandrel"

# 한글 폰트(Google Fonts, OFL). github.com/raw 는 프록시에서 403 이 날 수 있어 raw.githubusercontent 사용
# 효과음·간판·손글씨용 글꼴도 여기서 받는다(2026-11-10 주소 확인). Arita·RIDIBatang·Jalnan2·NanumSquare·DungGeunMo·NotoSerifKR-VF는 Google Fonts에 없어 따로 설치한다
for f in nanumgothic/NanumGothic-Bold.ttf nanumgothic/NanumGothic-ExtraBold.ttf nanumgothic/NanumGothic-Regular.ttf \
         gaegu/Gaegu-Bold.ttf jua/Jua-Regular.ttf blackhansans/BlackHanSans-Regular.ttf \
         dohyeon/DoHyeon-Regular.ttf dokdo/Dokdo-Regular.ttf gasoekone/GasoekOne-Regular.ttf bagelfatone/BagelFatOne-Regular.ttf \
         gugi/Gugi-Regular.ttf yeonsung/YeonSung-Regular.ttf singleday/SingleDay-Regular.ttf gamjaflower/GamjaFlower-Regular.ttf \
         himelody/HiMelody-Regular.ttf poorstory/PoorStory-Regular.ttf nanumpenscript/NanumPenScript-Regular.ttf \
         nanumbrushscript/NanumBrushScript-Regular.ttf kiranghaerang/KirangHaerang-Regular.ttf eastseadokdo/EastSeaDokdo-Regular.ttf; do
  [ -s "$D/fonts/$(basename $f)" ] || curl -sSLf -o "$D/fonts/$(basename $f)" "https://raw.githubusercontent.com/google/fonts/main/ofl/$f"
done
# 업스케일(Real-ESRGAN anime 6B, 18MB) / 인페인팅(LaMa, 206MB)
M="$D/models"
[ -s "$M/RealESRGAN_x4plus_anime_6B.pth" ] || curl -sSLf -o "$M/RealESRGAN_x4plus_anime_6B.pth" \
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth
[ -s "$M/big-lama.pt" ] || curl -sSLf -o "$M/big-lama.pt" \
  https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt
ls -la "$D/fonts" "$D/models"
