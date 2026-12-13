#!/usr/bin/env bash
# 역식용 한글 글꼴 내려받기(이미 있는 파일은 건너뛴다). 2026-11-17 처음 받은 목록 그대로다.
#   bash get_fonts.sh
# 받는 곳: ~/.cache/comic-translate-ko/fonts (나눔손글씨 109종은 그 아래 nanum-hand/)
# 출처: Google Fonts(raw.githubusercontent.com/google/fonts, OFL), 네이버 한글한글 아름답게(hangeul.naver.com, 나눔 글꼴 라이선스)
# 크기: 나눔손글씨 약 540MB, 나머지 약 60MB.
set -u
F="$HOME/.cache/comic-translate-ko/fonts"; mkdir -p "$F/nanum-hand"
TMP="$(mktemp -d)"

# 1) 나눔손글씨 109종: 공식 목록 페이지에서 주소를 뽑는다
curl -sfL --max-time 60 "https://hangeul.naver.com/fonts/search?f=nanum" -o "$TMP/nanum.html"
grep -oE "https://hangeul.naver.com/hangeul_static/webfont/clova/[A-Za-z0-9_-]+\.ttf" "$TMP/nanum.html" | sort -u > "$TMP/clova.txt"
ok=0; bad=0
while read -r u; do
  n=$(basename "$u"); [ -s "$F/nanum-hand/$n" ] && { ok=$((ok+1)); continue; }
  if curl -sfL --max-time 120 "$u" -o "$F/nanum-hand/$n"; then ok=$((ok+1)); else bad=$((bad+1)); rm -f "$F/nanum-hand/$n"; echo "실패 $u"; fi
done < "$TMP/clova.txt"
echo "나눔손글씨 $ok종 (실패 $bad)"

# 2) Google Fonts 한글 글꼴(setup.sh에 없는 것)
G=https://raw.githubusercontent.com/google/fonts/main/ofl
for p in bagelfatone/BagelFatOne-Regular.ttf blackandwhitepicture/BlackAndWhitePicture-Regular.ttf blackhansans/BlackHanSans-Regular.ttf \
  cutefont/CuteFont-Regular.ttf dohyeon/DoHyeon-Regular.ttf dokdo/Dokdo-Regular.ttf dongle/Dongle-Bold.ttf dongle/Dongle-Regular.ttf \
  eastseadokdo/EastSeaDokdo-Regular.ttf gaegu/Gaegu-Bold.ttf gaegu/Gaegu-Regular.ttf gaegu/Gaegu-Light.ttf gamjaflower/GamjaFlower-Regular.ttf \
  gasoekone/GasoekOne-Regular.ttf gugi/Gugi-Regular.ttf himelody/HiMelody-Regular.ttf jua/Jua-Regular.ttf kiranghaerang/KirangHaerang-Regular.ttf \
  moiraione/MoiraiOne-Regular.ttf nanumbrushscript/NanumBrushScript-Regular.ttf nanumgothic/NanumGothic-Regular.ttf nanumgothic/NanumGothic-Bold.ttf \
  nanumgothic/NanumGothic-ExtraBold.ttf nanumpenscript/NanumPenScript-Regular.ttf poorstory/PoorStory-Regular.ttf singleday/SingleDay-Regular.ttf \
  stylish/Stylish-Regular.ttf sunflower/Sunflower-Bold.ttf sunflower/Sunflower-Medium.ttf sunflower/Sunflower-Light.ttf yeonsung/YeonSung-Regular.ttf \
  songmyung/SongMyung-Regular.ttf gowundodum/GowunDodum-Regular.ttf gowunbatang/GowunBatang-Regular.ttf gowunbatang/GowunBatang-Bold.ttf \
  "hahmlet/Hahmlet[wght].ttf" gothica1/GothicA1-Regular.ttf gothica1/GothicA1-Bold.ttf gothica1/GothicA1-Black.ttf diphylleia/Diphylleia-Regular.ttf \
  grandifloraone/GrandifloraOne-Regular.ttf orbit/Orbit-Regular.ttf ibmplexsanskr/IBMPlexSansKR-Regular.ttf ibmplexsanskr/IBMPlexSansKR-Bold.ttf; do
  n=$(basename "$p" | sed 's/\[wght\]/-VF/'); [ -s "$F/$n" ] && continue
  curl -sfL --max-time 120 "$G/$(echo "$p" | sed 's/\[/%5B/;s/\]/%5D/')" -o "$F/$n" && echo "받음 $n" || { echo "실패 $p"; rm -f "$F/$n"; }
done

# 3) 나눔 묶음(명조·스퀘어라운드·바른펜·휴먼): zip 안의 ttf만, 맥 찌꺼기(._*) 제외
for z in nanum-myeongjo nanum-square-round nanum-barun-pen NanumHuman; do
  curl -sfL --max-time 300 "https://hangeul.naver.com/hangeul_static/webfont/zips/$z.zip" -o "$TMP/$z.zip" || { echo "실패 $z"; continue; }
  python -I - "$TMP/$z.zip" "$F" <<'EOF'
import sys, os, zipfile
z, F = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(z) as zf:
    for n in zf.namelist():
        b = os.path.basename(n)
        if b.lower().endswith(".ttf") and not b.startswith("._") and not os.path.exists(os.path.join(F, b)):
            open(os.path.join(F, b), "wb").write(zf.read(n)); print("풂", b)
EOF
done
rm -rf "$TMP"
echo "끝. 확인: python -I $(dirname "$0")/fontpick.py catalog | tail -1"
