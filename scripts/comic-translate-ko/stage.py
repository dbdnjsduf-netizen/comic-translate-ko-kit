"""단계 입력 보관: 후처리를 몇 번 돌려도 글자가 겹치지 않게 한다.

OUT/<p>.png 는 render(또는 sfx_auto) -> sfx_art -> scene_text -> draw_text -> hand(WORK/hand_<p>.py) 순으로 제자리에서 덧그려진다.
각 단계는 시작할 때 입력 PNG를 OUT/.stage/<p>.<단계>.in.png 로 보관하고, 같은 단계를 다시 돌리면 그 보관본에서 시작한다.
어느 단계가 PNG를 마지막으로 썼는지는 파일 해시로 구분한다(OUT/.stage/<p>.json).

  mark_base(out, p)        render.py·sfx_auto.py가 기본 렌더를 쓴 뒤 부른다(이후 단계 기록을 지운다)
  begin(out, p, stage)     단계 시작. OUT/<p>.png 를 그 단계의 깨끗한 입력으로 만든다
  end(out, p, stage)       단계가 PNG를 쓴 뒤 부른다
  skip(out, p, stage)      그 쪽에 이 단계 항목이 없어졌을 때: 예전에 덧그린 결과를 입력으로 되돌린다
  pending(out, p, trans)   trans.json에는 항목이 있는데 아직 돌리지 않은 단계 목록
"""
import hashlib, json, os, shutil

ORDER = ["base", "art", "scene", "draw", "hand"]
KEYS = {"art": "sfx_art", "scene": "scene", "draw": "draw", "hand": "hand"}
NAMES = {"art": "sfx_art.py", "scene": "scene_text.py", "draw": "draw_text.py", "hand": "hand_stage.py(WORK/hand_<p>.py)"}


class Changed(Exception):
    pass


def _dir(out):
    d = os.path.join(out, ".stage"); os.makedirs(d, exist_ok=True)
    return d


def _state(out, p):
    return os.path.join(_dir(out), p + ".json")


def snap(out, p, stage):
    return os.path.join(_dir(out), f"{p}.{stage}.in.png")


def _hash(f):
    h = hashlib.md5()
    with open(f, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(out, p):
    f = os.path.join(out, ".stage", p + ".json")
    return json.load(open(f, encoding="utf-8")) if os.path.exists(f) else {}


def _save(out, p, st):
    json.dump(st, open(_state(out, p), "w", encoding="utf-8"))


def mark_base(out, p, by="render"):
    png = os.path.join(out, p + ".png")
    if not os.path.exists(png):
        return
    for s in ORDER[1:]:
        if os.path.exists(snap(out, p, s)):
            os.remove(snap(out, p, s))
    _save(out, p, {"base": _hash(png), "by": by})


def begin(out, p, stage, mode="auto"):
    """mode: auto | current(지금 PNG를 그대로 입력으로) | restore(보관본으로 되돌려 시작). 반환: 무엇을 했는지 한 줄."""
    png = os.path.join(out, p + ".png"); st = load(out, p); i = ORDER.index(stage); sn = snap(out, p, stage)
    cur = _hash(png)
    earlier = [st[s] for s in ORDER[:i] if s in st]
    later = [st[s] for s in ORDER[i:] if s in st]
    have = os.path.exists(sn)
    if mode == "current" or not st or cur in earlier:
        act = "fresh"
    elif (cur in later or mode == "restore") and have:
        act = "restore"
    else:
        raise Changed(f"[stage] {p}: OUT의 PNG가 도구 밖에서 바뀌었다(직접 덧그렸거나 다른 프로그램으로 저장). "
                      f"그대로 입력으로 쓰려면 --input current, {'보관해 둔 입력으로 되돌려 다시 하려면 --input restore, ' if have else ''}"
                      f"처음부터 다시 하려면 pipeline.py render --pages {p} 뒤 post.")
    if act == "fresh":
        shutil.copyfile(png, sn)
    else:
        shutil.copyfile(sn, png)
    for s in ORDER[i:]:
        st.pop(s, None)
    for s in ORDER[i + 1:]:
        if os.path.exists(snap(out, p, s)):
            os.remove(snap(out, p, s))
    _save(out, p, st)
    return "입력 보관" if act == "fresh" else "보관한 입력에서 다시 시작"


def end(out, p, stage):
    st = load(out, p); st[stage] = _hash(os.path.join(out, p + ".png")); _save(out, p, st)


def skip(out, p, stage):
    st = load(out, p); sn = snap(out, p, stage); png = os.path.join(out, p + ".png")
    if stage not in st or not os.path.exists(sn) or not os.path.exists(png):
        return False
    i = ORDER.index(stage)
    if _hash(png) not in [st[s] for s in ORDER[i:] if s in st]:
        return False
    shutil.copyfile(sn, png)
    for s in ORDER[i:]:
        st.pop(s, None)
        if os.path.exists(snap(out, p, s)):
            os.remove(snap(out, p, s))
    _save(out, p, st)
    return True


def pending(out, p, trans, in_plan=False):
    """trans.json에 항목이 있는데 결과 PNG에 아직 반영되지 않은 단계."""
    st = load(out, p)
    if not st:
        return []          # 기록이 없는 예전 작업 폴더는 판단하지 않는다
    need = ["sfx_auto.py"] if in_plan and st.get("by") != "sfx" else []
    return need + [NAMES[s] for s in ORDER[1:] if trans.get(KEYS[s]) and s not in st]


def save_webp(png, webp, max_side=2400, quality=88):
    """4배 작업 PNG -> 화면 크기 WebP. 비율 2:1을 넘는 세로 스트립은 폭 기준으로 줄인다."""
    from PIL import Image
    im = Image.open(png).convert("RGB")
    s = min(1, max_side / min(max(im.size), 2 * min(im.size))) if max_side > 0 else 1
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    im.save(webp, "WEBP", quality=quality, method=6)
    return im.size
