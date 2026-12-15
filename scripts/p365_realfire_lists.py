#!/usr/bin/env python
"""문서 54 §B-1·B-3 — Places365 수동 판정에서 실제 불·연기 이미지 목록 F 를 만든다(판정 라벨을 읽는 유일한 단계).
  F_A = 판정 단위 중 하나라도 최종 판정(final 우선, 없으면 judgment)이 Fire 또는 Smoke 인 이미지 ∩ Places365 exVolc
  F_B = F_A ∪ 최종 판정이 Ambiguous 인 단위가 있는 이미지 ∩ exVolc (참고 열 전용)
산출: runs/analysis_43/p365_realfire_A.txt, _B.txt (줄마다 image_file), p365_realfire_units.csv(단위별 최종 판정)
사용: python scripts/p365_realfire_lists.py [접미사]"""
import json, os, sys, hashlib, collections
import pandas as pd
M = "runs/verify7/final/ch10/manual"; OUT = "runs/analysis_43"; SUF = sys.argv[1] if len(sys.argv) > 1 else ""   # 예: _r2 (재검토 반영본, 이전 목록을 덮어쓰지 않음)
cats = [l.split()[0][3:] for l in open("data/places365/meta/categories_places365.txt")]
p365 = {l.split()[0]: cats[int(l.split()[1])] for l in open("data/places365/meta/places365_val.txt")}
units = json.load(open(f"{M}/units.json"))["units"]
last = {}
for l in open(f"{M}/judgments.jsonl"):
    if l.strip(): r = json.loads(l); last[r["uid"]] = r
rows = []
for u in units:
    j = last.get(u["uid"]); f = os.path.basename(u["image_path"])
    assert f in p365, f
    rows.append(dict(uid=u["uid"], image_file=f, category=p365[f], judgment=j["judgment"] if j else "", final=j["final"] if j else "",
                     label=(j["final"] or j["judgment"]) if j else "", n_srcs=u["n_srcs"]))
U = pd.DataFrame(rows); U.to_csv(f"{OUT}/p365_realfire_units{SUF}.csv", index=False)
print(f"units {len(U)} judged {(U.label != chr(0)).sum() - (U.label == str()).sum()} images {U.image_file.nunique()} | final 채움 {(U.final != str()).sum()}")
print("단위 최종 판정:", U.label.value_counts().to_dict())
ex = U[U.category != "volcano"]
print("exVolc 단위:", ex.label.value_counts().to_dict(), "| volcano 단위:", U[U.category == "volcano"].label.value_counts().to_dict())
FA = sorted(set(ex[ex.label.isin(["Fire", "Smoke"])].image_file)); FB = sorted(set(FA) | set(ex[ex.label == "Ambiguous"].image_file))
for nm, F in (("A", FA), ("B", FB)):
    p = f"{OUT}/p365_realfire_{nm}{SUF}.txt"; open(p, "w").write("\n".join(F) + "\n")
    print(f"F_{nm} {len(F)}장 md5 {hashlib.md5(open(p, "rb").read()).hexdigest()} -> {p}")
img = ex.groupby("image_file").label.agg(lambda s: "Fire/Smoke" if s.isin(["Fire", "Smoke"]).any() else "Ambiguous" if (s == "Ambiguous").any() else "FP")
print("exVolc 이미지 단위 판정:", img.value_counts().to_dict(), "/", len(img))
print("F_A 장면 상위:", collections.Counter(p365[f] for f in FA).most_common(15))
