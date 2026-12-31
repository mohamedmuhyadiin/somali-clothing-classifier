"""Labbis: geli sawir, hel nooca dharka, boqolleyda iyo macluumaadka sawirka."""
import io
from pathlib import Path
import numpy as np, pandas as pd, streamlit as st
from PIL import Image, ImageDraw, ImageOps
from features import cv2, extract, letterbox
import checker, faces, skin

CLASSES = ["Funaanad", "Jaakad", "Jeenis", "Shaati", "Surwaal", "Suut"]
INFO = {  # Ingiriis, maxaa lagu gartaa, goorma la isticmaalaa, sida lagu kala saaro
    "Funaanad": ("T-shirt", "Funaanaddu waa dharka fudud ee madaxa laga gashado. Waxaa lagu gartaa qoor wareegsan ama polo leh laba ama saddex badhan, iyo gacmo badanaa gaaban. Hore oo dhan ma furna.",
                 "Maalin kasta, guriga, ciyaaraha iyo kulaylka.", "Haddii badhamadu qoorta ilaa hoosta gaaraan, waa shaati."),
    "Jaakad": ("Jacket", "Jaakaddu waa dharka dusha laga xirto. Waxaa lagu gartaa qaro weyni, siib ama badhamo waaweyn, iyo mararka qaar koofiyad ku tolan (hoodie).",
               "Qabowga, roobka iyo safarka, dhar kale ayaana hoosta laga xirtaa.", "Haddii ay leedahay laabta suudhka oo ay toosan tahay, waa suut."),
    "Jeenis": ("Jeans", "Jeenisku waa surwaal dhar adag oo badanaa buluug ama madow ah. Waxaa lagu gartaa tolmada muuqata iyo jeebabka dambe ee la tolay.",
               "Maalin kasta, shaqada iyo socodka.", "Haddii dharku siman yahay oo jilicsan yahay, waa surwaal caadi ah."),
    "Shaati": ("Shirt", "Shaatigu wuxuu leeyahay kollar qoorta ah iyo badhamo ka bilaabma qoorta ilaa hoosta.",
               "Xafiiska, iskuulka iyo munaasabadaha. Suudhka hoostiisa ayaa sidoo kale laga xirtaa.", "Haddii uu qaro weyn yahay ama siib leeyahay, waa jaakad."),
    "Surwaal": ("Trousers", "Surwaalku waa dharka lugaha ee dherer ah oo aan jeenis ahayn. Dharkiisu waa siman yahay, wuxuuna noqon karaa mid rasmi ah, chino ama kan ciyaaraha.",
                "Xafiiska, munaasabadaha ama ciyaaraha, hadba nooca uu yahay.", "Haddii uu leeyahay tolmo muuqata iyo dhar adag, waa jeenis."),
    "Suut": ("Suit", "Suudhku waa jaakad la toley oo rasmi ah. Waxaa lagu gartaa laabta laabatada ah ee xabadka (lapel), badhamo yar iyo garbo toosan. Surwaal ayaa la socon kara.",
             "Aroosyada, xafiiska iyo munaasabadaha waaweyn.", "Haddii ay leedahay siib ama ay jeenis tahay, waa jaakad."),
}
OTHER = [("dirac ama dhar dumar oo dheer", "Dirac / dhar dumar"), ("goonno", "Goonno"), ("kabo", "Kabo"), ("koofiyad", "Koofiyad"), ("surwaal gaaban", "Surwaal gaaban"), ("shay kale", "Shay kale")]
SCREEN = [664, 782, 851, 916, 917, 921, 922]   # monitor, screen, television, web site, comic book, book jacket, menu
GARMENTS = [399, 400, 411, 457, 474, 501, 568, 578, 608, 610, 614, 617, 655, 697, 735, 824, 834, 841, 869, 887, 906]   # clothes among the ImageNet numbers
KINDS = {  # groups of ImageNet numbers, used only to name a photo that is not clothing
    "xayawaan": range(398), "cunto ama cabitaan": range(924, 970), "ubax ama dhir": range(984, 998), "muuqaal dabiici ah": range(970, 981),
    "gaadiid": [403, 404, 405, 407, 408, 436, 444, 466, 468, 484, 511, 510, 547, 554, 555, 561, 565, 569, 573, 576, 586, 609, 612, 625, 627, 628, 654, 656, 661, 665, 670, 671, 675, 690, 705, 717, 734, 751, 757, 779, 780, 802, 803, 814, 817, 820, 829, 833, 847, 864, 866, 867, 870, 871, 874, 880, 895, 914],
    "qalab elektaroonig ah": [487, 508, 527, 590, 605, 620, 664, 673, 681, 742, 745, 782, 851], "alaabta guriga": [423, 431, 453, 493, 495, 526, 532, 553, 559, 564, 648, 703, 765, 831, 857, 894],
    "boorso": [414, 636, 748, 893]}

DATASET = pd.DataFrame({
    "Nooca": CLASSES, "Ingiriis": [INFO[c][0] for c in CLASSES],
    "Sawirro": [1349, 775, 637, 995, 423, 297], "Tababar": [945, 542, 435, 697, 297, 206], "Hubin": [198, 113, 102, 144, 63, 41], "Tijaabo": [206, 120, 100, 154, 63, 50],
    "Sawirro online": [259, 87, 46, 429, 44, 77], "La habeeyay": [201, 127, 73, 66, 47, 20], "Nuqul midab laga beddelay": [889, 561, 518, 500, 332, 200],
    "Inta uu saxay": ["91.3%", "86.7%", "94.0%", "91.6%", "90.5%", "96.0%"]}).set_index("Nooca")

@st.cache_resource
def load():
    with np.load(Path(__file__).parent / "model.npz") as z: return {k: z[k] for k in z.files}

def svm(im):
    """Log probability of each class from the project's SVM (pairwise scores, scaled on the validation images)."""
    m = load(); x = (extract(letterbox(im))[0] - m["mean"]) / m["scale"]
    k = np.exp(-m["gamma"] * ((m["sv"] - x) ** 2).sum(1)); end = np.cumsum(m["n"]); start = end - m["n"]
    total, votes, p = np.zeros(6), np.zeros(6), 0
    for i in range(6):
        for j in range(i + 1, 6):
            a, b = slice(start[i], end[i]), slice(start[j], end[j])
            d = m["coef"][j - 1, a] @ k[a] + m["coef"][i, b] @ k[b] + m["b"][p]; p += 1
            total[i] += d; total[j] -= d; votes[i if d > 0 else j] += 1
    s = m["cal"][0] * total + m["cal"][1] * votes; return s - s.max() - np.log(np.exp(s - s.max()).sum())

def part(im, face, top, bottom, side):
    """Part of the photo below a face, measured in face heights from the chin."""
    l, t, r, b = face[:4]; h = b - t; c = (l + r) / 2
    return im.crop((int(max(0, c - side * h)), int(max(0, b + top * h)), int(min(im.width, c + side * h)), int(min(im.height, b + bottom * h))))

def wears(im, face):
    """What one person wears on the upper body, and below when the legs show: (picture, class or None, probabilities or description) items."""
    h = face[3] - face[1]
    if im.height - face[3] < .7 * h: return [(im, None, ("wejiga oo keliya", "Dhar ma muuqdo"))]
    views = [part(im, face, -.1, b, s) for b, s in ((2, 1.5), (1.5, 1.2), (2.6, 1.8))]; out = []
    seen = [checker.features(v).mean((0, 1)) for v in views]; k = np.mean([checker.chest(v) for v in seen], 0)             # whole chest
    s = skin.bare(im, face); i = np.mean([checker.imagenet(v) for v in seen], 0)                                          # bare chest or swimwear, unless a garment is seen
    bare = (s > .55 or s > .25 and i[[445, 638, 639, 842]].sum() > .15) and i[GARMENTS].sum() < .4
    f = checker.features(part(im, face, -.1, 1.3, .7)).mean((0, 1)); neck = checker.chest(f, True); outer = np.exp(k)                 # collar, tie, lapels
    k = (k + neck) / 2; k = k - np.log(np.exp(k).sum())
    # A collar or lapels with a tie at the neck, under an outer layer on the chest, is a suit.
    if checker.imagenet(f)[[834, 906, 457, 982]].sum() >= .15 and neck.argmax() in (2, 3) and np.exp(neck.max()) >= .3 and outer[1] + outer[3] > outer[2]: k[3] = max(k[3], k[:3].max() + .6)
    if bare: out.append((views[0], None, ("dhar la'aan", "Dhar sare ma xirna")))
    elif np.exp(k[4]) > .6: out.append((views[0], None, OTHER[0]))
    else:
        z = float(checker.load()["ct"]) * k[:4]; e = np.exp(z - z.max()); p = np.zeros(6); p[checker.CHEST[:4]] = e / e.sum(); out.append((views[0], CLASSES[int(p.argmax())], p))
    if im.height - face[3] > 6 * h and (bare or out[0][1]):
        legs = part(im, face, 4, 8, 1.4); q = np.exp(checker.kinds(checker.features(legs).mean((0, 1)))); t = q[2] + q[4]
        if t > .6 and max(q[2], q[4]) > .7 * t: p = np.zeros(6); p[2], p[4] = q[2] / t, q[4] / t; out.append((legs, CLASSES[int(p.argmax())], p))
    return out

def other(p, seen):
    """Name of a photo that is not one of the six classes."""
    k = int(p[6:].argmax())
    if k < 5: return OTHER[k]
    part = {name: seen[list(ids)].sum() for name, ids in KINDS.items()}; best = max(part, key=part.get)
    return (best, best.capitalize()) if part[best] > .5 else OTHER[5]

def predict(im):
    """One garment: (class, probability of each class), or (None, description) when the photo shows something else."""
    f = checker.features(im).mean((0, 1)); k = checker.kinds(f); p = np.exp(k); seen = checker.imagenet(f); suit = seen[[834, 906, 457, 982]].sum() >= .5   # suit, tie, bow tie, groom
    own = checker.familiar(f)                                                          # looks like the project's photos: refused only for another kind of garment, or when almost certain
    if not suit and (p[6:11].sum() >= .5 or p[11] > .8 or p[11] > .5 and seen[SCREEN].sum() > .2 if own else p[6:].sum() >= .5): return None, other(p, seen)
    if suit: k[5] = max(k[5], k[:6].max() + 1.2)
    z = k[:6] - np.log(np.exp(k[:6]).sum()); mix, t_own, t_new = checker.load()["mix"]
    if own and not suit: z = t_own * (mix * z + (1 - mix) * svm(im))           # the project's SVM votes on photos like its own training photos
    else: z = t_new * z
    e = np.exp(z - z.max()); e /= e.sum(); return CLASSES[int(e.argmax())], e

def marked(im, k, person=False):
    """The photo with the parts that decided the answer in colour and a box around the strongest part."""
    a = checker.where(im, k, person); s = min(1, 640 / max(im.size)); size = max(1, round(im.width * s)), max(1, round(im.height * s))
    a = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize(size)) / 255.; p = np.asarray(im.resize(size)).astype(float)
    heat = np.stack([np.full_like(a, 255), 200 * (1 - a), np.zeros_like(a)], -1); w = (.55 * a * (a > .25))[..., None]; p = p * (1 - w) + heat * w
    ys, xs = np.where(a >= .5); out = Image.fromarray(p.astype(np.uint8))
    if len(xs): ImageDraw.Draw(out).rectangle((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())), outline=(220, 0, 0), width=4)
    return out, a

def place(a):
    """Which part of the photo has most weight, in words."""
    h, w = a.shape; t = a.sum() + 1e-9; y, x = (a.sum(1) @ np.arange(h)) / t / h, (a.sum(0) @ np.arange(w)) / t / w
    v = "kore" if y < .42 else "hoose" if y > .58 else "dhexe"; u = "bidix" if x < .42 else "midig" if x > .58 else ""
    return f"qaybta {v}" + (f", dhinaca {u}" if u else "")

def analyse(im):
    """List of (picture, title, class or None, probabilities or description, part of a person: "", "chest" or "legs")."""
    found = [f for f in faces.find(im) if f[3] - f[1] > .04 * im.height]
    if found: found = sorted([f for f in found if f[3] - f[1] > .4 * (found[0][3] - found[0][1])][:6])
    name, prob = predict(im)
    if not found or len(found) == 1 and name and checker.familiar(checker.features(im).mean((0, 1))) and prob.max() > .8 and skin.bare(im, found[0]) <= .55: return [(im, "", name, prob, "")]
    out = []
    for i, f in enumerate(found, 1):
        who = f"Qofka {i}: " if len(found) > 1 else ""
        for j, (view, n, p) in enumerate(wears(im, f)): out.append((view, who + ("dharka hoose" if j else "dharka sare"), n, p, "legs" if j else "chest"))
    return out

def colour(im):
    """Main colour of the garment: median of the middle pixels that differ from the photo border."""
    a = letterbox(im); lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(float)
    border = np.median(np.concatenate([lab[:5].reshape(-1, 3), lab[:, :5].reshape(-1, 3), lab[:, -5:].reshape(-1, 3)]), axis=0)
    mid, px = lab[32:96, 40:88].reshape(-1, 3), a[32:96, 40:88].reshape(-1, 3)
    keep = np.linalg.norm(mid - border, axis=1) > 18
    rgb = np.median(px[keep] if keep.mean() > .15 else px, axis=0).astype(np.uint8)
    h, s, v = (int(k) for k in cv2.cvtColor(rgb[None, None], cv2.COLOR_RGB2HSV)[0, 0])
    if v < 50: return "Madow"
    if s < 35: return "Caddaan" if v > 200 else "Cawl"
    if h < 8 or h >= 165: return "Basali (pink)" if v > 180 and s < 140 else ("Casaan madow xiga" if v < 100 else "Casaan")
    if h < 23: return "Bunni" if v < 170 else ("Kareem" if s < 90 else "Oranji")
    if h < 35: return "Kareem" if s < 90 else "Jaalle"
    if h < 85: return "Cagaar"
    if h < 130: return "Buluug madow xiga" if v < 95 else "Buluug"
    return "Carwaajis (purple)" if h < 150 else "Basali (pink)"

def show(file_name, raw):
    """One photo: picture on the left, answer on the right. A photo with several people gets one answer per person. Returns the table rows."""
    src = Image.open(io.BytesIO(raw)); fmt = src.format; im = ImageOps.exif_transpose(src).convert("RGB")
    size = f"{im.width} x {im.height}"; kb = round(len(raw) / 1024); items = analyse(im); rows = []
    with st.container(border=True):
        if len(items) > 1: st.subheader(file_name); st.image(im, width=420)
        for view, title, name, prob, person in items:
            left, right = st.columns([1, 2]); left.image(view, caption=title or file_name); label = f"{file_name} {title}".strip()
            row = {"Sawirka": label, "Natiijada": "", "Boqolkiiba": None, "Midabka": "", "Cabbirka": size, "KB": kb}; rows.append(row)
            if name is None:
                what, short = prob; row["Natiijada"] = f"Ka baxsan: {short}"
                right.header("Kama mid aha lixda nooc")
                if what == "wejiga oo keliya": right.write("Waxaan arkaa **weji**, laakiin dharku ma muuqdo. Xoogaa ka fogow kamarada si garbaha iyo xabadku u muuqdaan, kadib mar kale sawir qaad.")
                elif what == "dhar la'aan": right.write("Waxaan arkaa **maqaarka jirka**. Qofku **dhar sare ma xirna**, markaa nooc dhar ah kuma sheegayo.")
                elif person: right.write(f"Qofku wuxuu u eg yahay inuu xiran yahay **{what}**. Taas kama mid aha lixda nooc.")
                elif what == "shay kale": right.write("Sawirkan dhar lixda nooc ka mid ah kama arko. Waxay u egtahay **shay kale**.")
                else: right.write(f"Sawirkan waxay u egtahay **{what}**. Model-ka taas looma tababarin, markaa nooc been ah kuma sheegayo.")
                right.info("Waxaan garanayaa: Funaanad, Jaakad, Jeenis, Shaati, Surwaal iyo Suut."); continue
            i = CLASSES.index(name); pct = min(99, round(100 * prob[i])); second = CLASSES[int(np.argsort(prob)[-2])]; english, how, use, rule = INFO[name]; col = colour(view)
            pic, heat = marked(view, i, person == "chest"); left.image(pic, caption="Halka laga qiimeeyay (casaan)")
            row.update({"Natiijada": name, "Boqolkiiba": pct, "Midabka": col})
            if pct < 70: right.header(f"Waa {name} ama {second}"); row["Natiijada"] = f"{name} ama {second}"
            else: right.header(f"{pct}% waa {name}")
            if person: right.info("Qof ayaa muuqda. Waxaan eegay dharkiisa oo keliya. Koofiyadda, ookiyaalaha, wejiga iyo waxa ka horreeya lama qiimayn.")
            elif pct < 70: right.warning(f"Ma hubo sawirkan. Waxay noqon kartaa {name} ama {second}. Sawir ka cad geli haddii aad hayso.")
            right.markdown(f"**Halka laga eegay:** {place(heat)} ee sawirka. Halka casaanka ah ayaa ugu badnayd waxa go'aanka keenay.")
            right.markdown(f"**Waa maxay {name}?** {how}\n\n**Goorma la xirtaa?** {use}\n\n**Ha ku khaldin:** {rule}\n\n"
                           f"- **Magaca Ingiriiska:** {english}\n- **Midabka ugu badan (qiyaas):** {col}\n- **Sawirka:** {size} pixel, {fmt}, {kb} KB")
            right.markdown("**Boqolleyda nooc kasta**")
            for k in np.argsort(prob)[::-1]: right.progress(float(prob[k]), text=f"{CLASSES[k]}: {min(99, round(100 * prob[k]))}%")
    return rows

if __name__ == "__main__":
    st.set_page_config(page_title="Labbis: dharka suuqa Soomaaliya", layout="wide")
    st.title("Labbis")
    st.subheader("Baro dharka suuqa Soomaaliya, hal sawir ku filan")
    st.write("Geli hal sawir ama sawirro badan. App-ku wuxuu garanayaa lix nooc: Funaanad, Jaakad, Jeenis, Shaati, Surwaal iyo Suut. Wixii kale wuxuu ku sheegayaa inay ka baxsan yihiin.")
    photo, data = st.tabs(["Aqoonso sawir", "Xogta dataset-ka"])
    with photo:
        files = [(f.name, f.getvalue()) for f in st.file_uploader("Halkan ka dooro sawirrada (hal ama badan)", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)]
        if st.toggle("Isticmaal kamarada"):
            shot = st.camera_input("Istaag si garbaha iyo xabadku u muuqdaan, kadib sawir qaad")
            if shot: files.append(("kamarad.jpg", shot.getvalue()))
        rows = []
        for file_name, raw in files:
            try: rows += show(file_name, raw)
            except (OSError, ValueError): st.error(f"{file_name}: sawirkan lama furi karo.")
        if rows:
            table = pd.DataFrame(rows); st.subheader("Natiijada sawirrada oo dhan")
            st.write(f"{len(rows)} natiijo: " + ", ".join(f"{k} {n}" for k, n in table["Natiijada"].value_counts().items()))
            st.dataframe(table, hide_index=True)
            st.download_button("Soo deji natiijada (CSV)", table.to_csv(index=False).encode("utf-8-sig"), "natiijo.csv", "text/csv")
    with data:
        st.write("**Labbis** waa dataset laga sameeyay dharka dukaamada Soomaaliyeed iibiyaan. Wuxuu leeyahay 4,476 sawir oo nadiif ah iyo lix nooc: 942 sawir oo online laga helay, 534 sawir oo la habeeyay, iyo 3,000 nuqul oo midabka laga beddelay.")
        st.bar_chart(DATASET["Sawirro"]); st.dataframe(DATASET)
        for c, (english, how, use, rule) in INFO.items(): st.markdown(f"**{c} ({english}).** {how} {rule}")
        st.write("Sawirrada waxaa loo qaybiyay 70% tababar, 15% hubin iyo 15% tijaabo. Nuqullada hal dhar isku qayb ayay wada galeen. "
                 "Khaladaadka ugu badan: Jaakad oo Funaanad loo maleeyay (15), Shaati oo Jaakad loo maleeyay (11) iyo Funaanad oo Jaakad loo maleeyay (9).")
        st.write("Qaybta cusub waxaa lagu baray sawirro furan oo kale: Clothing dataset (Alexey Grigorev), Clothing Co-Parsing (dad dhar xiran) iyo ImageNet (hal sawir nooc kasta).")
    st.caption("Dharka oo keligiis ah: 693 sawir oo tijaabo ah 92% ayuu saxay (SVM-ka mashruuca keligiis: 87.9%). Qof dhar xiran: 71% nooca koowaad, 92% labada nooc ee ugu sarreeya. "
               "Walxaha aan dhar ahayn 98% wuu diiday. Wejiga waxaa loo raadiyaa si dharka loo helo oo keliya, qofka cidda uu yahay lama aqoonsado.")
