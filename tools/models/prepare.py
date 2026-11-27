"""Prepare the ONNX files auto flip and auto rotate run with tract (assets/MODELS.md, D82, D83).

PP-OCRv4 English recogniser and PP-OCRv4 mobile text detector: Paddle's official inference
models converted with paddle2onnx.
RTMPose-t: the official ONNX from MMPose's release. Both then lose the converter's symbolic
intermediate shapes (value_info, output shapes), which tract cannot unify with a fixed input.
YuNet is used as published.

Usage (a Python with paddlepaddle, paddle2onnx and onnx installed):
  python tools/models/prepare.py DOWNLOADS_DIR assets/models
DOWNLOADS_DIR holds en_PP-OCRv4_mobile_rec/ and PP-OCRv4_mobile_det/ (each inference.json,
inference.pdiparams, inference.yml) and
rtmpose-t_body7.zip and scowl-2020.12.07.tar.gz, fetched from the URLs in assets/MODELS.md.
"""
import subprocess, sys, zipfile, glob, os, shutil
import onnx

src, out = sys.argv[1], sys.argv[2]


def clean(model_path, dest):
    m = onnx.load(model_path)
    del m.graph.value_info[:]
    for o in m.graph.output:
        o.type.tensor_type.ClearField("shape")
    onnx.save(m, dest)
    print("wrote", dest)


for name in ["en_PP-OCRv4_mobile_rec", "PP-OCRv4_mobile_det"]:
    tmp = os.path.join(src, name + ".raw.onnx")
    subprocess.run(["paddle2onnx", "--model_dir", os.path.join(src, name),
                    "--model_filename", "inference.json",
                    "--params_filename", "inference.pdiparams", "--save_file", tmp,
                    "--opset_version", "14"], check=True)
    clean(tmp, os.path.join(out, name + ".onnx"))

z = os.path.join(src, "rtmpose-t_body7.zip")
with zipfile.ZipFile(z) as f:
    dest = os.path.realpath(os.path.join(src, "rtmpose"))
    for m in f.namelist():
        if not os.path.realpath(os.path.join(dest, m)).startswith(dest + os.sep):
            raise SystemExit(f"refusing zip member outside the target folder: {m}")
    f.extractall(dest)
pose = glob.glob(os.path.join(src, "rtmpose", "**", "end2end.onnx"), recursive=True)[0]
clean(pose, os.path.join(out, "rtmpose-t_body7_256x192.onnx"))

# English words for scene text (D84): SCOWL 2020.12.07, English and American levels 10-60
# (60: "congrats", "voila"), accents dropped ("voila" for "voilà", as the recogniser reads it),
# alphabetic, 3+ letters, upper case
import tarfile
import unicodedata
with tarfile.open(os.path.join(src, "scowl-2020.12.07.tar.gz")) as t:
    t.extractall(os.path.join(src, "scowl"), filter="data")
final = glob.glob(os.path.join(src, "scowl", "*", "final"))[0]
words = set()
for kind in ["english-words", "american-words"]:
    for lvl in ["10", "20", "35", "40", "50", "55", "60"]:
        p = os.path.join(final, f"{kind}.{lvl}")
        if os.path.exists(p):
            for line in open(p, encoding="latin-1"):
                w = unicodedata.normalize("NFKD", line.strip())
                w = "".join(c for c in w if not unicodedata.combining(c))
                if len(w) >= 3 and w.isascii() and w.isalpha():
                    words.add(w.upper())
with open(os.path.join(out, "english_words.txt"), "w") as f:
    f.write("\n".join(sorted(words)) + "\n")
# SCOWL's notice travels with the list (its licence asks for it in every copy)
shutil.copyfile(os.path.join(final, "..", "Copyright"), os.path.join(out, "english_words.COPYRIGHT"))
print("wrote english_words.txt", len(words))
