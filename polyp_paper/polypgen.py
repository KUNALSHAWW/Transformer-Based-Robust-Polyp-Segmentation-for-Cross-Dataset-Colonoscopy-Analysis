"""PolypGen loader (external test data; NEVER used for training or for choosing anything).

DATA TERMS (from the dataset owners): research use only; NO redistribution and no new dataset creation; do not put the data on Kaggle as a
dataset, on GitHub or on any web page; download it from Synapse (project syn26376615, data folder syn45200214). Anything that uses it must cite:
 [1] Ali S, Jha D, Ghatwary N et al. A multi-centre polyp detection and segmentation dataset for generalisability assessment. Sci Data 10, 75 (2023). doi 10.1038/s41597-023-01981-y
 [2] Ali S, Ghatwary N, Jha D et al. Assessing generalisability of deep learning-based polyp detection and segmentation methods through a computer vision challenge. Sci Rep 14, 2032 (2024). doi 10.1038/s41598-024-52063-x
 [3] Ali S, Dmitrieva M, Ghatwary N et al. Deep learning for detection and segmentation of artefact and disease instances in gastrointestinal endoscopy. Med Image Anal 2021:102002. doi 10.1016/j.media.2021.102002
Dataset DOI 10.7303/syn26376615.

On Kaggle the data is downloaded INSIDE the running session into a temporary folder that is not part of the saved output; only result tables leave it.
python polypgen.py <root>   -> prints the counts"""
import glob, hashlib, os, sys, zipfile
import cv2

ZIP_NAME, ZIP_SHA256 = "PolypGen2021_MultiCenterData_v3.zip", "a22f956a9f0fc3f941927108a3de8217fc61f1944c7eda598536dbabc27dbff3"   # sha256 of the release used on 2026-12-03 (3,419,253,506 bytes)
EXPECTED_FRAMES_SHA256 = "0065f0eb341401290fa459dc69952b2ede850ac832c616d8a55960415c48216c"   # sha256 of the sorted lines "name|stratum|group" of all 8,037 frames (2026-12-03 release)
EXPECTED_STRATA = dict(single_valid=1411, single_emptymask=125, single_nomask=1, seq_valid=1710, seq_annot_neg=515, neg=4275)   # counted 2026-12-03 (LOGBOOK #43)


def download(token, dest, syn_id="syn45200214"):
    """download the PolypGen entity with a personal access token (never printed) and unpack only the images and masks that are needed."""
    import synapseclient
    syn = synapseclient.Synapse(); syn.login(authToken=token, silent=True)
    os.makedirs(dest, exist_ok=True)
    ent = syn.get(syn_id, downloadFile=False)
    if "Folder" in str(ent.get("concreteType", "")) or "Project" in str(ent.get("concreteType", "")):
        import synapseutils
        synapseutils.syncFromSynapse(syn, ent, path=dest)
    else:
        syn.get(syn_id, downloadLocation=dest)
    zips = [z for z in glob.glob(os.path.join(dest, "**", "*.zip"), recursive=True)]
    verify_release_zip(zips)                                           # the EXPECTED zip must be there and must match the frozen sha256 (stops otherwise)
    for z in zips:
        extract_needed(z, dest)
        os.remove(z)                                                   # free the disk space
    return find_root(dest)


def verify_release_zip(zips):
    """require the frozen release zip (name AND sha256); any other zip is ignored by the caller's analysis but never replaces it"""
    hits = [z for z in zips if os.path.basename(z) == ZIP_NAME]
    assert len(hits) == 1, f"the frozen PolypGen release {ZIP_NAME} was not found (found: {[os.path.basename(z) for z in zips]})"
    h = hashlib.sha256()
    with open(hits[0], "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    assert h.hexdigest() == ZIP_SHA256, f"PolypGen release differs from the frozen one (sha256 {h.hexdigest()})"
    print("PolypGen zip sha256 matches the frozen release")


def frames_sha256(triples):
    """triples = (name, stratum, group) of every frame; identity of the whole evaluation population"""
    return hashlib.sha256(chr(10).join(sorted(f"{a}|{b}|{c}" for a, b, c in triples)).encode()).hexdigest()


def extract_needed(zip_path, dest):
    """only .jpg images and masks plus the small bounding-box .txt files (no box pictures, no duplicate copies, no __MACOSX junk)"""
    with zipfile.ZipFile(zip_path) as z:
        keep = [n for n in z.namelist() if not n.startswith("__MACOSX") and (
                (n.lower().endswith(".jpg") and ("/images_" in n or "/masks_" in n or "/negativeOnly/" in n))
                or (n.lower().endswith(".txt") and "/bbox_" in n and "/bbox_image" not in n))]
        z.extractall(dest, members=keep)
    return len(keep)


def find_root(dest):
    hits = glob.glob(os.path.join(dest, "**", "data_C1"), recursive=True)
    assert hits, "PolypGen folders not found under " + dest
    return os.path.dirname(hits[0])


def n_boxes(path):
    """number of bounding boxes in a PolypGen box file; None if the file does not exist"""
    if not os.path.exists(path): return None
    return len([l for l in open(path).read().splitlines() if l.strip()])


def stratum_of(kind, mask, boxes):
    """FROZEN strata for the PolypGen analysis (see PREREG_POLYPGEN in CLAIMS.md). Reads only the ground-truth file, never a model output.
      single_valid / seq_valid      mask file with at least one pixel > 127                       -> primary Dice frames
      single_emptymask              single frame whose mask file is entirely black (125 expected)  -> separate group, cause NOT verified
      seq_annot_neg                 positive-sequence frame, black mask AND an existing EMPTY box file (515 expected) -> annotation-negative
      seq_emptymask_unverified      positive-sequence frame, black mask, box file missing or non-empty (0 expected)
      single_nomask / seq_nomask    no mask file at all (1 expected: C3_EndoCV2021_00489)
      neg                           frame of a dedicated polyp-free sequence (4,275 expected)"""
    if kind == "neg": return "neg"
    if mask is None: return "single_nomask" if kind.startswith("single") else "seq_nomask"
    m = cv2.imread(mask, cv2.IMREAD_GRAYSCALE)
    assert m is not None, "mask cannot be decoded: " + mask
    if (m > 127).any(): return "single_valid" if kind == "single" else "seq_valid"
    if kind == "single": return "single_emptymask"
    return "seq_annot_neg" if boxes == 0 else "seq_emptymask_unverified"


def items(root):
    """list of dicts: img, mask (path or None = no polyp), group, kind, stratum, name.
    kind: single (one frame per patient video, with polyp, centres C1-C6), seq_pos (frame of a positive sequence with a mask),
    seq_empty (frame of a positive sequence that has no polyp mask), neg (frame of a polyp-free sequence). stratum: see stratum_of."""
    out = []
    for c in range(1, 7):
        for f in sorted(glob.glob(os.path.join(root, f"data_C{c}", f"images_C{c}", "*.jpg"))):
            stem = os.path.splitext(os.path.basename(f))[0]; m = os.path.join(root, f"data_C{c}", f"masks_C{c}", stem + "_mask.jpg")
            mk = m if os.path.exists(m) else None; kd = "single" if mk else "single_nomask"
            out.append(dict(img=f, mask=mk, group=f"C{c}", kind=kd, stratum=stratum_of(kd, mk, n_boxes(os.path.join(root, f"data_C{c}", f"bbox_C{c}", stem + ".txt"))), name=f"C{c}/{stem}"))
    for d in sorted(glob.glob(os.path.join(root, "sequenceData", "positive", "seq*")), key=lambda p: int("".join(ch for ch in os.path.basename(p) if ch.isdigit()))):
        n = os.path.basename(d)
        for f in sorted(glob.glob(os.path.join(d, f"images_{n}", "*.jpg"))):
            stem = os.path.splitext(os.path.basename(f))[0]; m = os.path.join(d, f"masks_{n}", stem + "_mask.jpg")
            mk = m if os.path.exists(m) else None; kd = "seq_pos" if mk else "seq_empty"
            out.append(dict(img=f, mask=mk, group=n, kind=kd, stratum=stratum_of(kd, mk, n_boxes(os.path.join(d, f"bbox_{n}", stem + ".txt"))), name=f"{n}/{stem}"))
    for d in sorted(glob.glob(os.path.join(root, "sequenceData", "negativeOnly", "seq*_neg")), key=lambda p: int("".join(ch for ch in os.path.basename(p) if ch.isdigit()))):
        n = os.path.basename(d)
        for f in sorted(glob.glob(os.path.join(d, "*.jpg"))):
            out.append(dict(img=f, mask=None, group=n, kind="neg", stratum="neg", name=f"{n}/{os.path.splitext(os.path.basename(f))[0]}"))
    return out


def check_strata(its):
    import collections
    got = dict(collections.Counter(i["stratum"] for i in its))
    assert got == EXPECTED_STRATA, f"PolypGen strata differ from the frozen expectation: got {got} expected {EXPECTED_STRATA}"
    assert frames_sha256((i["name"], i["stratum"], i["group"]) for i in its) == EXPECTED_FRAMES_SHA256, "PolypGen frame identities differ from the frozen release"


if __name__ == "__main__":
    import collections
    it = items(sys.argv[1]); print(len(it), "images"); print(collections.Counter(i["kind"] for i in it)); print(collections.Counter(i["group"] for i in it if i["kind"] == "single"))
    print("strata:", dict(collections.Counter(i["stratum"] for i in it)))
    check_strata(it); print("strata match the frozen expectation")
