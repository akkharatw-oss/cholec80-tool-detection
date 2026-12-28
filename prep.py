#!/usr/bin/env python3
"""
Cholec80 -> training set.

Extracts frames at 1 fps (the rate the tool annotations are given at), resizes
them, and writes a single labels.csv joining each frame to its seven binary
tool labels.

Usage:
    python3 prep.py --root /path/to/cholec80 --out ./data --videos 20

Expects, under --root:
    videos/video01.mp4 ...
    tool_annotations/video01-tool.txt ...
If your copy lays them out differently, pass --videos-dir and --tools-dir.
"""

import argparse, csv, os, re, subprocess, sys

TOOLS = ["Grasper", "Bipolar", "Hook", "Scissors", "Clipper", "Irrigator", "SpecimenBag"]


def find(root, *names):
    for n in names:
        p = os.path.join(root, n)
        if os.path.isdir(p):
            return p
    return None


def read_tools(path):
    """frame number (25 fps index) -> list of 7 ints"""
    out = {}
    with open(path) as f:
        head = f.readline().split()
        if head and head[0].lower().startswith("frame"):
            cols = head[1:]
        else:
            f.seek(0)
            cols = TOOLS
        order = [cols.index(t) if t in cols else i for i, t in enumerate(TOOLS)]
        for line in f:
            bits = line.split()
            if len(bits) < 8:
                continue
            out[int(bits[0])] = [int(bits[1 + j]) for j in order]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="./data")
    ap.add_argument("--videos", type=int, default=20, help="how many videos to use")
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--videos-dir")
    ap.add_argument("--tools-dir")
    a = ap.parse_args()

    vdir = a.videos_dir or find(a.root, "videos", "video")
    tdir = a.tools_dir or find(a.root, "tool_annotations", "tool_annotation", "tools")
    if not vdir or not tdir:
        sys.exit("could not find videos/ and tool_annotations/ under %s — pass "
                 "--videos-dir and --tools-dir" % a.root)

    vids = sorted(f for f in os.listdir(vdir) if f.lower().endswith((".mp4", ".avi")))
    vids = vids[: a.videos]
    if not vids:
        sys.exit("no videos found in " + vdir)

    os.makedirs(a.out, exist_ok=True)
    rows = []
    missing_ann = []

    for i, vf in enumerate(vids, 1):
        stem = os.path.splitext(vf)[0]
        num = re.search(r"(\d+)", stem)
        tag = "video%02d" % int(num.group(1)) if num else stem

        tpath = None
        for cand in ("%s-tool.txt" % tag, "%s_tool.txt" % tag, "%s.txt" % tag):
            p = os.path.join(tdir, cand)
            if os.path.exists(p):
                tpath = p
                break
        if not tpath:
            missing_ann.append(tag)
            continue

        labels = read_tools(tpath)
        fdir = os.path.join(a.out, "frames", tag)
        os.makedirs(fdir, exist_ok=True)

        if not os.listdir(fdir):
            print("[%d/%d] extracting %s" % (i, len(vids), vf), flush=True)
            cmd = ["ffmpeg", "-loglevel", "error", "-i", os.path.join(vdir, vf),
                   "-vf", "fps=1,scale=-2:%d" % a.height,
                   "-q:v", "3", os.path.join(fdir, "%06d.jpg")]
            subprocess.run(cmd, check=True)
        else:
            print("[%d/%d] %s already extracted" % (i, len(vids), vf), flush=True)

        kept = 0
        for fn in sorted(os.listdir(fdir)):
            if not fn.endswith(".jpg"):
                continue
            k = int(fn[:-4])              # 1-based second index
            orig = (k - 1) * 25           # the 25 fps frame the annotation uses
            lab = labels.get(orig)
            if lab is None:
                continue
            rows.append([os.path.join("frames", tag, fn), tag] + lab)
            kept += 1
        print("        %s: %d labelled frames" % (tag, kept), flush=True)

    if missing_ann:
        print("\nno tool annotation found for: %s" % ", ".join(missing_ann))

    csv_path = os.path.join(a.out, "labels.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "video"] + TOOLS)
        w.writerows(rows)

    print("\n%d frames across %d videos -> %s" %
          (len(rows), len(set(r[1] for r in rows)), csv_path))
    if rows:
        print("\nper-tool positive rate:")
        n = len(rows)
        for j, t in enumerate(TOOLS):
            pos = sum(r[2 + j] for r in rows)
            print("  %-12s %6d  %5.1f%%" % (t, pos, 100.0 * pos / n))


if __name__ == "__main__":
    main()
