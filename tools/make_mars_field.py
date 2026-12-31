"""Write ``propagon/data/mars_field.json``, the magnetic rock of Mars, from the published coefficients.

    curl -L -o Langlais2019.sh.gz "https://zenodo.org/records/3876714/files/Langlais2019.sh.gz?download=1"
    python tools/make_mars_field.py Langlais2019.sh.gz

Langlais, Thebault, Houliez, Purucker and Lillis, "A new model of the crustal magnetic field of Mars using MGS and
MAVEN", J. Geophys. Res. Planets 124, 2019; coefficients on Zenodo, doi 10.5281/zenodo.3876714, licence CC BY 4.0. The
numbers are the same, written as whole multiples of 1e-5 nT.
"""
import argparse
import gzip
import hashlib
import json
import pathlib

MD5 = "39245feef66555366108aecb6d5c0f67"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("file")
    raw = pathlib.Path(p.parse_args().file).read_bytes()
    if hashlib.md5(raw).hexdigest() != MD5:
        raise SystemExit("this is not the file of the Zenodo record")
    lines = gzip.decompress(raw).decode("utf-8", "replace").splitlines()
    degree = int(lines[0].split()[1])
    g = [[0] * (n + 1) for n in range(1, degree + 1)]
    h = [[0] * (n + 1) for n in range(1, degree + 1)]
    for line in lines[4:]:
        n, m, *values = line.split()
        for table, v in zip((g, h), values):
            table[int(n) - 1][int(m)] = round(float(v) * 1e5)
    head = dict(source="Langlais et al., J. Geophys. Res. Planets 124, 2019; Zenodo, doi 10.5281/zenodo.3876714; changed: written as whole multiples of the unit",
                licence="CC BY 4.0", degree=degree, radius_m=3393500, unit_nt=1e-5, normalization="Schmidt")
    rows = lambda table: "[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in table) + "\n]"      # noqa: E731
    text = json.dumps(head, indent=1)[:-2] + f',\n "g": {rows(g)},\n "h": {rows(h)}\n}}\n'
    json.loads(text)
    out = pathlib.Path(__file__).resolve().parent.parent / "propagon" / "data" / "mars_field.json"
    out.write_text(text, encoding="utf-8")
    print(f"{out.name}: degree {degree}, {sum(map(len, g))} pairs, {len(text) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
