import subprocess, json, os, glob
BIN = "$WORKSPACE/plp-parity/gpu/plp_gpu"
DATA = "$WORKSPACE/plp-parity/data"
MUS = ["0.28","0.285","0.29","0.295","0.298","0.299","0.30","0.305","0.31"]
INSTS = ["BR%d_050" % i for i in range(1,16)]
# clean (wrong with arguments old 1 file)
for f in glob.glob("results_probe/boundary/**/*.json", recursive=True):
    os.remove(f)
table = {}
for i in INSTS:
    row = {}
    for mu in MUS:
        outdir = "results_probe/boundary/mu" + mu.replace(".", "")
        os.makedirs(outdir, exist_ok=True)
        out = outdir + "/" + i + "_s0.json"
        r = subprocess.run(["taskset","-c","7",BIN,DATA+"/"+i+".txt",
                            "--order","input","--first-fit","--eps","0",
                            "--single-pass","--theta","0.9","--mu",mu,"--json"],
                           capture_output=True, text=True)
        d = json.loads(r.stdout)
        json.dump(d, open(out, "w"))
        row[mu] = (round(d["stability_score"], 4), d["fallback"])
    table[i] = row
print("inst      " + " ".join("%10s" % m for m in MUS))
for i in INSTS:
    row = table[i]
    print("%-9s " % i + " ".join("%7.4f/%s " % (row[m][0], "F" if not row[m][1] else "T") for m in MUS))
