"""Optional offline browser engine check against all six local checkpoints."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil
import subprocess
import unittest

import numpy as np

from latentlens import Pipeline
from latentlens.dashboard import export


class DashboardTests(unittest.TestCase):
    @unittest.skipUnless(
        shutil.which("node")
        and Path("reference/digits.npz").exists()
        and len(list(Path("reference/models").glob("*.npz"))) == 6,
        "Requires Node and reference data",
    )
    def test_exported_models(self):
        folder = Path("reference/models")
        models = {}
        for path in folder.glob("*.npz"):
            p = Pipeline.load(path)
            models[p.config.model] = p
        with TemporaryDirectory() as temp:
            out = Path(temp) / "test.html"
            export(folder, Path("reference/digits.npz"), out)
            scripts = [
                part.split("</script>")[0]
                for part in out.read_text().split("<script>")[1:]
            ]
            program = Path(temp) / "check.js"
            program.write_text(
                "\n".join(scripts[:2])
                + """
            for(const digit of digits)for(const type of ['gaussian','mask','salt-pepper']){
              const x=corrupt(decode(samples[digit][1]),type,.3,6);
              const rows=Object.keys(models).map(k=>{
                const r=infer(k,x);
                return [k,r.probs,r.reconstruction?Array.from(r.reconstruction):null];
              });
              console.log(JSON.stringify([Array.from(x),rows]));
            }
            """
            )
            lines = subprocess.check_output(
                ["node", str(program)], text=True
            ).splitlines()
            self.assertEqual(len(lines), 15)
            for line in lines:
                pixels, rows = json.loads(line)
                x = np.array([pixels], np.float32)
                self.assertEqual(len(rows), 6)
                for key, probs, rec in rows:
                    p = models[key]
                    target = p.predict_proba(x)[0]
                    np.testing.assert_allclose(probs, target, atol=1e-5)
                    self.assertEqual(np.argmax(probs), target.argmax())
                    if rec is not None:
                        np.testing.assert_allclose(rec, p.reconstruct(x)[0], atol=1e-5)
